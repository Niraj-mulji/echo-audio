# Echo — mach5 & echo_student Development Summary

Context file for resuming development. Covers the two most recent and important notebooks.

---

## Dataset

**UrbanSound8K**
- 8,732 audio clips, 10 classes, 10 predefined folds
- Classes: `air_conditioner`, `car_horn`, `children_playing`, `dog_bark`, `drilling`, `engine_idling`, `gun_shot`, `jackhammer`, `siren`, `street_music`
- Container path: `/UrbanSound8K`
- Metadata CSV: `/UrbanSound8K/metadata/UrbanSound8K.csv`

---

## Environment

| Component | Detail |
|-----------|--------|
| Platform | Docker container on remote Linux GPU machine |
| GPU | NVIDIA GeForce RTX 4080 (16.7 GB VRAM) |
| Python | 3.10 |
| PyTorch | 2.5.1+cu121 |
| CUDA | 12.1 |
| Key packages | `torch`, `librosa`, `laion_clap`, `hdbscan`, `umap-learn`, `sklearn`, `seaborn` |
| `/dev/shm` | Limited (~64 MB) — always use `num_workers=0, pin_memory=False` in DataLoaders |

---

## mach5.ipynb — CLAP Embedding Optimisation Sweep

### Purpose
Sweep advanced clustering techniques on top of CLAP embeddings to push ARI beyond the mach3 result (ARI=0.70). All evaluation is **in-sample** (fit and score on all 8,732 clips).

### Input
- CLAP (LAION, HTSAT-tiny): 512-dim L2-normalised embeddings at 48 kHz
- Cached from mach3: `mach3_results/clap_embs.npy`, `mach3_results/clap_true.npy`
- Pipeline: StandardScaler → PCA-32 → clustering

### Techniques Tested

| Step | Method | Best ARI | Notes |
|------|--------|----------|-------|
| Baseline | K-Means (k=10) | 0.608 | Standard PCA, no whitening |
| 5a | Whitened PCA + K-Means | 0.548 | Worse — whitening hurts K-Means on CLAP |
| 5a | Whitened PCA + HDBSCAN | 0.624 | noise=5,883/8,732 |
| 5b | Parametric UMAP + K-Means (2D) | 0.524 | ParametricUMAP failed (Keras conflict), fell back to standard UMAP |
| **5c** | **HDBSCAN parameter sweep** | **0.883** | Best result — see below |
| 5d | Ensemble K-Means co-association | 0.607 | 100 runs, no improvement over baseline |

### HDBSCAN Sweep (Step 5c) — Key Finding

Swept `min_cluster_size` ∈ {5, 10, 15, 20, 30, 50} × `min_samples` ∈ {None, 5, 10, 15, 20}.

**Best params: `min_cluster_size=50, min_samples=20`**

| Metric | Value |
|--------|-------|
| ARI | **0.8829** |
| NMI | 0.9098 |
| Silhouette | 0.2628 |
| Clusters found | 12 |
| Noise points | 6,135 / 8,732 (70%) |

> ⚠️ **Important caveat:** This ARI=0.883 is **transductive** (in-sample). HDBSCAN was fit and scored on the same 8,732 points. It does not generalise to unseen audio.

### Output Files
- `mach5_1_results/hdbscan_sweep.csv` — full sweep results
- `mach5_1_results/hdbscan_sweep_heatmap.png`
- `mach5_1_results/pumap_visualization.png`
- `mach5_1_results/co_association_matrix.png`

---

## clap_baseline.ipynb — Honest Out-of-Sample Evaluation

### Purpose
Establish a proper train/val split baseline using the mach5 best HDBSCAN params.

### Setup
- 80/20 random split (no stratification, no label use): train=6,985, val=1,747
- `HDBSCAN(min_cluster_size=50, min_samples=20, prediction_data=True)` fit on train
- `approximate_predict` for val set
- Post-hoc: Hungarian-matched accuracy to compare clusters vs true labels

### Results (after noise reassignment fix)
- Initial: ARI=0.036, ~40% noise, only 2 clusters formed
- Root cause: `mcs=50, ms=20` was tuned for 8,732 pts — on 6,985 pts density structure collapses
- Fix: nearest-centroid noise reassignment (Step 8) — assigns -1 noise points to nearest cluster centroid
- Post-fix val ARI: **~0.36**

### Key Lesson
The mach5 ARI=0.883 was inflated by in-sample evaluation. The honest out-of-sample ARI is ~0.36.
The fix requires a **parametric encoder** that generalises to unseen audio — motivating echo_student.

---

## echo_student.ipynb — Teacher-Student Knowledge Distillation

### Purpose
Train a parametric CNN student encoder to mimic CLAP's embedding space, enabling proper out-of-sample evaluation via 10-fold cross-validation.

### Architecture

**Teacher:** CLAP (frozen) — 512-dim L2-normalised embeddings

**Student:** 4-block VGG-style CNN
```
Input: (B, 1, 128, 173)  — log-mel spectrogram
Block 1: Conv2d(1→64)   × 2 + BN + ReLU + MaxPool(2,2)
Block 2: Conv2d(64→128) × 2 + BN + ReLU + MaxPool(2,2)
Block 3: Conv2d(128→256)× 2 + BN + ReLU + MaxPool(2,2)
Block 4: Conv2d(256→512)× 1 + BN + ReLU + AdaptiveAvgPool(1,1)
Head:    Flatten → Linear(512, 512) → L2-normalise
Output:  (B, 512)  — L2-normalised
Params:  2.59 M trainable
```

### Audio Config
| Parameter | Value |
|-----------|-------|
| Sample rate | 22,050 Hz |
| N_MELS | 128 |
| N_FFT | 1,024 |
| HOP_LENGTH | 512 |
| T_FRAMES | 173 |
| EMB_DIM | 512 |

### Training Config
| Parameter | Value |
|-----------|-------|
| BATCH_SIZE | 64 |
| LR | 1e-3 (AdamW) |
| WEIGHT_DECAY | 1e-4 |
| N_EPOCHS | 30 per fold |
| Scheduler | CosineAnnealingLR |
| Augmentation | SpecAugment (time + freq masking) |
| MAX_TIME_MASK | 30 |
| MAX_FREQ_MASK | 20 |
| N_AUG_MASKS | 2 |

### Loss Function
```
L = L_cos + λ_var × L_var

L_cos = 1 - mean(cosine_similarity(student, teacher.detach()))
L_var = mean(relu(1 - std_d))   # anti-collapse variance regularisation
λ_var = 0.04
```

### Evaluation Pipeline (per fold)
```
student embeddings → StandardScaler → PCA-32 → K-Means / HDBSCAN
                                                      ↓
                                         Hungarian matching → Accuracy
                                         ARI, NMI, Silhouette
```
- HDBSCAN uses mach5 best params: `mcs=50, ms=20`
- Noise points reassigned to nearest centroid (label-free)

### 10-Fold CV Results

**K-Means (recommended):**

| Metric | Mean | Std |
|--------|------|-----|
| ARI | 0.610 | ±0.064 |
| NMI | 0.732 | ±0.038 |
| Silhouette | 0.281 | ±0.029 |
| Acc (Hungarian) | 74.6% | ±6.7% |

**HDBSCAN:**

| Metric | Mean | Std |
|--------|------|-----|
| ARI | 0.195 | ±0.119 |
| NMI | 0.403 | ±0.140 |
| Acc (Hungarian) | 35.0% | ±9.7% |

### Full Results Table (All Experiments)

| Experiment | Setting | ARI | Notes |
|---|---|---|---|
| VGGish + HDBSCAN (Pre-trained_2) | in-sample | 0.218 | 128-dim, PCEN |
| CLAP + K-Means (mach3) | in-sample | 0.608 | 512-dim, all 8,732 pts |
| CLAP + HDBSCAN (mach3) | in-sample | 0.701 | mcs=15 |
| CLAP + HDBSCAN (mach5 sweep) | in-sample | **0.883** | mcs=50, ms=20 — inflated |
| CLAP + HDBSCAN (clap_baseline val) | out-of-sample | 0.360 | 80/20 split, after noise fix |
| **echo_student + K-Means (10-CV)** | **out-of-sample** | **0.610** | parametric, honest |
| echo_student + HDBSCAN (10-CV) | out-of-sample | 0.195 | HDBSCAN struggles on held-out |

### Caches (Remote Server)
| File | Description |
|------|-------------|
| `/echo_student_results/teacher_clap_embs.npy` | CLAP teacher embeddings (8732, 512) |
| `/echo_student_results/mel_specs.npy` | Log-mel spectrograms (8732, 128, 173) |
| `/echo_student_results/student_fold_X.pt` | Trained student encoder weights per fold (X=1..10) |
| `/echo_student_results/cv_per_fold.csv` | ARI/NMI/Sil/Acc per fold |
| `/echo_student_results/cv_summary.csv` | Mean ± std summary |

### Known Issues Fixed
1. **Bus error / shared memory exhaustion** — `num_workers=4, pin_memory=True` exhausts `/dev/shm` (~64 MB on this Docker setup). Fix: always use `num_workers=0, pin_memory=False` in all DataLoaders.
2. **Missing training loop cell** — Cell `cell-18` (the 10-fold CV loop) was absent from the notebook (id jumped from `cell-17-md` to `cell-19-md`). It was re-inserted with model saving (`torch.save` per fold).
3. **Syntax errors in cell-18** — `\n` inside print string literals were stored as actual newlines in JSON, causing `unterminated string literal`. Fixed by removing `\n` from within print calls.

---

## test_echo_student.ipynb — Supervised Probing of the Student Encoder

### Purpose
Evaluate the quality of the student encoder's learned representations using lightweight supervised probes (labels used only for evaluation, not training).

### Methods

**K-NN Classification**
- Frozen student encoder extracts embeddings
- `KNeighborsClassifier(metric='cosine')` on training fold embeddings
- k swept over [1, 3, 5, 7, 11] — confusion matrix and per-class accuracy at k=5
- No training required

**Linear Probe**
- Frozen student encoder (weights not updated)
- `Linear(512 → 10)` head trained with CrossEntropyLoss for 30 epochs
- AdamW, lr=1e-3, CosineAnnealingLR
- Pre-extracted embeddings — probe trains in seconds per fold

### Expected Outputs
| Method | Expected Acc | Notes |
|--------|-------------|-------|
| K-NN (k=5) | ~80–90% | If embeddings well-structured |
| Linear Probe | ~80–90% | Gold standard for SSL evaluation |

### Output Files (saved to `/echo_student_results/test_results/`)
- `knn_results.png` — k vs accuracy curve, confusion matrix, per-class accuracy
- `lp_results.png` — training curves, confusion matrix, per-class accuracy
- `method_comparison.png` — bar chart: K-Means vs K-NN vs Linear Probe
- `knn_per_fold.csv`, `lp_per_fold.csv`

### Prerequisite
Run `echo_student.ipynb` first to generate `student_fold_X.pt` checkpoints.
If a checkpoint is missing, `test_echo_student` trains the fold automatically.

---

## Notebook Execution Order

```
1. echo_student.ipynb      — trains student encoder, saves student_fold_X.pt
2. test_echo_student.ipynb — loads saved models, runs K-NN + Linear Probe
```

Both run on the same remote Linux Docker container with the RTX 4080.

---

## Key Design Decisions

| Decision | Reason |
|----------|--------|
| CLAP as teacher (not CNN14/HuBERT) | CLAP had best unsupervised ARI in mach3 (0.70 vs 0.42 CNN14, 0.18 HuBERT) |
| Cosine loss + variance regularisation | Pure cosine loss collapses to trivial solution; λ_var=0.04 prevents embedding collapse |
| K-Means over HDBSCAN for final eval | HDBSCAN params (mcs=50, ms=20) tuned in-sample; K-Means generalises better out-of-sample |
| `num_workers=0` in DataLoaders | `/dev/shm` limited to ~64 MB on Docker; X_mel already in RAM so no I/O benefit from workers |
| 10-fold predefined folds | Avoids cross-fold contamination; matches UrbanSound8K official evaluation protocol |
| SpecAugment augmentation | Prevents overfitting to CLAP's exact representation; improves generalisation |
