# Echo — Audio Clustering Project Progress

## Goal
Build an unsupervised model capable of clustering the UrbanSound8K audio dataset (8732 clips, 10 classes) without using labels.

---

## Dataset
**UrbanSound8K**
- 8732 audio clips across 10 classes: `air_conditioner`, `car_horn`, `children_playing`, `dog_bark`, `drilling`, `engine_idling`, `gun_shot`, `jackhammer`, `siren`, `street_music`
- Organised into 10 folds
- Host machine path: `/home/<user>/UrbanSound8K`
- Container path (after copy): `/workspace/UrbanSound8K`

---

## Notebooks Completed

### Pre-trained_1 (Baseline)
- **Backbone:** ResNet-50 (ImageNet) — 2048-dim embeddings
- **Spectrogram:** Log-mel (raw, no cleaning)
- **Clustering:** K-Means, Agglomerative (Ward), DBSCAN, HDBSCAN

| Method | ARI | NMI | Silhouette |
|--------|-----|-----|------------|
| K-Means | 0.204 | 0.342 | 0.092 |
| Agglomerative (Ward) | 0.228 | 0.387 | 0.094 |
| DBSCAN | 0.000 | 0.000 | 0.000 |
| HDBSCAN | 0.088 | 0.549 | 0.383 |

**Key finding:** DBSCAN completely failed (1 cluster). ResNet-50 features are not well-suited for audio.

---

### Pre-trained_2 (VGGish + Audio Cleaning)
- **Backbone:** VGGish (AudioSet pretrained) — 128-dim embeddings
- **Spectrogram:** PCEN mel-spectrogram (64 mel bins, 16 kHz)
- **Audio cleaning:** Silence trim → peak normalise → loudest 4s window crop
- **Clustering:** K-Means, Agglomerative (Ward), GMM, DBSCAN, HDBSCAN

| Method | ARI | NMI | Silhouette |
|--------|-----|-----|------------|
| K-Means | 0.166 | 0.323 | 0.255 |
| Agglomerative (Ward) | 0.177 | 0.333 | 0.198 |
| GMM (full cov) | 0.178 | 0.323 | 0.159 |
| DBSCAN | **0.218** | **0.381** | 0.427 |
| HDBSCAN | 0.147 | 0.324 | **0.571** |

**Key findings:**
- DBSCAN now works — VGGish features have real structure
- Silhouette scores improved dramatically (+0.10 to +0.43 vs baseline)
- PCA-32 retains 96.6% variance (vs 74.9% with ResNet-50 PCA-50)
- ARI slightly lower than baseline for K-Means/Agg — VGGish groups by acoustics, which doesn't always align with the 10 ground-truth labels

---

## Roadmap

| Phase | Description | Status |
|-------|-------------|--------|
| **Phase 1** | Baseline — ResNet-50 + VGGish | ✅ Done |
| **Phase 2** | Stronger pre-trained backbones (CLAP, CNN14, HuBERT) | 🔄 In progress |
| **Phase 3** | Self-supervised fine-tuning (SimCLR / VICReg) | ⬜ Pending |
| **Phase 4** | Deep clustering (DEC / SCAN) | ⬜ Pending |
| **Phase 5** | Embedding space tuning + ensemble clustering | ⬜ Pending |
| **Phase 6** | Evaluation & analysis | ⬜ Pending |

**Decision gate after Phase 2:** If best ARI > 0.35 → Phase 5. If not → Phase 3.

---

## Phase 2 — mach3.ipynb (In Progress)

### Models being tested

| Model | Package | Embedding dim | SR | Pretrained on |
|-------|---------|--------------|-----|---------------|
| CLAP | `laion_clap` | 512 | 48 kHz | 630K audio-text pairs |
| CNN14 | `panns_inference` | 2048 | 32 kHz | AudioSet (2M clips) |
| HuBERT | `transformers` | 768 | 16 kHz | LibriSpeech (speech, self-supervised) |

### Pipeline (same for all 3 models)
1. Audio cleaning (trim → normalise → loudest 4s crop)
2. Extract embeddings per model
3. StandardScaler → PCA-32 → UMAP-2
4. 5 clustering methods (K-Means, Agglomerative, GMM, DBSCAN, HDBSCAN)
5. ARI / NMI / Silhouette metrics
6. Delta comparison vs VGGish baseline

### Infrastructure
- Jupyter server running in Docker container (`b908866de093`)
- GPU-equipped Linux machine
- VSCode connected to remote kernel at `http://127.0.0.1:8888`
- Dataset copied into container at `/workspace/UrbanSound8K`
- Results saved to `/workspace/mach3_results/`

---

## Environment

| Component | Detail |
|-----------|--------|
| Platform | Docker container on Linux GPU machine |
| Host dataset path | `/home/<user>/UrbanSound8K` |
| Container dataset path | `/workspace/UrbanSound8K` |
| Python | 3.10 |
| Key packages | `torch`, `librosa`, `laion_clap`, `panns_inference`, `transformers`, `umap-learn`, `hdbscan` |
