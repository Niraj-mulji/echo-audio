# Echo — Environmental Audio Clustering & Classification

Echo explores how to organise environmental sound **without labels**, then distils what it learns into a small model that runs on a CPU.

A large pre-trained audio model (LAION **CLAP**) acts as a *teacher*: its embeddings already group sounds by what they are. A compact VGG-style CNN *student* is trained to reproduce those embeddings using a cosine distillation loss — no class labels are used to train the encoder. The result is a ~10 MB model that keeps CLAP's cluster structure and generalises to audio it has never seen.

All experiments use the public [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) dataset (8,732 clips, 10 classes, 10 predefined folds), with a small [ESC-50](https://github.com/karolpiczak/ESC-50) subset for cross-dataset testing.

## Results

| Stage | Notebook | Result |
|---|---|---|
| Compare pre-trained embeddings | `mach3.ipynb` | CLAP + K-Means ARI **0.608**, vs CNN14 0.421 and HuBERT 0.148 |
| Optimise clustering on CLAP | `mach5.ipynb` | HDBSCAN reaches ARI 0.883 *in-sample* — but see below |
| Out-of-sample check | `clap_baseline.ipynb` | HDBSCAN drops to ARI 0.036 on held-out data: it doesn't generalise |
| Distil CLAP into a CNN student | `echo_student.ipynb` | 10-fold K-Means ARI **0.610**, accuracy 74.6% (no labels in training) |
| Full out-of-sample evaluation | `test_echo_full.ipynb` | **81.5%** accuracy (7,113 / 8,732) using fold-aware K-NN |
| Deployable model | `echo_deploy.ipynb` | Single `echo_deploy.pt`: student encoder + linear head |

The in-sample vs out-of-sample gap in the HDBSCAN result is the main lesson of the project, and the reason the pipeline moved to a parametric student model.

Per-class accuracy (out-of-sample, `full_eval_results/`):

| Class | Acc. | Class | Acc. |
|---|---|---|---|
| gun_shot | 99.5% | siren | 84.3% |
| car_horn | 93.5% | drilling | 83.0% |
| children_playing | 92.7% | engine_idling | 76.9% |
| street_music | 91.7% | jackhammer | 72.3% |
| dog_bark | 89.4% | air_conditioner | 49.7% |

## Pipeline

```
audio ─► log-mel spectrogram (128 × 173) ─► student CNN ─► 512-d embedding ─► clustering / linear head
                                                ▲
              CLAP teacher (frozen) ─► 512-d target embedding  (cosine distillation loss)
```

## Repository layout

| Path | What it is |
|---|---|
| `mach3.ipynb`, `mach5.ipynb`, `clap_baseline.ipynb` | Embedding comparison and clustering experiments |
| `echo_student.ipynb` | Teacher–student distillation, 10-fold cross-validation |
| `test_echo_student.ipynb`, `test_echo_full.ipynb` | K-NN / linear-probe and full out-of-sample evaluation |
| `urban_blind_test.ipynb` | Estimating the number of clusters *k* without labels |
| `echo_unlabelled_audio.ipynb` | The same pipeline applied to a folder of unlabelled audio |
| `echo_deploy.ipynb` | Trains the final deployable model |
| `echo_app/echo_mach1.py` | Gradio web app that classifies uploaded audio |
| `eval_esc50.py` | Evaluates the deployed model on an ESC-50 subset |
| `train_urbansound.py`, `Dockerfile`, `docker-compose.yml` | Earlier supervised CNN baseline, runnable in Docker |
| `*_results/` | Metrics (CSV) and figures from each experiment |
| `echo_deploy_report.md`, `README_echo_mach5.md`, `PROGRESS.md` | Technical write-ups and development notes |

Earlier exploratory notebooks (`UrbanSound*.ipynb`, `Pre-trained_*.ipynb`, `Clustering_Model_1.ipynb`, `urbansounds_*.ipynb`) are kept for reference.

## Getting started

### 1. Get the data

Download the datasets yourself; they aren't included in this repository.

- **UrbanSound8K** → extract to `UrbanSound8K/` (containing `audio/fold1…fold10` and `metadata/UrbanSound8K.csv`)
- **ESC-50** (optional) → copy the clips listed in `esc50/meta/esc50_subset.csv` into `esc50/audio/`

### 2. Install dependencies

Python 3.10, with a CUDA GPU recommended for training.

```bash
pip install torch librosa numpy pandas scikit-learn matplotlib seaborn tqdm \
            umap-learn hdbscan laion_clap gradio
```

### 3. Run

- **Notebooks:** run `echo_student.ipynb` and then `echo_deploy.ipynb` to reproduce the main pipeline. Most notebooks expect the dataset at `/UrbanSound8K` or `/workspace/UrbanSound8K` (the Docker layout), so edit the path cell at the top if yours differs.
- **Web app:** put a trained `echo_deploy.pt` in `echo_app/`, then:
  ```bash
  pip install -r requirements_mach1.txt
  python echo_app/echo_mach1.py
  ```
- **ESC-50 check:** `python eval_esc50.py`

Model weights (`*.pt`) aren't committed. Train your own with `echo_deploy.ipynb`, or download one from the Releases page if it's published there.

See `SETUP_GUIDE.md`, `RUN_WITH_DOCKER.md` and `RUN_TRAINING.md` for GPU and Docker setup.

## Acknowledgements

- J. Salamon, C. Jacoby and J. P. Bello, "A Dataset and Taxonomy for Urban Sound Research", ACM MM 2014 (UrbanSound8K).
- K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", ACM MM 2015 (ESC-50).
- LAION [CLAP](https://github.com/LAION-AI/CLAP), and [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) (CNN14) for embedding comparisons.

Developed as part of a Curtin University ICP project.

## License

The code is released under the [MIT License](LICENSE). The UrbanSound8K and ESC-50 datasets have their own licences (CC BY-NC); follow those terms when you use them.
