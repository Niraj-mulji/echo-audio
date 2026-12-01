"""Helper script — builds Pre-trained_1.ipynb then executes it in-place."""
import nbformat as nbf

cells = []

def md(src):
    c = nbf.v4.new_markdown_cell(src)
    return c

def code(src):
    c = nbf.v4.new_code_cell(src)
    return c

# ── Markdown: title ──────────────────────────────────────────────────────────
cells.append(md("""# Pre-trained Feature Extraction + Clustering — UrbanSound8K

**Goal:** Use a pre-trained ResNet-50 (ImageNet) as a frozen feature extractor on mel-spectrogram images,
then compare multiple unsupervised clustering algorithms.

| Step | Detail |
|------|--------|
| Dataset | UrbanSound8K — 10 classes, all 8732 samples |
| Features | Mel-spectrogram → ResNet-50 avgpool → 2048-dim embeddings |
| Dim. reduction | PCA (50-D for clustering · 2-D for plots) + UMAP (2-D) |
| Clustering | K-Means · Agglomerative · DBSCAN · HDBSCAN |
| Evaluation | ARI, NMI, Silhouette score vs. true labels |
"""))

# ── Cell 1: imports ──────────────────────────────────────────────────────────
cells.append(code("""\
import os, random, warnings
import numpy as np
import pandas as pd
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from tqdm.auto import tqdm
from PIL import Image

import torch
import torchvision.models as models
import torchvision.transforms as transforms

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)
import umap
import hdbscan

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print("Packages loaded OK")
print(f"  torch      : {torch.__version__}")
print(f"  umap       : {umap.__version__}")
print(f"  librosa    : {librosa.__version__}")
print(f"  device     : {'cuda' if torch.cuda.is_available() else 'cpu'}")
"""))

# ── Cell 2: config ───────────────────────────────────────────────────────────
cells.append(code("""\
# ── Paths ────────────────────────────────────────────────────────────────────
DATASET_ROOT   = Path("UrbanSound8K")
METADATA_CSV   = DATASET_ROOT / "UrbanSound8K.csv"
OUT_DIR        = Path("pretrained_clustering_results")
OUT_DIR.mkdir(exist_ok=True)

# ── Sampling ─────────────────────────────────────────────────────────────────
N_PER_CLASS    = None        # None = use full dataset

# ── Audio / mel params ────────────────────────────────────────────────────────
SR             = 22_050
N_FFT          = 2048
HOP_LENGTH     = 512
N_MELS         = 128

# ── ResNet input ──────────────────────────────────────────────────────────────
IMG_SIZE       = 224         # ResNet-50 expects 224 x 224

# ── PCA ───────────────────────────────────────────────────────────────────────
PCA_DIM_CLUST  = 50          # dimensions for clustering
PCA_DIM_VIZ    = 2           # dimensions for 2-D scatter

# ── Clustering params ─────────────────────────────────────────────────────────
KMEANS_K       = 10
AGG_LINKAGE    = "ward"
DBSCAN_EPS     = 3.0
DBSCAN_MIN_S   = 5
HDBSCAN_MIN_S  = 5

print("Configuration set.")
"""))

# ── Cell 3: load metadata & sample ──────────────────────────────────────────
cells.append(code("""\
meta = pd.read_csv(METADATA_CSV)
class_names = sorted(meta["class"].unique())
print(f"Dataset: {len(meta)} files · {len(class_names)} classes")
print("Classes:", class_names)

# Use full dataset (shuffle for reproducibility)
sampled = meta.sample(frac=1, random_state=SEED).reset_index(drop=True)
print(f"\\nUsing all {len(sampled)} files")
print(sampled["class"].value_counts().sort_index())
"""))

# ── Cell 4: build ResNet-50 feature extractor ────────────────────────────────
cells.append(code("""\
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pre-trained ResNet-50, strip the final FC layer
backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
feature_extractor = torch.nn.Sequential(*list(backbone.children())[:-1])  # → (B, 2048, 1, 1)
feature_extractor.eval().to(DEVICE)

# ImageNet normalisation (mel images are treated as 3-channel RGB)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

print(f"ResNet-50 feature extractor ready on {DEVICE}")
print(f"Output embedding size: 2048")
"""))

# ── Cell 5: feature extraction function ─────────────────────────────────────
cells.append(code("""\
def audio_to_embedding(file_path: Path) -> np.ndarray:
    \"\"\"audio file → 2048-dim ResNet-50 embedding via mel-spectrogram\"\"\"
    y, sr = librosa.load(file_path, sr=SR, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                         hop_length=HOP_LENGTH, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_u8 = ((mel_db - mel_db.min()) /
              (mel_db.max() - mel_db.min() + 1e-8) * 255).astype(np.uint8)
    img    = Image.fromarray(mel_u8).convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = feature_extractor(tensor)
    return emb.squeeze().cpu().numpy()

print("Feature extraction function defined.")
"""))

# ── Cell 6: extract embeddings ───────────────────────────────────────────────
cells.append(code("""\
import time

embeddings, labels, errors = [], [], 0
t0 = time.time()

for _, row in tqdm(sampled.iterrows(), total=len(sampled), desc="Extracting embeddings"):
    fp = DATASET_ROOT / f"fold{row['fold']}" / row["slice_file_name"]
    try:
        emb = audio_to_embedding(fp)
        embeddings.append(emb)
        labels.append(row["classID"])
    except Exception as e:
        errors += 1

X_raw  = np.array(embeddings)
y_true = np.array(labels)

print(f"\\nExtracted {len(X_raw)} embeddings in {(time.time()-t0)/60:.1f} min  |  errors: {errors}")
print(f"Embedding matrix: {X_raw.shape}")

# Save embeddings for downstream use (clustering model, etc.)
np.save(OUT_DIR / "embeddings.npy", X_raw)
np.save(OUT_DIR / "labels.npy", y_true)
print("Embeddings cached to pretrained_clustering_results/")
"""))

# ── Cell 7: PCA reduction ────────────────────────────────────────────────────
cells.append(code("""\
# Standardise then PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

pca_clust = PCA(n_components=PCA_DIM_CLUST, random_state=SEED)
X_pca50   = pca_clust.fit_transform(X_scaled)

pca_viz = PCA(n_components=PCA_DIM_VIZ, random_state=SEED)
X_pca2  = pca_viz.fit_transform(X_scaled)

var_50 = pca_clust.explained_variance_ratio_.sum() * 100
var_2  = pca_viz.explained_variance_ratio_.sum() * 100
print(f"PCA 50-D captures {var_50:.1f}% of variance")
print(f"PCA  2-D captures {var_2:.1f}% of variance")
"""))

# ── Cell 8: PCA 2D — true labels ─────────────────────────────────────────────
cells.append(code("""\
CMAP = plt.cm.get_cmap("tab10", 10)

fig, ax = plt.subplots(figsize=(9, 7))
for cid, cname in enumerate(class_names):
    mask = y_true == cid
    ax.scatter(X_pca2[mask, 0], X_pca2[mask, 1],
               color=CMAP(cid), label=cname, s=60, alpha=0.8, edgecolors="k", linewidths=0.4)
ax.set_title("PCA 2-D — coloured by TRUE label (ResNet-50 features)", fontsize=13, fontweight="bold")
ax.set_xlabel(f"PC1 ({pca_viz.explained_variance_ratio_[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pca_viz.explained_variance_ratio_[1]*100:.1f}%)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9, title="Class")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "pca2d_true_labels.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: pca2d_true_labels.png")
"""))

# ── Cell 9: UMAP 2D ──────────────────────────────────────────────────────────
cells.append(code("""\
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=SEED)
X_umap2 = reducer.fit_transform(X_pca50)

fig, ax = plt.subplots(figsize=(9, 7))
for cid, cname in enumerate(class_names):
    mask = y_true == cid
    ax.scatter(X_umap2[mask, 0], X_umap2[mask, 1],
               color=CMAP(cid), label=cname, s=60, alpha=0.8, edgecolors="k", linewidths=0.4)
ax.set_title("UMAP 2-D — coloured by TRUE label (ResNet-50 features)", fontsize=13, fontweight="bold")
ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9, title="Class")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "umap2d_true_labels.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: umap2d_true_labels.png")
"""))

# ── Cell 10: markdown — clustering ───────────────────────────────────────────
cells.append(md("""---
## Clustering Methods

We apply four algorithms to the **PCA-50D** feature space, then project results onto the UMAP-2D canvas.

| Algorithm | Key parameter |
|-----------|---------------|
| **K-Means** | `k = 10` (one per true class) |
| **Agglomerative** | Ward linkage, `k = 10` |
| **DBSCAN** | `eps = 3.0`, `min_samples = 5` |
| **HDBSCAN** | `min_cluster_size = 5` (auto-detects k) |
"""))

# ── Cell 11: clustering ──────────────────────────────────────────────────────
cells.append(code("""\
def cluster_metrics(y_true, y_pred, name, X_feat):
    \"\"\"Print and return ARI, NMI, Silhouette (excluding noise label -1).\"\"\"
    mask = y_pred != -1
    n_clusters = len(set(y_pred[mask]))
    noise_n    = int((y_pred == -1).sum())

    if n_clusters > 1 and mask.sum() > 1:
        ari = adjusted_rand_score(y_true[mask], y_pred[mask])
        nmi = normalized_mutual_info_score(y_true[mask], y_pred[mask])
        sil = silhouette_score(X_feat[mask], y_pred[mask])
    else:
        ari = nmi = sil = 0.0

    print(f"{name:20s}  clusters={n_clusters:3d}  noise={noise_n:3d}"
          f"  ARI={ari:.3f}  NMI={nmi:.3f}  Sil={sil:.3f}")
    return {"method": name, "clusters": n_clusters, "noise": noise_n,
            "ARI": round(ari, 4), "NMI": round(nmi, 4), "Silhouette": round(sil, 4)}

results = []

# ── K-Means ──────────────────────────────────────────────────────────────────
km = KMeans(n_clusters=KMEANS_K, random_state=SEED, n_init="auto")
km_labels = km.fit_predict(X_pca50)
results.append(cluster_metrics(y_true, km_labels, "K-Means", X_pca50))

# ── Agglomerative ─────────────────────────────────────────────────────────────
agg = AgglomerativeClustering(n_clusters=KMEANS_K, linkage=AGG_LINKAGE)
agg_labels = agg.fit_predict(X_pca50)
results.append(cluster_metrics(y_true, agg_labels, "Agglomerative", X_pca50))

# ── DBSCAN ───────────────────────────────────────────────────────────────────
db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_S)
db_labels = db.fit_predict(X_pca50)
results.append(cluster_metrics(y_true, db_labels, "DBSCAN", X_pca50))

# ── HDBSCAN ──────────────────────────────────────────────────────────────────
hdb = hdbscan.HDBSCAN(min_cluster_size=HDBSCAN_MIN_S, min_samples=None,
                       metric="euclidean", cluster_selection_method="eom")
hdb_labels = hdb.fit_predict(X_pca50)
results.append(cluster_metrics(y_true, hdb_labels, "HDBSCAN", X_pca50))
"""))

# ── Cell 12: 4-panel UMAP plot ───────────────────────────────────────────────
cells.append(code("""\
method_labels = {
    "K-Means":       km_labels,
    "Agglomerative": agg_labels,
    "DBSCAN":        db_labels,
    "HDBSCAN":       hdb_labels,
}

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
axes = axes.ravel()

for ax, (name, pred) in zip(axes, method_labels.items()):
    unique_preds = sorted(set(pred))
    cmap_n = plt.cm.get_cmap("tab20", max(len(unique_preds), 2))

    for i, label in enumerate(unique_preds):
        mask = pred == label
        color = "lightgrey" if label == -1 else cmap_n(i)
        lname = "noise" if label == -1 else f"C{label}"
        ax.scatter(X_umap2[mask, 0], X_umap2[mask, 1],
                   color=color, label=lname, s=50, alpha=0.75,
                   edgecolors="k", linewidths=0.3)

    ax.set_title(name, fontsize=12, fontweight="bold")
    ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
    ax.grid(True, alpha=0.25)
    ax.legend(title="Cluster", fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")

fig.suptitle("UMAP 2-D — Discovered Clusters (ResNet-50 features)", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(OUT_DIR / "umap_all_methods.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: umap_all_methods.png")
"""))

# ── Cell 13: metrics table ───────────────────────────────────────────────────
cells.append(code("""\
metrics_df = pd.DataFrame(results).set_index("method")
print("\\n=== Clustering Metrics Summary ===")
print(metrics_df.to_string())
print()
print("ARI  : Adjusted Rand Index   (1 = perfect, 0 = random)")
print("NMI  : Normalised Mutual Info (1 = perfect, 0 = independent)")
print("Sil  : Silhouette Score      (1 = dense/separated, −1 = wrong cluster)")
print("noise: points labelled −1 (density-based methods only)")
"""))

# ── Cell 14: bar chart metrics ───────────────────────────────────────────────
cells.append(code("""\
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
metric_cols = ["ARI", "NMI", "Silhouette"]
colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

for ax, col in zip(axes, metric_cols):
    vals   = metrics_df[col]
    bars   = ax.bar(vals.index, vals, color=colors[:len(vals)], edgecolor="k", linewidth=0.7)
    ax.set_title(col, fontsize=12, fontweight="bold")
    ax.set_ylim(min(0, vals.min() - 0.05), vals.max() + 0.12)
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", alpha=0.35)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

fig.suptitle("Clustering Performance — ResNet-50 Features", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "metrics_bar_chart.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: metrics_bar_chart.png")
"""))

# ── Cell 15: markdown — summary ──────────────────────────────────────────────
cells.append(md("""---
## Summary

| What | Value |
|------|-------|
| Pre-trained backbone | ResNet-50 (ImageNet) |
| Embedding dim | 2048 → PCA-50 |
| Samples | 8732 (full dataset) |

**Next steps:**
- Try audio-native backbones (VGGish, PANNs, AST) for domain-specific embeddings
- Fine-tune cluster hyper-parameters (eps, min_cluster_size)
- Use the discovered structure as a starting point for supervised classification
"""))

# ── Build and save notebook ──────────────────────────────────────────────────
nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13.7"},
}

NB_PATH = "Pre-trained_1.ipynb"
with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook written: {NB_PATH}")
