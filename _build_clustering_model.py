"""Builds Clustering_Model_1.ipynb — fits, evaluates, and saves a clustering pipeline."""
import nbformat as nbf

cells = []

def md(src):
    return nbf.v4.new_markdown_cell(src)

def code(src):
    return nbf.v4.new_code_cell(src)

# ── Title ─────────────────────────────────────────────────────────────────────
cells.append(md("""# Clustering Model — UrbanSound8K

Builds a reusable clustering pipeline on top of the ResNet-50 embeddings from **Pre-trained_1**.

| Step | Detail |
|------|--------|
| Features | ResNet-50 2048-D embeddings (load or re-extract) |
| Pipeline | StandardScaler → PCA-50 → K-Means (k=10) |
| Output | `clustering_pipeline.pkl` — ready for inference on new audio |
| Extras | Cluster→class mapping, confusion matrix, live inference demo |
"""))

# ── Cell 1: imports ───────────────────────────────────────────────────────────
cells.append(code("""\
import os, random, warnings
import numpy as np
import pandas as pd
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm.auto import tqdm
from PIL import Image

import torch
import torchvision.models as models
import torchvision.transforms as transforms

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score, confusion_matrix)
import joblib

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("Imports OK")
"""))

# ── Cell 2: config ────────────────────────────────────────────────────────────
cells.append(code("""\
DATASET_ROOT = Path("UrbanSound8K")
METADATA_CSV = DATASET_ROOT / "UrbanSound8K.csv"
EMBED_DIR    = Path("pretrained_clustering_results")
OUT_DIR      = Path("clustering_model_results")
OUT_DIR.mkdir(exist_ok=True)

PIPELINE_PATH = OUT_DIR / "clustering_pipeline.pkl"

# Audio / mel params (must match Pre-trained_1)
SR         = 22_050
N_FFT      = 2048
HOP_LENGTH = 512
N_MELS     = 128
IMG_SIZE   = 224

KMEANS_K   = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"Embeddings directory: {EMBED_DIR}")
"""))

# ── Cell 3: load or extract embeddings ───────────────────────────────────────
cells.append(code("""\
emb_file = EMBED_DIR / "embeddings.npy"
lbl_file = EMBED_DIR / "labels.npy"

if emb_file.exists() and lbl_file.exists():
    X_raw  = np.load(emb_file)
    y_true = np.load(lbl_file)
    print(f"Loaded cached embeddings: {X_raw.shape}")
else:
    print("No cached embeddings found — extracting from audio files ...")

    # Build feature extractor
    backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    feature_extractor = torch.nn.Sequential(*list(backbone.children())[:-1])
    feature_extractor.eval().to(DEVICE)

    preprocess = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def audio_to_embedding(file_path):
        y, sr = librosa.load(file_path, sr=SR, mono=True)
        mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                                hop_length=HOP_LENGTH, n_mels=N_MELS)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_u8 = ((mel_db - mel_db.min()) /
                  (mel_db.max() - mel_db.min() + 1e-8) * 255).astype(np.uint8)
        img    = Image.fromarray(mel_u8).convert("RGB")
        tensor = preprocess(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            emb = feature_extractor(tensor)
        return emb.squeeze().cpu().numpy()

    meta    = pd.read_csv(METADATA_CSV).sample(frac=1, random_state=SEED).reset_index(drop=True)
    embeddings, labels, errors = [], [], 0
    for _, row in tqdm(meta.itertuples(), total=len(meta), desc="Extracting"):
        fp = DATASET_ROOT / f"fold{row.fold}" / row.slice_file_name
        try:
            embeddings.append(audio_to_embedding(fp))
            labels.append(row.classID)
        except Exception:
            errors += 1

    X_raw  = np.array(embeddings)
    y_true = np.array(labels)
    EMBED_DIR.mkdir(exist_ok=True)
    np.save(emb_file, X_raw)
    np.save(lbl_file, y_true)
    print(f"Extracted {len(X_raw)} embeddings  |  errors: {errors}")
    print(f"Cached to {EMBED_DIR}/")

meta = pd.read_csv(METADATA_CSV)
class_names = sorted(meta["class"].unique())
print(f"\\nClasses: {class_names}")
"""))

# ── Cell 4: fit pipeline ──────────────────────────────────────────────────────
cells.append(code("""\
# Fit: StandardScaler → PCA-50 → K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

pca = PCA(n_components=50, random_state=SEED)
X_pca = pca.fit_transform(X_scaled)
print(f"PCA-50 explains {pca.explained_variance_ratio_.sum()*100:.1f}% of variance")

km = KMeans(n_clusters=KMEANS_K, random_state=SEED, n_init="auto")
cluster_labels = km.fit_predict(X_pca)

ari = adjusted_rand_score(y_true, cluster_labels)
nmi = normalized_mutual_info_score(y_true, cluster_labels)
sil = silhouette_score(X_pca, cluster_labels)
print(f"\\nK-Means (k={KMEANS_K})  ARI={ari:.3f}  NMI={nmi:.3f}  Sil={sil:.3f}")
"""))

# ── Cell 5: cluster → class mapping ──────────────────────────────────────────
cells.append(code("""\
# Assign each cluster the class that appears most in it (majority vote)
cluster_to_classid = {}
for cid in range(KMEANS_K):
    mask = cluster_labels == cid
    if mask.sum() == 0:
        cluster_to_classid[cid] = -1
        continue
    counts = np.bincount(y_true[mask], minlength=len(class_names))
    cluster_to_classid[cid] = int(counts.argmax())

cluster_to_name = {cid: class_names[vid] for cid, vid in cluster_to_classid.items()}

print("Cluster → Class mapping (majority vote):")
for cid in sorted(cluster_to_name):
    mask = cluster_labels == cid
    print(f"  Cluster {cid:2d}  →  {cluster_to_name[cid]:25s}  ({mask.sum()} samples)")
"""))

# ── Cell 6: confusion matrix ──────────────────────────────────────────────────
cells.append(code("""\
# Map cluster predictions to class IDs for comparison
y_pred_mapped = np.array([cluster_to_classid[c] for c in cluster_labels])

cm = confusion_matrix(y_true, y_pred_mapped, labels=list(range(len(class_names))))
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for ax, data, title, fmt in zip(
    axes,
    [cm, cm_norm],
    ["Confusion Matrix (counts)", "Confusion Matrix (row-normalised)"],
    ["d", ".2f"],
):
    sns.heatmap(data, ax=ax, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_xlabel("Predicted class (via cluster majority)")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)

plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: confusion_matrix.png")
"""))

# ── Cell 7: per-class accuracy ────────────────────────────────────────────────
cells.append(code("""\
per_class_acc = cm_norm.diagonal()
acc_df = pd.DataFrame({
    "class":    class_names,
    "accuracy": per_class_acc,
    "n_total":  cm.sum(axis=1),
}).sort_values("accuracy", ascending=False)

print("Per-class accuracy (via cluster majority vote):")
print(acc_df.to_string(index=False))
print(f"\\nMean accuracy: {per_class_acc.mean()*100:.1f}%")

fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar(acc_df["class"], acc_df["accuracy"] * 100,
              color="#4C72B0", edgecolor="k", linewidth=0.7)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Per-class Accuracy — K-Means Clustering", fontsize=12, fontweight="bold")
ax.set_ylim(0, 110)
ax.tick_params(axis="x", rotation=30)
ax.grid(True, axis="y", alpha=0.35)
for bar, v in zip(bars, acc_df["accuracy"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f"{v*100:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "per_class_accuracy.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: per_class_accuracy.png")
"""))

# ── Cell 8: save pipeline ─────────────────────────────────────────────────────
cells.append(code("""\
pipeline = {
    "scaler":           scaler,
    "pca":              pca,
    "kmeans":           km,
    "cluster_to_name":  cluster_to_name,
    "cluster_to_classid": cluster_to_classid,
    "class_names":      class_names,
    "metrics": {"ARI": round(ari, 4), "NMI": round(nmi, 4), "Silhouette": round(sil, 4)},
    "audio_params": {
        "sr": SR, "n_fft": N_FFT, "hop_length": HOP_LENGTH,
        "n_mels": N_MELS, "img_size": IMG_SIZE,
    },
}

joblib.dump(pipeline, PIPELINE_PATH)
print(f"Pipeline saved: {PIPELINE_PATH}")
print(f"  Components: scaler, pca (50-D), kmeans (k={KMEANS_K})")
print(f"  ARI={ari:.3f}  NMI={nmi:.3f}  Sil={sil:.3f}")
"""))

# ── Cell 9: inference function ────────────────────────────────────────────────
cells.append(code("""\
def load_pipeline(path=PIPELINE_PATH):
    return joblib.load(path)

def predict_cluster(audio_path, pipeline_dict, device=None):
    \"\"\"
    Given a path to an audio file, return the predicted cluster ID and class name.

    Parameters
    ----------
    audio_path : str or Path
    pipeline_dict : dict  (loaded from clustering_pipeline.pkl)

    Returns
    -------
    cluster_id : int
    class_name : str
    embedding  : np.ndarray (2048-D)
    \"\"\"
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    p = pipeline_dict["audio_params"]

    # Build feature extractor (cached in a closure for repeated calls)
    backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    fx = torch.nn.Sequential(*list(backbone.children())[:-1]).eval().to(device)

    preprocess = transforms.Compose([
        transforms.Resize((p["img_size"], p["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    y, sr = librosa.load(audio_path, sr=p["sr"], mono=True)
    mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=p["n_fft"],
                                            hop_length=p["hop_length"], n_mels=p["n_mels"])
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_u8 = ((mel_db - mel_db.min()) /
              (mel_db.max() - mel_db.min() + 1e-8) * 255).astype(np.uint8)
    img    = Image.fromarray(mel_u8).convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = fx(tensor).squeeze().cpu().numpy()

    emb_scaled = pipeline_dict["scaler"].transform(emb.reshape(1, -1))
    emb_pca    = pipeline_dict["pca"].transform(emb_scaled)
    cluster_id = int(pipeline_dict["kmeans"].predict(emb_pca)[0])
    class_name = pipeline_dict["cluster_to_name"][cluster_id]

    return cluster_id, class_name, emb

print("predict_cluster() defined.")
print("Usage: cluster_id, class_name, emb = predict_cluster('path/to/audio.wav', pipeline)")
"""))

# ── Cell 10: inference demo ───────────────────────────────────────────────────
cells.append(code("""\
# Demo: run inference on 15 random samples and show results
pl = load_pipeline()
meta_all = pd.read_csv(METADATA_CSV)
demo_rows = meta_all.sample(15, random_state=7).reset_index(drop=True)

print(f"{'File':40s}  {'True class':20s}  {'Predicted':20s}  Match")
print("-" * 95)
correct = 0
for _, row in demo_rows.iterrows():
    fp = DATASET_ROOT / f"fold{row['fold']}" / row["slice_file_name"]
    try:
        cid, cname, _ = predict_cluster(fp, pl, device=DEVICE)
        match = "✓" if cname == row["class"] else "✗"
        if cname == row["class"]:
            correct += 1
        print(f"{row['slice_file_name']:40s}  {row['class']:20s}  {cname:20s}  {match}")
    except Exception as e:
        print(f"{row['slice_file_name']:40s}  ERROR: {e}")

print(f"\\nDemo accuracy: {correct}/{len(demo_rows)} = {correct/len(demo_rows)*100:.0f}%")
"""))

# ── Summary ───────────────────────────────────────────────────────────────────
cells.append(md("""---
## Summary

| Artifact | Path |
|----------|------|
| Pipeline | `clustering_model_results/clustering_pipeline.pkl` |
| Confusion matrix | `clustering_model_results/confusion_matrix.png` |
| Per-class accuracy | `clustering_model_results/per_class_accuracy.png` |

**How to use in production:**
```python
import joblib
pl = joblib.load("clustering_model_results/clustering_pipeline.pkl")
cluster_id, class_name, _ = predict_cluster("my_audio.wav", pl)
print(class_name)
```

**Next steps to improve accuracy:**
- Fine-tune embeddings with audio-native models (VGGish, PANNs CNN14, AST)
- Apply self-supervised contrastive learning on the spectrogram images
- Use semi-supervised methods if a small labelled set is available
"""))

# ── Build notebook ────────────────────────────────────────────────────────────
nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13.7"},
}

NB_PATH = "Clustering_Model_1.ipynb"
with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook written: {NB_PATH}")
