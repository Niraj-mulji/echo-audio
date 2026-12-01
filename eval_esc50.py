"""
eval_esc50.py — Evaluate echo_deploy.pt on the ESC-50 subset
=============================================================
Tests all audio files listed in esc50_subset.csv and produces:
  • Per-class accuracy
  • Overall accuracy
  • Confusion matrix (saved to eval_confusion_matrix.png)

Usage
-----
    python eval_esc50.py

Paths (edit below if needed)
-----------------------------
    MODEL_PATH   : echo_app/echo_deploy.pt
    AUDIO_DIR    : esc50/audio/
    META_CSV     : esc50/meta/esc50_subset.csv
    OUTPUT_PNG   : eval_confusion_matrix.png
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa

# ── Paths ───────────────────────────────────────────────────────────────────
BASE        = Path(__file__).parent
MODEL_PATH  = BASE / "echo_app" / "echo_deploy.pt"
AUDIO_DIR   = BASE / "esc50" / "audio"
META_CSV    = BASE / "esc50" / "meta" / "esc50_subset.csv"
OUTPUT_PNG  = BASE / "eval_confusion_matrix.png"

# ── ESC-50 category  →  UrbanSound8K model class name ───────────────────────
# Only the 4 categories present in the subset are mapped.
ESC_TO_MODEL = {
    "dog":      "dog_bark",
    "car_horn": "car_horn",
    "engine":   "engine_idling",
    "siren":    "siren",
}


# ══════════════════════════════════════════════════════════════════════════════
# Model architecture  (must match echo_deploy.ipynb exactly)
# ══════════════════════════════════════════════════════════════════════════════

class StudentEncoder(nn.Module):
    def __init__(self, n_mels: int = 128, emb_dim: int = 512):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1,  64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64,  128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(512, emb_dim))

    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)), p=2, dim=-1)


# ══════════════════════════════════════════════════════════════════════════════
# Load model
# ══════════════════════════════════════════════════════════════════════════════

def load_model(model_path: Path):
    ckpt    = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg     = ckpt["config"]
    encoder = StudentEncoder(n_mels=cfg["n_mels"], emb_dim=cfg["emb_dim"])
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    encoder.eval()
    head    = nn.Linear(cfg["emb_dim"], ckpt["n_classes"])
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()
    return encoder, head, ckpt["class_names"], cfg


print(f"Loading model: {MODEL_PATH}")
ENCODER, HEAD, CLASS_NAMES, MODEL_CFG = load_model(MODEL_PATH)
print(f"Model classes : {CLASS_NAMES}\n")

# Build index lookup once
CLASS_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}


# ══════════════════════════════════════════════════════════════════════════════
# Audio preprocessing  (identical to training pipeline)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_audio(audio_path: str) -> np.ndarray:
    cfg        = MODEL_CFG
    sr         = cfg["sr"]
    target_len = int(sr * cfg["target_dur"])

    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    y_trim, _ = librosa.effects.trim(y, top_db=cfg["trim_top_db"])

    peak = float(np.max(np.abs(y_trim)))
    if peak < 1e-6:
        y_norm = np.zeros(target_len, dtype=np.float32)
    else:
        y_norm = (y_trim / peak).astype(np.float32)

    if len(y_norm) <= target_len:
        y_clean = np.zeros(target_len, dtype=np.float32)
        y_clean[:len(y_norm)] = y_norm
    else:
        energy  = np.convolve(y_norm ** 2, np.ones(target_len), mode="valid")
        start   = int(np.argmax(energy))
        y_clean = y_norm[start : start + target_len]

    S      = librosa.feature.melspectrogram(
        y=y_clean, sr=sr,
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"],
        fmax=sr // 2,
    )
    mel_db = librosa.power_to_db(S, ref=np.max).astype(np.float32)

    t = cfg["t_frames"]
    if mel_db.shape[1] < t:
        mel_db = np.pad(mel_db, ((0, 0), (0, t - mel_db.shape[1])), mode="constant")
    mel_db = mel_db[:, :t]
    return mel_db


# ══════════════════════════════════════════════════════════════════════════════
# Inference
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_class(mel_db: np.ndarray) -> str:
    mel_t  = torch.from_numpy(mel_db).unsqueeze(0).unsqueeze(0)
    emb    = ENCODER(mel_t)
    logits = HEAD(emb)
    probs  = F.softmax(logits, dim=-1).squeeze()
    return CLASS_NAMES[int(probs.argmax())]


# ══════════════════════════════════════════════════════════════════════════════
# Main evaluation loop
# ══════════════════════════════════════════════════════════════════════════════

def main():
    df = pd.read_csv(META_CSV)

    # Only keep rows whose ESC-50 category has a model mapping
    df = df[df["category"].isin(ESC_TO_MODEL)].copy()
    df["model_label"] = df["category"].map(ESC_TO_MODEL)

    print(f"Files to evaluate : {len(df)}")
    print(f"Class distribution:\n{df['category'].value_counts().to_string()}\n")

    # Ordered list of the 4 mapped classes (for confusion matrix axes)
    eval_classes = sorted(ESC_TO_MODEL.values())

    y_true, y_pred, errors = [], [], []

    for _, row in df.iterrows():
        audio_path = AUDIO_DIR / row["filename"]
        if not audio_path.exists():
            errors.append(f"MISSING: {audio_path.name}")
            continue

        try:
            mel_db    = preprocess_audio(str(audio_path))
            predicted = predict_class(mel_db)
        except Exception as e:
            errors.append(f"ERROR  : {audio_path.name} — {e}")
            continue

        y_true.append(row["model_label"])
        y_pred.append(predicted)

    if errors:
        print("Skipped files:")
        for msg in errors:
            print(f"  {msg}")
        print()

    # ── Metrics ──────────────────────────────────────────────────────────────
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    overall_acc = np.mean(y_true == y_pred) * 100
    print(f"Overall accuracy : {overall_acc:.1f}%  ({np.sum(y_true == y_pred)}/{len(y_true)})\n")

    print("Per-class accuracy:")
    for cls in eval_classes:
        mask = y_true == cls
        if mask.sum() == 0:
            print(f"  {cls:<20}  —  no samples")
            continue
        acc = np.mean(y_pred[mask] == cls) * 100
        n   = mask.sum()
        print(f"  {cls:<20}  {acc:5.1f}%  ({int(np.sum(y_pred[mask] == cls))}/{n})")

    # ── Confusion matrix ─────────────────────────────────────────────────────
    n = len(eval_classes)
    cm = np.zeros((n, n), dtype=int)
    cls_idx = {c: i for i, c in enumerate(eval_classes)}

    for t, p in zip(y_true, y_pred):
        if t in cls_idx and p in cls_idx:
            cm[cls_idx[t], cls_idx[p]] += 1

    # Normalised (row = true, col = predicted)
    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_norm  = cm / row_sums * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"ESC-50 Subset Evaluation — echo_deploy.pt\n"
        f"Overall Accuracy: {overall_acc:.1f}%  ({len(y_true)} files)",
        fontsize=13, fontweight="bold",
    )

    labels = [c.replace("_", "\n") for c in eval_classes]

    for ax, data, title, fmt in [
        (axes[0], cm,      "Counts",           "d"),
        (axes[1], cm_norm, "Row-normalised (%)", ".1f"),
    ]:
        im = ax.imshow(data, cmap="Blues", aspect="auto")
        ax.set_xticks(range(n)); ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True", fontsize=10)
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, shrink=0.8)

        threshold = data.max() / 2
        for i in range(n):
            for j in range(n):
                val = data[i, j]
                ax.text(j, i, f"{val:{fmt}}", ha="center", va="center",
                        fontsize=9, color="white" if val > threshold else "black")

    plt.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
    print(f"\nConfusion matrix saved: {OUTPUT_PNG}")
    plt.close(fig)


if __name__ == "__main__":
    main()