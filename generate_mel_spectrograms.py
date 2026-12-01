"""
generate_mel_spectrograms.py

Takes 20 samples from each of the 10 UrbanSound8K classes, converts each
audio clip to a mel-spectrogram, and saves the image with the class label
embedded in the filename and as a title on the plot.

Output: mel_spectrograms/<class_name>/<class_name>_<index>.png
"""

import os
import random
import pandas as pd
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")          # headless backend – safe for local scripts
import matplotlib.pyplot as plt
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_ROOT  = Path("UrbanSound8K")
METADATA_CSV  = DATASET_ROOT / "UrbanSound8K.csv"
OUTPUT_DIR    = Path("mel_spectrograms")
SAMPLES_PER_CLASS = 20

# Mel-spectrogram parameters
SAMPLE_RATE   = 22050
N_FFT         = 2048
HOP_LENGTH    = 512
N_MELS        = 128
F_MIN         = 0.0
F_MAX         = None          # defaults to sr / 2

RANDOM_SEED   = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── Helpers ───────────────────────────────────────────────────────────────────

def audio_to_mel(file_path: Path) -> np.ndarray:
    """Load audio and return log-power mel-spectrogram (dB scale)."""
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=F_MIN,
        fmax=F_MAX,
    )
    return librosa.power_to_db(mel, ref=np.max)


def save_spectrogram(mel_db: np.ndarray, class_name: str, index: int,
                     out_dir: Path, sr: int = SAMPLE_RATE) -> None:
    """Render the mel-spectrogram to a PNG file labelled with the class name."""
    fig, ax = plt.subplots(figsize=(6, 4))
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        fmin=F_MIN,
        fmax=F_MAX if F_MAX else sr // 2,
        ax=ax,
        cmap="magma",
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(f"Class: {class_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")

    out_path = out_dir / f"{class_name}_{index:02d}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading metadata …")
    df = pd.read_csv(METADATA_CSV)

    classes = sorted(df["class"].unique())
    print(f"Found {len(classes)} classes: {classes}\n")

    total_saved = 0

    for cls in classes:
        cls_df = df[df["class"] == cls]

        # Sample up to SAMPLES_PER_CLASS rows (without replacement)
        sample_rows = cls_df.sample(
            n=min(SAMPLES_PER_CLASS, len(cls_df)),
            random_state=RANDOM_SEED,
        )

        # Create per-class output directory
        cls_out_dir = OUTPUT_DIR / cls
        cls_out_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{cls}]  {len(sample_rows)} samples")

        for idx, (_, row) in enumerate(sample_rows.iterrows(), start=1):
            audio_path = DATASET_ROOT / f"fold{row['fold']}" / row["slice_file_name"]

            if not audio_path.exists():
                print(f"  ⚠ File not found, skipping: {audio_path}")
                continue

            try:
                mel_db   = audio_to_mel(audio_path)
                out_path = save_spectrogram(mel_db, cls, idx, cls_out_dir)
                total_saved += 1
                print(f"  [{idx:02d}/{len(sample_rows)}]  {out_path.name}")
            except Exception as exc:
                print(f"  ✗ Error on {audio_path.name}: {exc}")

        print()

    print(f"Done. {total_saved} mel-spectrogram images saved to '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()
