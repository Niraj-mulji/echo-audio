"""
echo_mach1.py — Audio Classification App
=============================================
Uses the echo_deploy.pt model (trained on UrbanSound8K) to classify
environmental audio into one of 10 classes.

Usage
-----
    python echo_mach1.py

Then open the URL shown in the terminal (usually http://127.0.0.1:7860).

Requirements
------------
    pip install gradio librosa torch numpy matplotlib

Model
-----
echo_deploy.pt must be in the same folder as this script:
    echo_app/echo_deploy.pt
"""

import warnings
warnings.filterwarnings("ignore")

import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import librosa
import librosa.display
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr

# ── Model path ─────────────────────────────────────────────────────────────
# Update this if your echo_deploy.pt is in a different location.
MODEL_PATH = Path(__file__).parent / "echo_deploy.pt"

# ── Supported audio formats ────────────────────────────────────────────────
SUPPORTED_FORMATS = [".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".au"]


# ══════════════════════════════════════════════════════════════════════════════
# Model architecture  (must match echo_deploy.ipynb exactly)
# ══════════════════════════════════════════════════════════════════════════════

class StudentEncoder(nn.Module):
    """4-block VGG-style CNN.  Input: (B,1,128,173)  Output: (B,512) L2-normed."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone(x)), p=2, dim=-1)


# ══════════════════════════════════════════════════════════════════════════════
# Model loading
# ══════════════════════════════════════════════════════════════════════════════

def load_model(model_path: Path):
    """Load encoder + head from echo_deploy.pt.  Returns (encoder, head, class_names, config)."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            f"Place echo_deploy.pt in: {model_path.parent}"
        )

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg  = ckpt["config"]

    encoder = StudentEncoder(n_mels=cfg["n_mels"], emb_dim=cfg["emb_dim"])
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    encoder.eval()

    head = nn.Linear(cfg["emb_dim"], ckpt["n_classes"])
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()

    return encoder, head, ckpt["class_names"], cfg


# ── Load once at startup ────────────────────────────────────────────────────
print(f"Loading model from: {MODEL_PATH}")
try:
    ENCODER, HEAD, CLASS_NAMES, MODEL_CFG = load_model(MODEL_PATH)
    print(f"Model loaded OK  |  classes: {CLASS_NAMES}")
except FileNotFoundError as e:
    print(f"\n[ERROR] {e}\n")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
# Audio preprocessing  (identical to echo_deploy.ipynb training pipeline)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_audio(audio_path: str) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Load → clean → log-mel spectrogram.

    Returns
    -------
    mel_db   : (N_MELS, T_FRAMES) float32  — spectrogram fed to the model
    y_clean  : (TARGET_LEN,) float32       — cleaned waveform for visualisation
    sr       : int                         — sample rate
    """
    cfg        = MODEL_CFG
    sr         = cfg["sr"]
    target_len = int(sr * cfg["target_dur"])

    # 1. Load
    y, _ = librosa.load(audio_path, sr=sr, mono=True)

    # 2. Trim silence
    y_trim, _ = librosa.effects.trim(y, top_db=cfg["trim_top_db"])

    # 3. Peak normalise
    peak = float(np.max(np.abs(y_trim)))
    if peak < 1e-6:
        y_norm = np.zeros(target_len, dtype=np.float32)
    else:
        y_norm = (y_trim / peak).astype(np.float32)

    # 4. Crop to loudest TARGET_DUR window (or pad if shorter)
    if len(y_norm) <= target_len:
        y_clean = np.zeros(target_len, dtype=np.float32)
        y_clean[:len(y_norm)] = y_norm
    else:
        energy  = np.convolve(y_norm ** 2, np.ones(target_len), mode="valid")
        start   = int(np.argmax(energy))
        y_clean = y_norm[start : start + target_len]

    # 5. Log-mel spectrogram
    S    = librosa.feature.melspectrogram(
        y=y_clean, sr=sr,
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"],
        fmax=sr // 2,
    )
    mel_db = librosa.power_to_db(S, ref=np.max).astype(np.float32)

    # 6. Pad / crop to fixed T_FRAMES
    t = cfg["t_frames"]
    if mel_db.shape[1] < t:
        mel_db = np.pad(mel_db, ((0, 0), (0, t - mel_db.shape[1])), mode="constant")
    mel_db = mel_db[:, :t]

    return mel_db, y_clean, sr


# ══════════════════════════════════════════════════════════════════════════════
# Inference
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def classify(mel_db: np.ndarray) -> tuple[str, dict, np.ndarray]:
    """
    Run encoder + head on a pre-processed mel spectrogram.

    Returns
    -------
    top_class   : str           — predicted class name
    scores      : dict          — {class_name: confidence_pct} for all 10 classes
    probs       : np.ndarray    — (10,) softmax probabilities
    """
    mel_t  = torch.from_numpy(mel_db).unsqueeze(0).unsqueeze(0)   # (1,1,F,T)
    emb    = ENCODER(mel_t)                                         # (1,512)
    logits = HEAD(emb)                                              # (1,10)
    probs  = F.softmax(logits, dim=-1).squeeze().numpy()            # (10,)

    order      = np.argsort(probs)[::-1]
    top_class  = CLASS_NAMES[order[0]]
    scores     = {CLASS_NAMES[i]: round(float(probs[i]) * 100, 2) for i in order}

    return top_class, scores, probs


# ══════════════════════════════════════════════════════════════════════════════
# Visualisation helpers
# ══════════════════════════════════════════════════════════════════════════════

# Class colours — one per class, consistent across runs
_COLOURS = [cm.tab10(i / 10) for i in range(10)]
_CLASS_COLOUR = {name: _COLOURS[i] for i, name in enumerate(sorted(CLASS_NAMES))}


def make_confidence_chart(scores: dict) -> plt.Figure:
    """Horizontal bar chart of all 10 class confidences, sorted descending."""
    names  = list(scores.keys())
    values = list(scores.values())
    colors = [_CLASS_COLOUR[n] for n in names]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(names, values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Confidence (%)", fontsize=11)
    ax.set_title("Classification Confidence", fontsize=12, fontweight="bold")
    ax.set_xlim(0, 105)
    ax.axvline(10, color="gray", linestyle="--", linewidth=0.6, alpha=0.5)

    for bar, val in zip(bars, values):
        if val >= 1.0:
            ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=9)

    # Highlight the top bar
    bars[0].set_edgecolor("black")
    bars[0].set_linewidth(1.5)

    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def make_spectrogram_plot(mel_db: np.ndarray, y_clean: np.ndarray, sr: int,
                           predicted_class: str) -> plt.Figure:
    """Two-panel figure: waveform (top) + log-mel spectrogram (bottom)."""
    cfg    = MODEL_CFG
    t_axis = np.linspace(0, cfg["target_dur"], len(y_clean))

    fig, axes = plt.subplots(2, 1, figsize=(8, 5),
                              gridspec_kw={"height_ratios": [1, 2.5]})
    fig.suptitle(f"Predicted: {predicted_class.upper().replace('_', ' ')}",
                 fontsize=13, fontweight="bold",
                 color=_CLASS_COLOUR.get(predicted_class, "black"))

    # Waveform
    ax = axes[0]
    ax.plot(t_axis, y_clean, color="steelblue", linewidth=0.6, alpha=0.8)
    ax.set_ylabel("Amplitude", fontsize=9)
    ax.set_xlim(0, cfg["target_dur"])
    ax.set_title("Waveform", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelbottom=False)

    # Log-mel spectrogram
    ax = axes[1]
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=cfg["hop_length"],
        x_axis="time",
        y_axis="mel",
        fmax=sr // 2,
        ax=ax,
        cmap="magma",
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB", label="dB")
    ax.set_title("Log-Mel Spectrogram", fontsize=10)

    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Main prediction function (called by Gradio)
# ══════════════════════════════════════════════════════════════════════════════

def predict(audio_path: str | None):
    """End-to-end pipeline: audio file → classification + visualisations."""
    if audio_path is None:
        return (
            "No file uploaded.",
            None,
            None,
            "Upload a WAV, MP3, FLAC, or OGG file to classify.",
        )

    ext = Path(audio_path).suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        return (
            f"Unsupported format: {ext}",
            None,
            None,
            f"Please upload one of: {', '.join(SUPPORTED_FORMATS)}",
        )

    # ── Preprocess ────────────────────────────────────────────────────────
    try:
        mel_db, y_clean, sr = preprocess_audio(audio_path)
    except Exception as e:
        return (f"Preprocessing error: {e}", None, None, str(e))

    # ── Classify ──────────────────────────────────────────────────────────
    try:
        top_class, scores, probs = classify(mel_db)
    except Exception as e:
        return (f"Inference error: {e}", None, None, str(e))

    # ── Build result text ─────────────────────────────────────────────────
    top_conf = scores[top_class]
    second   = list(scores.items())[1]

    result_md = (
        f"## Predicted Class\n\n"
        f"### `{top_class.replace('_', ' ').title()}`\n\n"
        f"**Confidence:** {top_conf:.1f}%\n\n"
        f"**Runner-up:** {second[0].replace('_', ' ').title()} — {second[1]:.1f}%\n\n"
        f"---\n"
        f"*File:* `{Path(audio_path).name}`  |  "
        f"*Duration cropped to:* {MODEL_CFG['target_dur']:.0f}s  |  "
        f"*SR:* {MODEL_CFG['sr']:,} Hz"
    )

    # ── Figures ───────────────────────────────────────────────────────────
    conf_fig = make_confidence_chart(scores)
    spec_fig = make_spectrogram_plot(mel_db, y_clean, sr, top_class)

    # Detail text for the info box
    detail = (
        "All class confidences:\n"
        + "\n".join(f"  {n:<22} {v:>6.2f}%" for n, v in scores.items())
    )

    return result_md, conf_fig, spec_fig, detail


# ══════════════════════════════════════════════════════════════════════════════
# Gradio UI
# ══════════════════════════════════════════════════════════════════════════════

DESCRIPTION = """
**Echo Mach 1 — Environmental Audio Classifier**

Upload an audio file (WAV · MP3 · FLAC · OGG · M4A) and the model will identify which
of the 10 UrbanSound8K environmental sound classes it belongs to.

| Class | Class | Class |
|-------|-------|-------|
| Air Conditioner | Car Horn | Children Playing |
| Dog Bark | Drilling | Engine Idling |
| Gun Shot | Jackhammer | Siren |
| Street Music | | |

*Model: StudentEncoder (VGG-style CNN) distilled from CLAP teacher · Trained on UrbanSound8K (8,732 clips)*
"""

with gr.Blocks(title="Echo Mach 1", theme=gr.themes.Base()) as app:

    gr.Markdown("# Echo Mach 1 — Audio Classifier")
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                label="Upload Audio File",
                type="filepath",
                sources=["upload"],
            )
            classify_btn = gr.Button("Classify", variant="primary", size="lg")

            info_box = gr.Textbox(
                label="All Class Scores",
                lines=12,
                interactive=False,
                placeholder="Results will appear here after classification...",
            )

        with gr.Column(scale=2):
            result_md   = gr.Markdown("*Upload a file and click Classify.*")
            conf_plot   = gr.Plot(label="Confidence Chart")
            spec_plot   = gr.Plot(label="Waveform + Spectrogram")

    classify_btn.click(
        fn=predict,
        inputs=[audio_input],
        outputs=[result_md, conf_plot, spec_plot, info_box],
    )

    gr.Markdown(
        "---\n"
        f"Model: `{MODEL_PATH.name}`  |  "
        f"Classes: {len(CLASS_NAMES)}  |  "
        "Curtin ICP project"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\nEcho Mach 1 starting...")
    print(f"Model  : {MODEL_PATH}")
    print(f"Classes: {CLASS_NAMES}\n")
    app.launch(inbrowser=True)
