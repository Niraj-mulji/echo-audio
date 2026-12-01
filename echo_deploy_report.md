# echo_deploy — Technical Report

**Project:** Echo — Environmental Audio Classification  
**Notebook:** `echo_deploy.ipynb`  
**Output:** `echo_deploy.pt` — single deployable model file  
**Dataset:** UrbanSound8K (8,732 clips, 10 classes)

---

## 1. Overview

`echo_deploy.ipynb` is the final stage of the Echo pipeline. Its purpose is to produce a single, self-contained model file (`echo_deploy.pt`) that can classify any new environmental audio clip into one of ten categories without requiring access to the original dataset, training code, or any supporting notebooks.

The notebook builds on lessons from the full development pipeline:

| Prior notebook | What was learned |
|----------------|-----------------|
| mach3 | CLAP embeddings produce the best unsupervised structure (ARI=0.70 vs 0.42 for CNN14) |
| mach5 | HDBSCAN with `mcs=50, ms=20` achieves ARI=0.883 in-sample, but this does not generalise |
| clap_baseline | Out-of-sample ARI drops to 0.036 without a parametric encoder |
| echo_student | A VGG-style CNN distilled from CLAP achieves K-Means ARI=0.610, Acc=74.6% across 10 honest folds |
| ICP report comparison | Identified weighted class sampling and additional augmentation as high-priority improvements |

The deployment model addresses two specific weaknesses identified from the ICP report: underrepresented classes (`car_horn`, `gun_shot`) and limited augmentation diversity.

---

## 2. Machine Learning Concepts

### 2.1 Knowledge Distillation

Knowledge distillation is a technique for transferring the capabilities of a large, complex model (the **teacher**) into a smaller, faster model (the **student**). Rather than training the student from scratch on raw labels, it is trained to reproduce the teacher's internal representations.

**Why this was used:**  
The teacher is CLAP (Contrastive Language-Audio Pretraining), a large model pre-trained on 630,000 audio-text pairs. CLAP produces 512-dimensional embeddings that naturally organise audio by acoustic content — the clusters it forms closely match the true UrbanSound8K classes. However, CLAP is non-parametric with respect to new audio: it requires a full forward pass through its large transformer backbone for every clip, and it cannot be exported as a lightweight standalone file.

The student CNN is 50× smaller, runs on CPU in milliseconds, and after distillation retains the structural quality of CLAP's embedding space. Crucially, because it is a fully parametric model (a fixed-size neural network), it generalises to audio it has never seen — unlike HDBSCAN, which requires the full training dataset to be present at inference time.

**How it works in the notebook:**  
CLAP embeddings for all 8,732 clips are pre-computed and cached (`teacher_clap_embs.npy`). During student training, for each batch of mel spectrograms the student produces its own 512-dim embeddings, which are compared to the cached CLAP embeddings using cosine distillation loss. The CLAP embeddings are detached from the computation graph — they provide targets, not gradients.

---

### 2.2 Log-Mel Spectrogram

A spectrogram represents how the frequency content of an audio signal changes over time. A **mel spectrogram** applies a mel filter bank — a set of overlapping triangular filters spaced on the mel scale — to group raw frequency bins into perceptually meaningful bands. The mel scale compresses high frequencies (where human hearing is less sensitive) and expands low frequencies. The **log** transform is then applied to convert power values to decibels.

The result is a 2D image (frequency bands × time frames) that captures both what the sound contains and how it evolves.

**Configuration used:**

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `SR` | 22,050 Hz | Sample rate — audio resampled to this before processing |
| `N_MELS` | 128 | Number of mel frequency bands (rows of the image) |
| `N_FFT` | 1,024 | Short-time Fourier transform window size in samples |
| `HOP_LENGTH` | 512 | Step size between STFT windows — controls time resolution |
| `T_FRAMES` | 173 | Number of time frames = 1 + (22050×4) / 512 |
| Output shape | (128, 173) | Frequency × Time — the input image to the CNN |

**Why these values:**  
`N_FFT=1024` at 22,050 Hz gives a frequency resolution of ~21.5 Hz per bin, sufficient to distinguish environmental sound textures. `HOP_LENGTH=512` gives ~50% overlap between windows, balancing time resolution and computation. 128 mel bins is a standard value used across the audio deep learning literature and captures the full perceptual range.

---

### 2.3 Audio Cleaning Pipeline

Before computing the mel spectrogram, each clip passes through a three-stage cleaning pipeline that ensures consistent input length and amplitude regardless of the original recording conditions.

**Stage 1 — Silence trimming:**  
`librosa.effects.trim` removes leading and trailing silence below a threshold of 20 dB. This ensures the model sees actual sound content rather than quiet periods at the start or end of a recording.

**Stage 2 — Peak normalisation:**  
The waveform is divided by its peak absolute amplitude, scaling all clips to the range [-1, 1]. This removes loudness differences between recordings that would otherwise produce spurious variation in the mel spectrogram.

**Stage 3 — Loudest-window crop:**  
The cleaned clip is trimmed or padded to exactly 4 seconds (88,200 samples at 22,050 Hz). For clips longer than 4 seconds, a sliding window finds the 4-second segment with the highest total energy — capturing the most acoustically rich portion rather than arbitrarily taking the first 4 seconds.

**Why consistent length matters:**  
The CNN has a fixed input shape (1, 128, 173). Every clip must produce a mel spectrogram of exactly this size. The cleaning pipeline guarantees this while also maximising signal quality.

---

### 2.4 Convolutional Neural Network Architecture (StudentEncoder)

The student encoder is a **VGG-style CNN** — a deep stack of convolutional blocks that progressively extract higher-level features from the mel spectrogram image.

```
Input:  (batch, 1, 128, 173)  — 1-channel "image" of N_MELS × T_FRAMES

Block 1:  Conv2d(1→64)   × 2  + BatchNorm + ReLU  → MaxPool(2,2)   → (64,  64, 86)
Block 2:  Conv2d(64→128) × 2  + BatchNorm + ReLU  → MaxPool(2,2)   → (128, 32, 43)
Block 3:  Conv2d(128→256)× 2  + BatchNorm + ReLU  → MaxPool(2,2)   → (256, 16, 21)
Block 4:  Conv2d(256→512)× 1  + BatchNorm + ReLU  → AdaptiveAvgPool(1,1) → (512, 1, 1)

Head:     Flatten  →  Linear(512, 512)  →  L2-normalise
Output:   (batch, 512)   — unit-norm embedding vector
```

**Convolutional layers:**  
Each `Conv2d(in, out, kernel=3, padding=1)` applies `out` learnable 3×3 filters across the entire spectrogram, detecting local patterns (tonal textures, transients, harmonic structures). Padding=1 preserves the spatial dimensions after each convolution.

**Batch Normalisation:**  
After each convolution, `BatchNorm2d` normalises the activations across the batch to have zero mean and unit variance. This stabilises training by preventing internal covariate shift — the phenomenon where the distribution of each layer's inputs changes during training, forcing subsequent layers to constantly adapt. Practically, it allows higher learning rates and makes the network less sensitive to weight initialisation.

**ReLU activation:**  
`ReLU(x) = max(0, x)` introduces non-linearity. Without it, the entire network would collapse to a single linear transformation regardless of depth. ReLU is computationally cheap and does not suffer from the vanishing gradient problem that affects sigmoid and tanh activations.

**MaxPool(2,2):**  
Downsamples the feature map by taking the maximum value in each 2×2 region. This halves both spatial dimensions, making the network progressively more spatially invariant (a jackhammer sound that starts at slightly different time positions should produce the same embedding) and reducing computation.

**AdaptiveAvgPool(1,1):**  
The final pooling layer reduces the feature map to a single value per channel regardless of the input spatial dimensions. This makes the architecture robust to small changes in input size.

**L2 normalisation:**  
The final embedding is divided by its Euclidean norm, constraining it to lie on a unit hypersphere. This is necessary for cosine distillation loss to function correctly — it ensures that the cosine similarity between student and teacher embeddings is purely about direction, not magnitude. It also means all embeddings are directly comparable by dot product or cosine distance at inference time.

**Total parameters: 2.59 million** — small enough to run in real time on CPU.

---

### 2.5 Distillation Loss

The encoder is trained with a two-term loss function:

```
L = L_cos  +  λ_var × L_var

L_cos = 1 − mean( cosine_similarity(student_emb, teacher_emb) )
L_var = mean( relu(1 − std_d) )    where std_d = per-dimension std across the batch
λ_var = 0.04
```

**Cosine distillation loss (L_cos):**  
Cosine similarity measures the angle between two vectors, ignoring their magnitude. A value of 1 means the vectors point in exactly the same direction; 0 means they are orthogonal; −1 means they point in opposite directions. `L_cos = 1 − cosine_similarity` is therefore 0 when the student perfectly matches the teacher, and increases as they diverge. This is the primary training signal — the student learns to map each mel spectrogram to a point in embedding space that is directionally consistent with where CLAP would map it.

**Variance regularisation loss (L_var):**  
Without this term, the cosine loss alone can be minimised by collapsing all embeddings to a single point or a low-dimensional subspace. If every audio clip maps to the same vector, the cosine similarity between student and teacher is maximised trivially but the embeddings are useless for classification. The variance regularisation term penalises any embedding dimension whose standard deviation across the batch falls below 1.0. `relu(1 − std)` is zero when the dimension is spread out (std ≥ 1) and positive otherwise. This forces the 512 dimensions to remain actively used and diverse. The weight λ=0.04 was set during echo_student development — small enough not to overwhelm the distillation signal, large enough to prevent collapse.

---

### 2.6 Weighted Random Sampling

The UrbanSound8K dataset is not perfectly balanced. Some classes have fewer than 700 clips while others have nearly 1,000. The ICP report identified `car_horn` and `gun_shot` as particularly underrepresented, and the confusion matrices from echo_student confirmed these classes were most frequently misclassified.

`WeightedRandomSampler` addresses this by assigning each training sample a probability of being drawn that is inversely proportional to its class frequency:

```
sample_weight[i]  =  1 / count(class_of_sample_i)
```

Samples from smaller classes are drawn more frequently; samples from larger classes are drawn less frequently. Over a full epoch, the model sees approximately equal numbers of examples from each class regardless of the original imbalance.

**Why this matters for distillation:**  
The CLAP teacher produces embeddings for all classes. If `car_horn` clips appear only 1/10 as often as other classes during training, the student's ability to reproduce CLAP's representation of that class will be weaker. Weighted sampling ensures the student sees enough `car_horn` and `gun_shot` examples to fully learn their embedding regions.

Weighted sampling is applied to **both** the encoder training and the head training, with the same per-sample weights.

---

### 2.7 Enhanced Augmentation

Data augmentation artificially increases the diversity of the training set by applying random transformations to each sample. The model must learn representations that are invariant to these transformations, improving generalisation to real-world audio that may differ from the training clips.

Four augmentation techniques are applied in sequence for every training sample:

**1. Gain jitter (probability 0.6)**  
The mel spectrogram values are multiplied by a random scalar drawn uniformly from [0.75, 1.35]. In log-dB space this is equivalent to adding a constant offset across all frequencies — simulating recordings made at different distances from the sound source or with different microphone sensitivities. The model learns to classify based on spectral shape rather than absolute loudness.

**2. Gaussian noise (probability 0.6)**  
Random noise with standard deviation up to 5% of the spectrogram's own standard deviation is added to all spectrogram values. This simulates background noise present in real-world recordings — microphone noise, wind interference, distant ambient sounds. Crucially, the noise level is scaled relative to the spectrogram's own content, so quiet clips receive proportionally smaller perturbations.

**3. Time shift (probability 0.6)**  
The spectrogram is rolled along the time axis by a random amount between −20 and +20 frames (approximately ±0.47 seconds). A circular roll is used rather than a zero-padded shift, which would introduce an artificial silence boundary. This simulates the same sound occurring at slightly different times within the 4-second window — the model learns that the temporal position of a sound should not affect its identity.

**4. SpecAugment (always applied)**  
Two pairs of random masks are applied: one zeroing out up to 30 consecutive time frames (forcing the model to identify sounds even when part of their temporal evolution is obscured) and one zeroing up to 20 consecutive frequency bins (forcing robustness to partial frequency occlusion). SpecAugment was originally developed for speech recognition and has been widely adopted in audio classification. It was included in echo_student and retained here as the baseline augmentation.

The gain jitter, noise, and time shift are each applied with probability 0.6 rather than probability 1.0. This means each training sample has a different augmentation profile on every epoch, maximising diversity without making the transformations so aggressive that the spectrogram loses its semantic content.

---

### 2.8 AdamW Optimiser

The encoder and head are both trained with **AdamW** rather than the standard Adam optimiser used in echo_student.

Standard Adam computes per-parameter adaptive learning rates using estimates of the first and second moments of the gradient. It is effective but has a known flaw: its implementation of L2 weight decay is coupled to the gradient-based update, meaning the effective regularisation strength varies depending on the learning rate history of each parameter.

**AdamW** decouples weight decay from the gradient update — it applies the weight decay term directly to the parameters rather than adding it to the gradient. This restores the intended behaviour of L2 regularisation: penalising large weights uniformly, independent of gradient history. In practice, AdamW consistently outperforms Adam on tasks where weight decay is important for generalisation, which includes this setting where the model must generalise to audio from different recording conditions.

---

### 2.9 Cosine Annealing Learning Rate Schedule

The learning rate follows a cosine decay from its initial value (`LR=1e-3`) to near zero over the course of training. The cosine schedule takes the form:

```
lr(t) = lr_min + 0.5 × (lr_max − lr_min) × (1 + cos(π × t / T_max))
```

where `t` is the current epoch and `T_max` is the total number of epochs.

**Why not a fixed learning rate:**  
A high fixed learning rate enables fast progress early in training but causes the model to overshoot minima later. A suddenly reduced learning rate ("step decay") works but the hard transition can cause instability. Cosine annealing provides a smooth, gradual reduction — the model takes large steps early when the loss landscape is broad and small, precise steps later when it is approaching a minimum. Empirically this produces better final convergence than fixed or step-decay schedules.

---

### 2.10 Linear Classification Head and the Two-Stage Training Strategy

After encoder training, the backbone weights are **frozen** — no gradient flows through them. A single `Linear(512 → 10)` layer is then trained on pre-extracted embeddings using cross-entropy loss.

**Why freeze the encoder:**  
The encoder was trained without any class labels via distillation. Its purpose is to produce a general-purpose audio embedding that captures the underlying acoustic structure. If the encoder were updated during head training (end-to-end fine-tuning), it might specialise towards the specific characteristics of the training set rather than maintaining the broad representational quality that CLAP originally gave it. Freezing the encoder preserves the distilled knowledge and makes head training deterministic and fast.

**Why a single linear layer:**  
The choice of a single linear layer is deliberate and methodologically important. If the embeddings require a deep non-linear classifier to separate the classes, it suggests the embedding space itself is not well-organised for the task. A linear layer can only draw flat decision boundaries in 512-dimensional space. If a simple linear layer achieves high accuracy, it is strong evidence that the encoder has already done the heavy lifting — the classes are **linearly separable** in the embedding space, meaning the encoder has learned a genuinely structured representation.

This is the same principle used in linear probing evaluations for self-supervised learning models such as SimCLR, DINO, and CLIP — it is the standard benchmark for assessing the quality of unsupervised representations.

**Class-weighted cross-entropy loss:**  
CrossEntropyLoss computes the negative log-likelihood of the correct class under the softmax distribution:

```
L = −log( exp(logit_correct) / Σ exp(logit_k) )
```

Standard cross-entropy treats all classes equally. Class-weighted cross-entropy multiplies each sample's loss by the inverse frequency weight of its class. This means an error on a `car_horn` sample (rare class) contributes more to the total loss than an error on a `street_music` sample (common class), pushing the head to prioritise correct classification of underrepresented categories.

---

### 2.11 Softmax and Confidence Scores

At inference time, the linear head produces 10 raw output values called **logits** — one per class. Logits have no inherent probabilistic interpretation. The **softmax** function converts them to a probability distribution:

```
softmax(z_i) = exp(z_i) / Σ_k exp(z_k)
```

The outputs sum to 1.0 and each is in the range (0, 1), making them directly interpretable as classification confidence percentages. The class with the highest softmax probability is reported as the prediction. Softmax preserves the relative ordering of the logits while amplifying differences — a logit that is only slightly higher than its competitors will, after softmax, appear as a clearly higher probability.

---

## 3. The Full Pipeline

The complete flow from raw audio to a class prediction is:

```
Raw audio file  (any format, any duration)
        │
        ▼  librosa.load(sr=22050)
Waveform (22050 Hz)
        │
        ▼  trim → peak normalise → loudest 4s crop
Cleaned waveform  (88200 samples)
        │
        ▼  melspectrogram(n_fft=1024, hop=512, n_mels=128) → power_to_db()
Log-mel spectrogram  (128 × 173)
        │
        ▼  unsqueeze → (1, 1, 128, 173) tensor
        │
        ▼  StudentEncoder (4-block VGG CNN)
512-dim L2-normalised embedding
        │
        ▼  Linear(512 → 10)
10 class logits
        │
        ▼  softmax
Probability distribution over 10 classes
        │
        ▼  argmax
Predicted class + confidence %
```

---

## 4. Deployment Package

The `echo_deploy.pt` file is saved as a Python dictionary containing everything needed to reproduce inference:

| Key | Content |
|-----|---------|
| `encoder_state_dict` | All 2.59M trained weights of the StudentEncoder |
| `head_state_dict` | 5,130 weights of the Linear(512→10) head |
| `class_names` | List of 10 class name strings in classID order |
| `n_classes` | 10 |
| `config` | All audio preprocessing parameters (sr, n_mels, n_fft, hop_length, t_frames, emb_dim) |
| `training_info` | Dataset used, teacher model, epochs, augmentation description, in-sample accuracy |

Saving the config inside the model file is critical for long-term reproducibility. If the preprocessing parameters were not saved, any future user would need to independently determine the correct values — a mismatch of even a single parameter (e.g., different hop_length) would produce silent, hard-to-diagnose errors where the model produces confident but wrong predictions.

---

## 5. Hyperparameter Decisions

| Parameter | Value | Reasoning |
|-----------|-------|-----------|
| `N_EPOCHS` | 40 | 30 was used per fold in echo_student. Training on all data gives more steps per epoch, so 40 provides a similar total number of gradient updates |
| `LP_EPOCHS` | 50 | Head training on pre-extracted embeddings is very fast; 50 epochs ensures full convergence of the simple linear layer |
| `BATCH_SIZE` | 64 | Matches echo_student for consistency; large enough for stable batch statistics in BatchNorm |
| `LP_BATCH_SIZE` | 256 | Larger batch is fine for head training (no BatchNorm in the head) and speeds up the short training loop |
| `LR` | 1e-3 | Standard Adam/AdamW initial learning rate for audio CNN models |
| `WEIGHT_DECAY` | 1e-4 | Light L2 regularisation; sufficient to prevent weight explosion without restricting capacity |
| `LAMBDA_VAR` | 0.04 | Tuned in echo_student experiments; small enough not to dominate the cosine loss |
| `AUG_PROB` | 0.6 | Each augmentation is applied to 60% of samples — high enough to generate diversity, low enough that the spectrogram retains its semantic content |
| `GAIN_RANGE` | [0.75, 1.35] | ±25–35% amplitude variation covers typical microphone and distance differences without distorting the spectral shape |
| `NOISE_MAX_STD` | 0.05 | 5% of the spectrogram's own standard deviation — perceptible but not dominant |
| `TIME_SHIFT_MAX` | 20 | 20 frames × 512 samples/frame / 22050 Hz ≈ 0.46 seconds; represents realistic onset variation |

---

## 6. Evaluation Notes

The in-sample metrics reported in the notebook (accuracy and F1 on all 8,732 clips) are an **upper bound** on true performance. The model has trained on these exact clips and the confusion matrix reflects this. The honest out-of-sample performance metrics are those reported in `test_echo_full.ipynb`, where each sample is predicted by a model that was trained on the other nine folds and never saw that sample.

The in-sample evaluation is included because:

1. It provides a sanity check — if in-sample accuracy is unexpectedly low it suggests a training failure
2. It shows the confusion structure, indicating which classes remain hard to separate even when the model has seen the data
3. It establishes an upper bound against which out-of-sample performance can be compared to estimate the generalisation gap

---

## 7. Summary of Key Decisions

| Decision | Rationale |
|----------|-----------|
| Train on all 8,732 clips (no held-out fold) | Cross-validation was used in echo_student to measure performance. The deployment model should use all available data |
| Distill from CLAP, not train supervised | CLAP embeddings were shown to have the best acoustic structure (ARI=0.70 vs 0.42 for CNN14). Distillation transfers this without requiring labels |
| Freeze encoder before head training | Preserves the generalisation quality of the distilled representation; prevents specialisation to training data |
| Weighted sampling at both stages | Addresses class imbalance identified in ICP report; prevents the model from ignoring rare classes |
| Single linear head rather than MLP | Tests linear separability of the embeddings; any non-linear classifier could compensate for a poor representation |
| Class-weighted cross-entropy | Explicitly penalises errors on rare classes during head training, complementing the weighted sampler |
| Self-contained `.pt` file with config | Ensures inference is reproducible without reference to any other notebook or file |
| AdamW over Adam | Corrects the weight decay coupling issue in Adam; recommended for models where regularisation matters |
