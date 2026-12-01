#!/usr/bin/env python3
"""
UrbanSound8K Classification Training Script
Optimized for CPU training on Linux machines
Can run in background with tmux/screen without disconnecting

Usage:
    python train_urbansound.py

Output:
    - Trained model saved to checkpoints/best_model.h5
    - Training logs saved to logs/training_log.csv
    - Deployment package created in deployment_package/
"""

import os
import numpy as np
import pandas as pd
import librosa
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for running in background
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import time
from tqdm import tqdm
import shutil

# Force CPU mode
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# TensorFlow
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger

# Scikit-learn
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

print("="*70)
print("URBANSOUND8K CNN TRAINING SCRIPT")
print("="*70)
print(f"\nTensorFlow version: {tf.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"Librosa version: {librosa.__version__}")
print(f"\nCPU-only mode enabled for stable training")

# Optimize TensorFlow for CPU
tf.config.threading.set_intra_op_parallelism_threads(0)
tf.config.threading.set_inter_op_parallelism_threads(0)
print("Multi-threading enabled for optimal CPU performance\n")

# Configuration
CONFIG = {
    # Paths
    'data_path': 'UrbanSound8K',
    'audio_path': 'UrbanSound8K',
    'metadata_path': 'UrbanSound8K/UrbanSound8K.csv',

    # Audio processing
    'sample_rate': 22050,
    'duration': 4.0,
    'n_mels': 128,
    'n_fft': 2048,
    'hop_length': 512,

    # Training
    'batch_size': 32,
    'epochs': 30,
    'learning_rate': 0.001,

    # Data split
    'train_folds': [1, 2, 3, 4, 5, 6, 7],
    'valid_folds': [8, 9],
    'test_folds': [10],

    # Output
    'checkpoint_dir': 'checkpoints',
    'logs_dir': 'logs',
    'models_dir': 'models'
}

# Create directories
for dir_name in ['checkpoint_dir', 'logs_dir', 'models_dir']:
    os.makedirs(CONFIG[dir_name], exist_ok=True)

print("Configuration loaded:")
for key, value in CONFIG.items():
    print(f"  {key}: {value}")

# Verify dataset
print("\nVerifying dataset...")
if not os.path.exists(CONFIG['metadata_path']):
    raise FileNotFoundError(f"Metadata not found at: {CONFIG['metadata_path']}")
if not os.path.exists(os.path.join(CONFIG['audio_path'], 'fold1')):
    raise FileNotFoundError(f"Audio files not found at: {CONFIG['audio_path']}/fold1/")
print("✓ Dataset verified\n")


# Feature Extractor Class
class UrbanSoundFeatureExtractor:
    """Extract mel-spectrogram features from audio files"""

    def __init__(self, sample_rate=22050, duration=4.0, n_mels=128, n_fft=2048, hop_length=512):
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.target_length = int(sample_rate * duration)

    def load_audio(self, file_path):
        """Load audio file and normalize length"""
        audio, _ = librosa.load(file_path, sr=self.sample_rate, duration=self.duration)
        if len(audio) < self.target_length:
            audio = np.pad(audio, (0, self.target_length - len(audio)))
        else:
            audio = audio[:self.target_length]
        return audio

    def extract_melspectrogram(self, audio):
        """Extract mel-spectrogram from audio"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=self.sample_rate, n_mels=self.n_mels,
            n_fft=self.n_fft, hop_length=self.hop_length
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db

    def normalize_features(self, mel_spec):
        """Normalize features to 0-1 range"""
        mel_min = mel_spec.min()
        mel_max = mel_spec.max()
        if mel_max - mel_min > 0:
            mel_spec = (mel_spec - mel_min) / (mel_max - mel_min)
        return mel_spec

    def extract_features(self, file_path):
        """Complete pipeline: load → extract → normalize"""
        audio = self.load_audio(file_path)
        mel_spec = self.extract_melspectrogram(audio)
        mel_spec = self.normalize_features(mel_spec)
        return mel_spec


# Data Generator Class
class UrbanSoundDataGenerator(tf.keras.utils.Sequence):
    """Custom data generator for efficient batch loading"""

    def __init__(self, metadata_df, audio_path, class_to_idx, extractor, batch_size=32, shuffle=True):
        self.metadata = metadata_df.reset_index(drop=True)
        self.audio_path = audio_path
        self.class_to_idx = class_to_idx
        self.extractor = extractor
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.metadata))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __len__(self):
        return int(np.ceil(len(self.metadata) / self.batch_size))

    def __getitem__(self, index):
        start_idx = index * self.batch_size
        end_idx = min((index + 1) * self.batch_size, len(self.metadata))
        batch_indexes = self.indexes[start_idx:end_idx]
        X, y = self._generate_batch(batch_indexes)
        return X, y

    def _generate_batch(self, batch_indexes):
        batch_size_actual = len(batch_indexes)
        X = np.empty((batch_size_actual, 128, 173, 1))
        y = np.empty((batch_size_actual,), dtype=int)

        for i, idx in enumerate(batch_indexes):
            row = self.metadata.iloc[idx]
            file_path = os.path.join(self.audio_path, f"fold{row['fold']}", row['slice_file_name'])
            try:
                mel_spec = self.extractor.extract_features(file_path)
                X[i] = mel_spec[..., np.newaxis]
                y[i] = self.class_to_idx[row['class']]
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                X[i] = np.zeros((128, 173, 1))
                y[i] = 0

        y = tf.keras.utils.to_categorical(y, num_classes=len(self.class_to_idx))
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)


# Model Creation Function
def create_cnn_model(input_shape=(128, 173, 1), num_classes=10):
    """CNN model optimized for accuracy on Linux machines"""

    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # Block 1
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 4
        layers.Conv2D(512, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(512, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Global pooling
        layers.GlobalAveragePooling2D(),

        # Dense layers
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu', name='embeddings'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),

        # Output
        layers.Dense(num_classes, activation='softmax')
    ], name='UrbanSound_CNN')

    return model


def main():
    """Main training function"""

    # Load metadata
    print("Loading metadata...")
    metadata = pd.read_csv(CONFIG['metadata_path'])
    print(f"Total samples: {len(metadata)}")

    # Create class mappings
    class_names = sorted(metadata['class'].unique())
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    num_classes = len(class_names)
    print(f"Number of classes: {num_classes}\n")

    # Split data
    train_data = metadata[metadata['fold'].isin(CONFIG['train_folds'])].reset_index(drop=True)
    valid_data = metadata[metadata['fold'].isin(CONFIG['valid_folds'])].reset_index(drop=True)
    test_data = metadata[metadata['fold'].isin(CONFIG['test_folds'])].reset_index(drop=True)

    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(valid_data)}")
    print(f"Test samples: {len(test_data)}\n")

    # Initialize feature extractor
    extractor = UrbanSoundFeatureExtractor(
        sample_rate=CONFIG['sample_rate'],
        duration=CONFIG['duration'],
        n_mels=CONFIG['n_mels'],
        n_fft=CONFIG['n_fft'],
        hop_length=CONFIG['hop_length']
    )

    # Create data generators
    print("Creating data generators...")
    train_generator = UrbanSoundDataGenerator(
        train_data, CONFIG['audio_path'], class_to_idx, extractor,
        CONFIG['batch_size'], shuffle=True
    )
    valid_generator = UrbanSoundDataGenerator(
        valid_data, CONFIG['audio_path'], class_to_idx, extractor,
        CONFIG['batch_size'], shuffle=False
    )
    test_generator = UrbanSoundDataGenerator(
        test_data, CONFIG['audio_path'], class_to_idx, extractor,
        CONFIG['batch_size'], shuffle=False
    )
    print(f"Train batches: {len(train_generator)}")
    print(f"Valid batches: {len(valid_generator)}")
    print(f"Test batches: {len(test_generator)}\n")

    # Create model
    print("Creating model...")
    model = create_cnn_model(num_classes=num_classes)
    model.summary()

    # Compile model
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=CONFIG['learning_rate'],
        decay_steps=1000, decay_rate=0.9, staircase=True
    )
    optimizer = keras.optimizers.Adam(learning_rate=lr_schedule)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy',
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall')]
    )
    print("Model compiled\n")

    # Setup callbacks
    callbacks = [
        ModelCheckpoint(
            os.path.join(CONFIG['checkpoint_dir'], 'best_model.h5'),
            monitor='val_accuracy', save_best_only=True, mode='max', verbose=1
        ),
        EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1
        ),
        CSVLogger(os.path.join(CONFIG['logs_dir'], 'training_log.csv'))
    ]

    # Train
    print("="*70)
    print("STARTING TRAINING")
    print("="*70)
    print(f"Epochs: {CONFIG['epochs']}")
    print(f"Estimated time: ~1.5-2 hours\n")

    history = model.fit(
        train_generator,
        validation_data=valid_generator,
        epochs=CONFIG['epochs'],
        callbacks=callbacks,
        verbose=1
    )

    print("\n" + "="*70)
    print("TRAINING COMPLETED")
    print("="*70)
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}\n")

    # Evaluate
    print("Evaluating on test set...")
    best_model = keras.models.load_model(os.path.join(CONFIG['checkpoint_dir'], 'best_model.h5'))
    test_results = best_model.evaluate(test_generator, verbose=1)

    print("\n" + "="*50)
    print("TEST SET RESULTS")
    print("="*50)
    print(f"Test Loss: {test_results[0]:.4f}")
    print(f"Test Accuracy: {test_results[1]:.4f}")
    print(f"Test Precision: {test_results[2]:.4f}")
    print(f"Test Recall: {test_results[3]:.4f}\n")

    # Save deployment package
    print("Creating deployment package...")
    deployment_dir = 'deployment_package'
    os.makedirs(deployment_dir, exist_ok=True)

    # Save Keras model
    keras_model_path = os.path.join(CONFIG['models_dir'], 'urbansound_classifier.keras')
    best_model.save(keras_model_path)
    shutil.copy(keras_model_path, os.path.join(deployment_dir, 'model.keras'))

    # Save configurations
    with open(os.path.join(deployment_dir, 'class_mapping.json'), 'w') as f:
        json.dump({'idx_to_class': idx_to_class, 'class_to_idx': class_to_idx}, f, indent=2)

    with open(os.path.join(deployment_dir, 'extractor_config.json'), 'w') as f:
        json.dump({
            'sample_rate': CONFIG['sample_rate'],
            'duration': CONFIG['duration'],
            'n_mels': CONFIG['n_mels'],
            'n_fft': CONFIG['n_fft'],
            'hop_length': CONFIG['hop_length']
        }, f, indent=2)

    print(f"✓ Deployment package created in: {deployment_dir}/")
    print(f"✓ Model saved: {keras_model_path}")
    print(f"✓ Training log: logs/training_log.csv")

    print("\n" + "="*70)
    print("ALL DONE!")
    print("="*70)


if __name__ == '__main__':
    main()
