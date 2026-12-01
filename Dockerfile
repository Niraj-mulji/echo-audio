# Use official TensorFlow GPU image with CUDA 12.3 and cuDNN pre-installed
FROM tensorflow/tensorflow:2.16.1-gpu

# Set working directory
WORKDIR /workspace

# Install additional dependencies
RUN pip install --no-cache-dir \
    librosa==0.10.1 \
    soundfile \
    scikit-learn \
    matplotlib \
    seaborn \
    tqdm \
    jupyter

# Copy your training script and data
COPY train_urbansound.py /workspace/
COPY UrbanSound8K/ /workspace/UrbanSound8K/

# Create output directories
RUN mkdir -p /workspace/checkpoints /workspace/logs /workspace/models

# Default command (can override)
CMD ["python", "train_urbansound.py"]
