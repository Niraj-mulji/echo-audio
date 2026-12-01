# Running Training with Docker GPU Support

This approach uses Docker with NVIDIA runtime to provide the exact CUDA/cuDNN versions TensorFlow needs, bypassing your system's CUDA 12.4.

## Benefits:
- ✅ Works with your CUDA 12.4 system
- ✅ No need to downgrade system CUDA
- ✅ Provides CUDA 12.3 + cuDNN 8.9 (what TensorFlow 2.16 needs)
- ✅ Isolated environment
- ✅ GPU acceleration (~30-60 min training)

## Setup (One-time)

### 1. Install Docker
```bash
sudo apt-get update
sudo apt-get install -y docker.io docker-compose
sudo usermod -aG docker $USER
# Log out and back in for group changes
```

### 2. Install NVIDIA Container Toolkit
```bash
# Add NVIDIA package repository
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Install toolkit
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Configure Docker
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 3. Verify GPU Access
```bash
# Test if Docker can see your GPU
docker run --rm --gpus all nvidia/cuda:12.3.0-base-ubuntu22.04 nvidia-smi

# You should see your RTX 4080 listed
```

## Running Training

### Option 1: Using docker-compose (Easiest)

```bash
# Navigate to project directory
cd ~/echo-audio

# Build and run
docker-compose up --build

# Run in background (detached)
docker-compose up -d

# View logs
docker-compose logs -f

# Stop training
docker-compose down
```

### Option 2: Using Docker directly

```bash
# Build the image
docker build -t urbansound-trainer .

# Run training with GPU
docker run --gpus all \
  -v $(pwd)/UrbanSound8K:/workspace/UrbanSound8K:ro \
  -v $(pwd)/checkpoints:/workspace/checkpoints \
  -v $(pwd)/logs:/workspace/logs \
  -v $(pwd)/models:/workspace/models \
  -v $(pwd)/deployment_package:/workspace/deployment_package \
  --shm-size 8g \
  urbansound-trainer

# Run in background
docker run -d --gpus all \
  -v $(pwd)/UrbanSound8K:/workspace/UrbanSound8K:ro \
  -v $(pwd)/checkpoints:/workspace/checkpoints \
  -v $(pwd)/logs:/workspace/logs \
  -v $(pwd)/models:/workspace/models \
  -v $(pwd)/deployment_package:/workspace/deployment_package \
  --shm-size 8g \
  --name urbansound-training \
  urbansound-trainer

# View logs
docker logs -f urbansound-training
```

### Option 3: Interactive Jupyter Notebook in Docker

```bash
# Run Jupyter in Docker with GPU
docker run --gpus all -it --rm \
  -p 8888:8888 \
  -v $(pwd):/workspace \
  --shm-size 8g \
  tensorflow/tensorflow:2.16.1-gpu-jupyter

# Access Jupyter at: http://localhost:8888
# Token will be printed in terminal
```

## Monitoring

### Check if GPU is being used:
```bash
# In another terminal
watch -n 1 nvidia-smi

# Or inside container
docker exec -it urbansound-training nvidia-smi
```

### Monitor training progress:
```bash
# View logs in real-time
docker logs -f urbansound-training

# Or check log file
tail -f logs/training_log.csv
```

### Check running containers:
```bash
docker ps
```

## Troubleshooting

### GPU not detected in container:
```bash
# Verify NVIDIA runtime is configured
docker info | grep -i nvidia

# Should show: Runtimes: nvidia runc

# Test GPU access
docker run --rm --gpus all nvidia/cuda:12.3.0-base-ubuntu22.04 nvidia-smi
```

### Out of memory errors:
```bash
# Reduce batch size in CONFIG or add more shared memory
docker run --shm-size 16g ...  # Increase from 8g
```

### Permission errors with volumes:
```bash
# Fix permissions
sudo chown -R $USER:$USER checkpoints/ logs/ models/ deployment_package/
```

## After Training

The trained models and outputs will be in your local directories:
- `checkpoints/best_model.h5`
- `models/urbansound_classifier.keras`
- `logs/training_log.csv`
- `deployment_package/`

You can use these directly on your host system!

## Cleanup

```bash
# Stop and remove containers
docker-compose down

# Remove image (if needed)
docker rmi urbansound-trainer

# Remove all unused Docker resources
docker system prune -a
```

## Why This Works

Your system has:
- CUDA 12.4 (too new for TensorFlow)
- NVIDIA drivers (compatible with CUDA 12.x)

Docker container provides:
- CUDA 12.3 (what TensorFlow 2.16 needs)
- cuDNN 8.9 (compatible version)
- All libraries pre-configured

The NVIDIA driver on your host (CUDA 12.4) is **backward compatible** with the container's CUDA 12.3, so everything works!

## Comparison

| Method | Setup Time | Training Time | Pros | Cons |
|--------|------------|---------------|------|------|
| CPU (current) | 0 min | ~2 hours | Simple, stable | Slow |
| Docker GPU | ~10 min | ~30-60 min | Fast, isolated, no system changes | Initial setup |
| Downgrade CUDA | ~30 min | ~30-60 min | Native GPU | Changes system CUDA |

**Recommended: Use Docker!** It's the cleanest solution.
