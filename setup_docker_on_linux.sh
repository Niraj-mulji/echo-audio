#!/bin/bash
# Setup Docker on Linux machine via SSH
# Run this script from Windows: ssh user@linux-host 'bash -s' < setup_docker_on_linux.sh

echo "======================================"
echo "Docker + NVIDIA Container Toolkit Setup"
echo "======================================"

# Check if Docker is already installed
if command -v docker &> /dev/null; then
    echo "✓ Docker is already installed: $(docker --version)"
else
    echo "Installing Docker..."
    sudo apt-get update
    sudo apt-get install -y docker.io docker-compose
    sudo systemctl start docker
    sudo systemctl enable docker
    echo "✓ Docker installed"
fi

# Add user to docker group
echo "Adding $USER to docker group..."
sudo usermod -aG docker $USER
echo "⚠ You'll need to log out and back in for group changes to take effect"

# Check if NVIDIA Container Toolkit is installed
if command -v nvidia-ctk &> /dev/null; then
    echo "✓ NVIDIA Container Toolkit is already installed"
else
    echo "Installing NVIDIA Container Toolkit..."

    distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

    curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

    sudo apt-get update
    sudo apt-get install -y nvidia-container-toolkit

    # Configure Docker to use NVIDIA runtime
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker

    echo "✓ NVIDIA Container Toolkit installed"
fi

# Test GPU access
echo ""
echo "Testing GPU access in Docker..."
if sudo docker run --rm --gpus all nvidia/cuda:12.3.0-base-ubuntu22.04 nvidia-smi 2>/dev/null; then
    echo ""
    echo "======================================"
    echo "✓ SUCCESS! GPU is accessible in Docker"
    echo "======================================"
else
    echo ""
    echo "======================================"
    echo "✗ FAILED: GPU not accessible in Docker"
    echo "======================================"
    echo "You may need to:"
    echo "1. Log out and back in (for docker group)"
    echo "2. Check NVIDIA drivers are installed: nvidia-smi"
fi

echo ""
echo "Next steps:"
echo "1. Log out and back in (if first time setup)"
echo "2. Transfer Dockerfile and docker-compose.yml to Linux"
echo "3. Run: docker-compose up --build"
