# Running Docker on Remote Linux from Windows

Since your setup is:
- **Windows**: Has the code (echo-audio folder)
- **Linux**: Has the GPU (RTX 4080)
- **Connection**: SSH between them

You need to run Docker on the **Linux machine** (where the GPU is).

## Setup Steps

### 1. Transfer Files to Linux

From Windows PowerShell or Command Prompt:

```powershell
# Navigate to your project
cd "C:\Users\niraj\OneDrive - Curtin\Desktop\echo-audio"

# Transfer files via SCP (replace with your Linux details)
scp -r UrbanSound8K/ Dockerfile docker-compose.yml train_urbansound.py user@linux-host:~/echo-audio/

# Or use VSCode Remote SSH extension to sync files
```

### 2. Install Docker on Linux

**Option A: Run setup script via SSH**
```powershell
# From Windows
scp setup_docker_on_linux.sh user@linux-host:~/
ssh user@linux-host 'bash setup_docker_on_linux.sh'
```

**Option B: Manual installation via SSH**
```bash
# SSH into Linux
ssh user@linux-host

# Install Docker
sudo apt-get update
sudo apt-get install -y docker.io docker-compose
sudo usermod -aG docker $USER

# Install NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Log out and back in
exit
ssh user@linux-host

# Test GPU access
docker run --rm --gpus all nvidia/cuda:12.3.0-base-ubuntu22.04 nvidia-smi
```

### 3. Run Training on Linux

**Option A: Using VSCode Remote SSH (Easiest)**

1. Install "Remote - SSH" extension in VSCode
2. Connect to your Linux machine
3. Open the `echo-audio` folder
4. Open integrated terminal (already on Linux)
5. Run:
   ```bash
   docker-compose up --build
   ```

**Option B: Using SSH from Windows Terminal**

```bash
# SSH into Linux
ssh user@linux-host

# Navigate to project
cd ~/echo-audio

# Run training
docker-compose up --build

# Or run in background
docker-compose up -d

# View logs
docker-compose logs -f

# Detach from logs: Ctrl+C
# Container keeps running in background
```

### 4. Monitor from Windows

While Docker runs on Linux, you can monitor from Windows:

```bash
# Check if running
ssh user@linux-host 'docker ps'

# View logs
ssh user@linux-host 'docker logs -f urbansound-training'

# Check GPU usage
ssh user@linux-host 'nvidia-smi'

# Stop training
ssh user@linux-host 'cd ~/echo-audio && docker-compose down'
```

### 5. Get Results Back to Windows

After training completes:

```powershell
# Download trained models to Windows
scp -r user@linux-host:~/echo-audio/checkpoints ./
scp -r user@linux-host:~/echo-audio/models ./
scp -r user@linux-host:~/echo-audio/deployment_package ./
```

## Alternative: Use tmux on Linux

If you want to run Docker and disconnect from SSH:

```bash
# SSH into Linux
ssh user@linux-host

# Start tmux session
tmux new -s docker-training

# Run Docker
cd ~/echo-audio
docker-compose up --build

# Detach from tmux: Ctrl+B, then D
# You can now close SSH - Docker keeps running!

# Later, reconnect
ssh user@linux-host
tmux attach -s docker-training
```

## Why Not Docker on Windows?

Docker Desktop on Windows can't access:
- ❌ Remote GPUs over SSH
- ❌ Remote CUDA on another machine
- ✅ Only local Windows GPU (if you had one)

The GPU physically lives on the Linux machine, so Docker must run there too.

## Best Workflow

1. **Edit code on Windows** (VSCode with your files)
2. **Sync to Linux** (VSCode Remote SSH auto-syncs)
3. **Run Docker on Linux** (where GPU is)
4. **Monitor from Windows** (SSH commands or VSCode Remote)
5. **Download results to Windows** (SCP or VSCode)

## Recommended Setup

Use **VSCode Remote SSH extension**:

1. Install extension: `Remote - SSH`
2. Connect to Linux: `Ctrl+Shift+P` → "Remote-SSH: Connect to Host"
3. Add your Linux host
4. VSCode opens folder on Linux
5. Use integrated terminal (already SSH'd)
6. Run `docker-compose up --build`

This gives you:
- ✅ Local-like VSCode experience
- ✅ Files auto-sync between Windows and Linux
- ✅ Terminal runs on Linux (Docker works)
- ✅ Can disconnect safely (with tmux/docker -d)

## Quick Reference

| Task | Command (from Windows) |
|------|------------------------|
| Transfer files | `scp -r ./UrbanSound8K/ user@linux:~/echo-audio/` |
| Start training | `ssh user@linux 'cd ~/echo-audio && docker-compose up -d'` |
| Check status | `ssh user@linux 'docker ps'` |
| View logs | `ssh user@linux 'docker logs -f urbansound-training'` |
| Check GPU | `ssh user@linux 'nvidia-smi'` |
| Stop training | `ssh user@linux 'cd ~/echo-audio && docker-compose down'` |
| Get results | `scp -r user@linux:~/echo-audio/models ./` |

Replace `user@linux` with your actual SSH credentials.
