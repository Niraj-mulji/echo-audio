# Setup Guide for Ronin AWS Instance

## Quick Start

### Option 1: Automated Setup (Recommended)

```bash
# Upload setup_environment.sh to your instance, then:
chmod +x setup_environment.sh
./setup_environment.sh
```

This script will:
- ✅ Detect Python and pip
- ✅ Install pip if missing
- ✅ Install system dependencies
- ✅ Install all Python packages
- ✅ Verify installations

---

## Option 2: Manual Installation

### Step 1: Check Python

```bash
# Check if Python is installed
python3 --version
# or
python --version
```

If not installed:
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install python3 python3-dev

# Amazon Linux/CentOS/RHEL
sudo yum install python3 python3-devel
```

### Step 2: Install pip

```bash
# Method A: Using package manager (Ubuntu/Debian)
sudo apt-get install python3-pip

# Method B: Using package manager (Amazon Linux/CentOS)
sudo yum install python3-pip

# Method C: Using get-pip.py (if above fails)
curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py
python3 get-pip.py --user
rm get-pip.py

# Add pip to PATH (if using --user)
export PATH="$HOME/.local/bin:$PATH"
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
```

### Step 3: Verify pip

```bash
pip3 --version
# or
python3 -m pip --version
```

### Step 4: Install System Dependencies

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y libsndfile1 ffmpeg build-essential

# Amazon Linux/CentOS
sudo yum install -y libsndfile ffmpeg gcc gcc-c++
```

### Step 5: Install Python Packages

```bash
# Use pip3 directly
pip3 install numpy pandas matplotlib seaborn librosa soundfile \
    scipy scikit-learn tensorflow onnx tf2onnx onnxruntime \
    jupyterlab ipywidgets tqdm

# OR if pip3 doesn't work, use python module
python3 -m pip install numpy pandas matplotlib seaborn librosa soundfile \
    scipy scikit-learn tensorflow onnx tf2onnx onnxruntime \
    jupyterlab ipywidgets tqdm
```

---

## Option 3: Using Conda (If Available)

```bash
# Create conda environment
conda create -n urbansound python=3.10 -y
conda activate urbansound

# Install packages
conda install -c conda-forge numpy pandas matplotlib seaborn \
    librosa scikit-learn jupyterlab ipywidgets tqdm -y

pip install tensorflow onnx tf2onnx onnxruntime
```

---

## Troubleshooting

### Problem 1: "pip: command not found"

**Solution A:** Install pip using your package manager
```bash
sudo apt-get install python3-pip  # Ubuntu/Debian
sudo yum install python3-pip      # Amazon Linux/CentOS
```

**Solution B:** Use python module directly
```bash
python3 -m pip install <package>
```

**Solution C:** Install pip manually
```bash
curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py
python3 get-pip.py --user
export PATH="$HOME/.local/bin:$PATH"
```

### Problem 2: "Permission denied" errors

**Solution:** Use `--user` flag to install in user directory
```bash
pip3 install --user <package>
```

### Problem 3: librosa installation fails

**Solution:** Install system audio libraries first
```bash
# Ubuntu/Debian
sudo apt-get install libsndfile1 libsndfile1-dev ffmpeg

# Amazon Linux/CentOS
sudo yum install libsndfile libsndfile-devel ffmpeg
```

### Problem 4: TensorFlow installation issues

**Solution A:** Try specific version
```bash
pip3 install tensorflow==2.13.0
```

**Solution B:** Use CPU-only version if no GPU
```bash
pip3 install tensorflow-cpu==2.13.0
```

### Problem 5: Memory errors during installation

**Solution:** Install packages one at a time
```bash
pip3 install numpy
pip3 install pandas
pip3 install matplotlib
# ... etc
```

---

## Verify Installation

Create a test script to verify everything works:

```bash
cat > test_installation.py << 'EOF'
import sys
print(f"Python: {sys.version}")

packages = {
    'numpy': 'NumPy',
    'pandas': 'Pandas',
    'matplotlib': 'Matplotlib',
    'librosa': 'Librosa',
    'tensorflow': 'TensorFlow',
    'sklearn': 'Scikit-learn',
    'onnx': 'ONNX'
}

print("\nInstalled packages:")
for module, name in packages.items():
    try:
        mod = __import__(module)
        version = getattr(mod, '__version__', 'unknown')
        print(f"  ✓ {name}: {version}")
    except ImportError as e:
        print(f"  ✗ {name}: NOT INSTALLED")

print("\nSetup successful!" if all([True for m in packages.keys()]) else "\nSome packages missing!")
EOF

python3 test_installation.py
```

---

## Starting Jupyter Lab

### Local Access (on the instance)
```bash
jupyter lab
```

### Remote Access (from your computer)

**Method A: Port Forwarding (SSH Tunnel)**
```bash
# On your local machine
ssh -L 8888:localhost:8888 user@your-instance-ip

# Then on the instance
jupyter lab --no-browser --port=8888
```

**Method B: Direct Access (configure security group)**
```bash
# On the instance
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser

# Make sure AWS Security Group allows port 8888
# Then access: http://your-instance-ip:8888
```

---

## AWS Ronin Specific Notes

1. **Instance Type:** Recommend at least `t3.xlarge` (4 vCPU, 16 GB RAM)
2. **Storage:** Ensure at least 20 GB for dataset + models
3. **GPU:** Optional but recommended - `g4dn.xlarge` or similar
4. **Security Group:** Open port 8888 for Jupyter Lab (or use SSH tunnel)

---

## Next Steps After Setup

1. Download UrbanSound8K dataset:
```bash
wget https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz
tar -xzf UrbanSound8K.tar.gz
```

2. Start Jupyter Lab:
```bash
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
```

3. Open `UrbanSound_LightweightCNN.ipynb`

4. Run the notebook cells sequentially

---

## Quick Reference

| Command | Purpose |
|---------|---------|
| `python3 --version` | Check Python version |
| `pip3 --version` | Check pip version |
| `pip3 list` | List installed packages |
| `jupyter lab --version` | Check Jupyter version |
| `nvidia-smi` | Check GPU (if available) |
| `df -h` | Check disk space |
| `free -h` | Check memory |

---

## Support

If you encounter issues not covered here:
1. Check Python version is 3.8+: `python3 --version`
2. Check pip is installed: `pip3 --version`
3. Try using `python3 -m pip` instead of `pip3`
4. Ensure you have sudo access for system packages
5. Check AWS security groups for network access
