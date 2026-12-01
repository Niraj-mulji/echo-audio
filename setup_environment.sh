#!/bin/bash
# Setup script for UrbanSound8K training on Ronin AWS Instance
# This script will detect and install required packages

echo "=========================================="
echo "UrbanSound8K Environment Setup"
echo "=========================================="
echo ""

# Check Python installation
echo "[1/6] Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_CMD=python3
    echo "✓ Python3 found: $(python3 --version)"
elif command -v python &> /dev/null; then
    PYTHON_CMD=python
    echo "✓ Python found: $(python --version)"
else
    echo "✗ Python not found! Please install Python 3.8+"
    exit 1
fi

# Check pip installation
echo ""
echo "[2/6] Checking pip installation..."
if command -v pip3 &> /dev/null; then
    PIP_CMD=pip3
    echo "✓ pip3 found: $(pip3 --version)"
elif command -v pip &> /dev/null; then
    PIP_CMD=pip
    echo "✓ pip found: $(pip --version)"
else
    echo "✗ pip not found. Attempting to install..."

    # Try to install pip
    if command -v apt-get &> /dev/null; then
        echo "  Using apt-get to install pip..."
        sudo apt-get update
        sudo apt-get install -y python3-pip
        PIP_CMD=pip3
    elif command -v yum &> /dev/null; then
        echo "  Using yum to install pip..."
        sudo yum install -y python3-pip
        PIP_CMD=pip3
    else
        echo "  Installing pip using get-pip.py..."
        curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py
        $PYTHON_CMD get-pip.py --user
        rm get-pip.py
        PIP_CMD="$PYTHON_CMD -m pip"
    fi
fi

# Verify pip works
if ! $PIP_CMD --version &> /dev/null; then
    echo "✗ pip installation failed. Try manually:"
    echo "  curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py"
    echo "  $PYTHON_CMD get-pip.py --user"
    exit 1
fi

echo "✓ pip is ready: $($PIP_CMD --version)"

# Install system dependencies for audio processing
echo ""
echo "[3/6] Installing system dependencies..."
if command -v apt-get &> /dev/null; then
    echo "  Using apt-get..."
    sudo apt-get update
    sudo apt-get install -y \
        libsndfile1 \
        ffmpeg \
        libavcodec-extra \
        build-essential
elif command -v yum &> /dev/null; then
    echo "  Using yum..."
    sudo yum install -y \
        libsndfile \
        ffmpeg \
        gcc \
        gcc-c++
fi

# Upgrade pip
echo ""
echo "[4/6] Upgrading pip..."
$PIP_CMD install --upgrade pip

# Install Python packages
echo ""
echo "[5/6] Installing Python packages..."
echo "  This may take several minutes..."

$PIP_CMD install \
    numpy==1.24.3 \
    pandas==2.0.3 \
    matplotlib==3.7.2 \
    seaborn==0.12.2 \
    librosa==0.10.1 \
    soundfile==0.12.1 \
    scipy==1.11.2 \
    scikit-learn==1.3.0 \
    tensorflow==2.13.0 \
    onnx==1.14.1 \
    tf2onnx==1.15.1 \
    onnxruntime==1.15.1 \
    jupyterlab==4.0.5 \
    ipywidgets==8.1.0 \
    tqdm==4.66.1

# Verify installations
echo ""
echo "[6/6] Verifying installations..."
$PYTHON_CMD << EOF
import sys
print(f"Python version: {sys.version}")

packages = {
    'numpy': 'numpy',
    'pandas': 'pandas',
    'matplotlib': 'matplotlib',
    'seaborn': 'seaborn',
    'librosa': 'librosa',
    'soundfile': 'soundfile',
    'tensorflow': 'tensorflow',
    'sklearn': 'scikit-learn',
    'onnx': 'onnx',
    'onnxruntime': 'onnxruntime'
}

print("\nPackage versions:")
for module, package in packages.items():
    try:
        mod = __import__(module)
        version = getattr(mod, '__version__', 'unknown')
        print(f"  ✓ {package}: {version}")
    except ImportError:
        print(f"  ✗ {package}: NOT INSTALLED")
        sys.exit(1)

print("\nAll packages installed successfully!")
EOF

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Setup Complete!"
    echo "=========================================="
    echo ""
    echo "Next steps:"
    echo "  1. Start Jupyter Lab:"
    echo "     jupyter lab --ip=0.0.0.0 --port=8888 --no-browser"
    echo ""
    echo "  2. Or run Python directly:"
    echo "     $PYTHON_CMD your_script.py"
    echo ""
    echo "  3. Open the notebook:"
    echo "     UrbanSound_LightweightCNN.ipynb"
    echo ""
else
    echo ""
    echo "✗ Setup encountered errors. Please check the output above."
    exit 1
fi
