#!/bin/bash

# OpenFold3 Setup Checker
# Verifies that the environment is properly configured

echo "========================================="
echo "OpenFold3 Setup Checker"
echo "========================================="
echo ""

# Check if conda is available
echo "[1/6] Checking conda installation..."
if command -v conda &> /dev/null; then
    echo "  ✓ conda is installed"
    conda --version
else
    echo "  ✗ conda is not installed"
    echo "  Please install Miniconda or Anaconda"
    exit 1
fi

echo ""

# Check if openfold3 environment exists
echo "[2/6] Checking openfold3 conda environment..."
if conda env list | grep -q "openfold3"; then
    echo "  ✓ openfold3 environment exists"
else
    echo "  ✗ openfold3 environment not found"
    echo "  Please install with: pip install openfold3"
    exit 1
fi

echo ""

# Try to activate environment and check for run_openfold
echo "[3/6] Checking run_openfold command..."
eval "$(conda shell.bash hook)"
conda activate openfold3 2>/dev/null

if command -v run_openfold &> /dev/null; then
    echo "  ✓ run_openfold command is available"
    run_openfold --help > /dev/null 2>&1 && echo "  ✓ run_openfold is working"
else
    echo "  ✗ run_openfold command not found"
    echo "  Please install with: pip install openfold3"
    exit 1
fi

echo ""

# Check for kalign2
echo "[4/6] Checking kalign2..."
if command -v kalign &> /dev/null; then
    echo "  ✓ kalign is installed"
else
    echo "  ! kalign not found (optional but recommended)"
    echo "  Install with: mamba install kalign2 -c bioconda"
fi

echo ""

# Check for model parameters
echo "[5/6] Checking OpenFold3 parameters..."
OPENFOLD_CACHE="${OPENFOLD_CACHE:-$HOME/.openfold3}"
if [ -d "$OPENFOLD_CACHE" ] && [ "$(ls -A $OPENFOLD_CACHE 2>/dev/null)" ]; then
    echo "  ✓ OpenFold cache directory exists: $OPENFOLD_CACHE"
    echo "  Cache contents:"
    ls -lh "$OPENFOLD_CACHE" | tail -n +2 | awk '{print "    - " $9 " (" $5 ")"}'
else
    echo "  ! Model parameters not found"
    echo "  Cache directory: $OPENFOLD_CACHE"
    echo "  Run 'setup_openfold' to download parameters"
fi

echo ""

# Check GPU availability
echo "[6/6] Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    echo "  ✓ NVIDIA drivers are installed"
    GPU_COUNT=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
    if [ $GPU_COUNT -gt 0 ]; then
        echo "  ✓ Found $GPU_COUNT GPU(s):"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | while IFS=',' read name memory; do
            echo "    - $name ($memory)"
        done
    else
        echo "  ! No GPUs detected"
    fi
else
    echo "  ! nvidia-smi not found"
    echo "  GPU is highly recommended for OpenFold3"
fi

echo ""
echo "========================================="

# Check Python packages
echo "Checking Python packages..."
python -c "import torch; print(f'  ✓ PyTorch {torch.__version__}')" 2>/dev/null || echo "  ✗ PyTorch not found"
python -c "import openfold3; print(f'  ✓ OpenFold3 installed')" 2>/dev/null || echo "  ✗ OpenFold3 not found"

echo ""
echo "========================================="
echo "Summary"
echo "========================================="

# Final assessment
READY=true

if ! command -v run_openfold &> /dev/null; then
    READY=false
fi

if [ ! -d "$OPENFOLD_CACHE" ] || [ ! "$(ls -A $OPENFOLD_CACHE 2>/dev/null)" ]; then
    echo "⚠ Setup incomplete:"
    echo "  Run: setup_openfold"
    READY=false
fi

if [ "$READY" = true ]; then
    echo "✓ Your system is ready to run OpenFold3!"
    echo ""
    echo "Try these commands:"
    echo "  ./run_quick_example.sh       - Fastest test"
    echo "  ./run_sample_prediction.sh   - Custom PDB output"
    echo "  ./run_advanced_example.sh    - Advanced features"
    echo ""
    echo "Documentation: ./SAMPLE_RUNS.md"
else
    echo "✗ Setup incomplete. Please address the issues above."
fi

echo "========================================="
