#!/bin/bash
# ============================================================
# setup_stampede3.sh — Create the "training" conda environment
# on TACC Stampede3 (H100 GPU nodes)
#
# Hardware:
#   GPU : 4x H100 SXM5 (96GB HBM3 each) per node
#   CPU : 96-core Intel Xeon Platinum 8468 (Sapphire Rapids)
#   RAM : 1TB DDR5
#   Arch: x86_64
#
# Run ONCE interactively on a login node:
#   bash setup_stampede3.sh
# ============================================================

set -e

MINIFORGE_DIR="$SCRATCH/miniforge3"
ENV_NAME="training"

# ── 1. Check available CUDA modules ───────────────────────────────────────────
echo "Available CUDA modules:"
module spider cuda 2>&1 | grep -i "cuda/" || true

# ── 2. Load modules ───────────────────────────────────────────────────────────
module purge
module load gcc
# Load the newest CUDA available — check `module spider cuda` output above.
# Common versions on Stampede3: cuda/12.0, cuda/12.1, cuda/12.2
# Update this line to match what's on your system:
module load cuda

echo "CUDA: $(nvcc --version 2>/dev/null | grep release || echo 'nvcc not in PATH — OK, PyTorch bundles its own')"

# ── 3. Install Miniforge3 (x86_64) if needed ──────────────────────────────────
if ! command -v conda &>/dev/null; then
    echo "Installing Miniforge3 to $MINIFORGE_DIR ..."
    INSTALLER="$SCRATCH/Miniforge3-Linux-x86_64.sh"
    curl -fsSL \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" \
        -o "$INSTALLER"
    bash "$INSTALLER" -b -p "$MINIFORGE_DIR"
    rm "$INSTALLER"
    source "$MINIFORGE_DIR/etc/profile.d/conda.sh"
fi

CONDA_BASE=$(conda info --base 2>/dev/null || echo "$MINIFORGE_DIR")
source "$CONDA_BASE/etc/profile.d/conda.sh"

# ── 4. Create environment ─────────────────────────────────────────────────────
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Environment '${ENV_NAME}' already exists — skipping."
else
    conda create -y -n "$ENV_NAME" python=3.11
fi
conda activate "$ENV_NAME"

# ── 5. Install PyTorch ────────────────────────────────────────────────────────
# cu121 wheel works with CUDA 12.x. If Stampede3 has cu124, swap the URL.
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# ── 6. Install dependencies ───────────────────────────────────────────────────
pip install h5py wandb tqdm numpy

# ── 7. Verify ─────────────────────────────────────────────────────────────────
python - <<'EOF'
import torch
print(f"PyTorch  : {torch.__version__}")
print(f"CUDA OK  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU      : {torch.cuda.get_device_name(0)}")
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"CUDA ver : {torch.version.cuda}")
import h5py, wandb, tqdm
print("h5py / wandb / tqdm : OK")
EOF

echo ""
echo "Setup complete."
echo "To activate: source $CONDA_BASE/etc/profile.d/conda.sh && conda activate $ENV_NAME"
