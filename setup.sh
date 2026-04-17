#!/bin/bash
# ============================================================
# setup.sh — Create the "training" conda environment on TACC Vista
#
# Vista hardware: Grace-Hopper (GH) nodes
#   CPU : 1x NVIDIA Grace (72 ARM Neoverse V2 cores, 116GB LPDDR5X)
#   GPU : 1x H200 (96GB HBM3)
#   Arch: aarch64 (ARM64) — NOT x86_64
#
# Run this ONCE interactively on a login node or gh-dev node:
#   bash setup.sh
#
# NOTE: Install to $WORK (1TB quota), NOT $HOME (23GB quota, fills fast).
# ============================================================

set -e

MINIFORGE_DIR="$WORK/miniforge3"
ENV_NAME="training"

# ── 1. Load Vista modules ─────────────────────────────────────────────────────
module purge
module load gcc        # required by some compiled extensions
module load cuda/12.6  # Vista's CUDA — match PyTorch cu126 wheel below

# ── 2. Install Miniforge3 (aarch64) if conda is not available ─────────────────
# Miniforge3 is the recommended conda for aarch64 — Miniconda's aarch64
# support is limited. Mambaforge was deprecated Jan 2025; use Miniforge3.
if ! command -v conda &>/dev/null; then
    echo "conda not found — installing Miniforge3 to $MINIFORGE_DIR ..."
    INSTALLER="$WORK/Miniforge3-Linux-aarch64.sh"
    curl -fsSL \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh" \
        -o "$INSTALLER"
    bash "$INSTALLER" -b -p "$MINIFORGE_DIR"
    rm "$INSTALLER"
fi

# ── 3. Source conda init ───────────────────────────────────────────────────────
CONDA_BASE="${MINIFORGE_DIR}"
source "$CONDA_BASE/etc/profile.d/conda.sh"

# ── 4. Create environment ─────────────────────────────────────────────────────
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Environment '${ENV_NAME}' already exists — skipping creation."
else
    conda create -y -n "$ENV_NAME" python=3.11
fi
conda activate "$ENV_NAME"

# ── 5. Install PyTorch for Vista (CUDA 12.6, aarch64) ────────────────────────
# cu126 wheel is compatible with Vista's cuda/12.6 module.
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# ── 6. Install training dependencies ─────────────────────────────────────────
pip install \
    h5py \
    wandb \
    tqdm \
    numpy

# ── 7. Verify ─────────────────────────────────────────────────────────────────
echo ""
echo "=== Verification ==="
python - <<'EOF'
import torch
print(f"PyTorch  : {torch.__version__}")
print(f"CUDA OK  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU      : {torch.cuda.get_device_name(0)}")
    print(f"CUDA ver : {torch.version.cuda}")
import h5py, wandb, tqdm
print("h5py / wandb / tqdm : OK")
EOF

echo ""
echo "Setup complete. To activate in future sessions:"
echo "  source $CONDA_BASE/etc/profile.d/conda.sh && conda activate $ENV_NAME"
