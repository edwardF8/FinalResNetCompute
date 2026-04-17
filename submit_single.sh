#!/bin/bash
#
# Single training run on TACC Vista — 1 node, 1 GPU, no sweep, no array.
# Uses fixed values from sweep_config_cnn.json (first/only value per param).
#
#SBATCH --job-name=resnet50_single
#SBATCH --output=logs/single_%j.out
#SBATCH --error=logs/single_%j.err
#SBATCH --partition=gh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --time=48:00:00
#SBATCH -A CDA24014

# ── Setup ─────────────────────────────────────────────────────────────────────
mkdir -p logs

CONDA_BASE="$WORK/miniforge3"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate training
module load gcc cuda/12.6

echo "========================================"
echo "Job ID : $SLURM_JOB_ID"
echo "Node   : $SLURMD_NODENAME"
echo "Mode   : single run (no sweep, no DDP)"
echo "========================================"

# ── Launch ────────────────────────────────────────────────────────────────────
# SWEEP=false → train.sh skips sweep creation and passes --no-sweep to torchrun
# DISTRIBUTED=false → single GPU, no torchrun DDP
export SWEEP=false
export DISTRIBUTED=false

bash train.sh
