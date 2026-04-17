#!/bin/bash
#
# SLURM sweep job for TACC Stampede3 (H100 nodes)
#
# H100 node specs:
#   GPU : 4x H100 SXM5 (96GB each) — all 4 auto-assigned per node
#   CPU : 96-core Intel Xeon Platinum 8468
#   RAM : 1TB DDR5
#
# Each array task = 1 node = 4 GPUs running DDP.
# Total GPUs = (array_size + 1) * 4
#
#SBATCH --job-name=resnet50_sweep
#SBATCH --output=logs/sweep_%A_%a.out
#SBATCH --error=logs/sweep_%A_%a.err
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --time=48:00:00
#SBATCH --array=0-3
#SBATCH -A CDA24014

# ── Setup ─────────────────────────────────────────────────────────────────────
mkdir -p logs
export NUM_SWEEPS=5
export MASTER_PORT=$((29500 + SLURM_ARRAY_TASK_ID))

echo "========================================"
echo "Array task : $SLURM_ARRAY_TASK_ID / $SLURM_ARRAY_JOB_ID"
echo "Node       : $SLURMD_NODENAME (4 GPUs)"
echo "Sweep runs : $NUM_SWEEPS per task"
echo "========================================"

# ── Create sweep once per array task ─────────────────────────────────────────
CONDA_BASE="$SCRATCH/miniforge3"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate training
module load gcc cuda

SWEEP_ID=$(wandb sweep \
    --project final-cnn-results \
    --entity egfriedm-carnegie-mellon-university \
    sweep_config_cnn.json 2>&1 | awk '/Creating sweep with ID:/ {print $NF}')
export SWEEP_ID
echo "Sweep ID: $SWEEP_ID"

# ── Launch ────────────────────────────────────────────────────────────────────
bash train_stampede3.sh
