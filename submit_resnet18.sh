#!/bin/bash
#
# Production sweep job — ResNet-18, TACC Vista (Grace-Hopper nodes)
# Each array task = 2 nodes (1 H200 each) = world_size 2
# Total configs explored = array_size × NUM_SWEEPS
#
#SBATCH --job-name=resnet18_sweep
#SBATCH --output=logs/resnet18_%A_%a.out
#SBATCH --error=logs/resnet18_%A_%a.err
#SBATCH --partition=gh
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --array=0-1
#SBATCH -A CDA24014

mkdir -p logs

# ── Environment ───────────────────────────────────────────────────────────────
module load gcc cuda/12.6
CONDA_BASE="${WORK}/miniforge3"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate training

# ── NCCL timeout — prevents 10-min watchdog kill during wandb.init() between sweep runs ──
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200

# ── Stage dataset to $SCRATCH before any training begins ──────────────────────
# To change datasets: update data_path in sweep_config_resnet18.json, then sbatch.
SRC_DATA=$(python3 -c "import json; d=json.load(open('sweep_config_resnet18.json')); print(d['parameters']['data_path']['value'])")
FNAME=$(basename "${SRC_DATA}")
export SCRATCH_DATA_PATH="${SCRATCH}/${FNAME}"

if [ ! -f "${SCRATCH_DATA_PATH}" ]; then
    echo "Staging ${FNAME} to \$SCRATCH ..."
    cp "${SRC_DATA}" "${SCRATCH_DATA_PATH}"
    echo "Staging complete."
else
    echo "Already staged: ${SCRATCH_DATA_PATH}"
fi

# ── Distributed config ────────────────────────────────────────────────────────
export NUM_SWEEPS=5
export MASTER_ADDR=$(scontrol show hostnames "${SLURM_NODELIST}" | head -n 1)
export MASTER_PORT=$((29500 + SLURM_ARRAY_TASK_ID))

echo "========================================"
echo "Model      : ResNet-18"
echo "Array task : ${SLURM_ARRAY_TASK_ID} / ${SLURM_ARRAY_JOB_ID}"
echo "Nodes      : ${SLURM_NNODES} (world_size=${SLURM_NNODES})"
echo "Master     : ${MASTER_ADDR}:${MASTER_PORT}"
echo "Sweep runs : ${NUM_SWEEPS} per task"
echo "Data       : ${SCRATCH_DATA_PATH}"
echo "========================================"

# ── Create W&B sweep (once, not inside srun) ──────────────────────────────────
SWEEP_ID=$(wandb sweep \
    --project final-cnn-results \
    --entity egfriedm-carnegie-mellon-university \
    sweep_config_resnet18.json 2>&1 | awk '/Creating sweep with ID:/{print $NF}')
export SWEEP_ID
echo "Sweep ID   : ${SWEEP_ID}"

srun bash train.sh
