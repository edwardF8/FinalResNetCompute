#!/bin/bash
# Launched by submit_stampede3.sh — runs on a single H100 node (4 GPUs).
# torchrun spawns 4 processes locally; no multi-node rendezvous needed.

CONDA_BASE="$SCRATCH/miniforge3"
CONFIG_PATH="sweep_config_cnn.json"
NUM_SWEEPS=${NUM_SWEEPS:-5}
MASTER_PORT=${MASTER_PORT:-29500}

# ── Modules + conda ───────────────────────────────────────────────────────────
module purge
module load gcc cuda
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate training

# ── Sweep ID ──────────────────────────────────────────────────────────────────
if [ -z "$SWEEP_ID" ]; then
    SWEEP_ID=$(wandb sweep \
        --project final-cnn-results \
        --entity egfriedm-carnegie-mellon-university \
        "$CONFIG_PATH" 2>&1 | awk '/Creating sweep with ID:/ {print $NF}')
    export SWEEP_ID
fi

echo "Node: $SLURMD_NODENAME | GPUs: 4 | Sweep: $SWEEP_ID"

# ── Launch 4 processes on this node ───────────────────────────────────────────
torchrun \
    --nproc_per_node=4 \
    --rdzv_endpoint="localhost:$MASTER_PORT" \
    --rdzv_id="$SLURM_JOB_ID" \
    --rdzv_backend=c10d \
    train.py \
    --config "$CONFIG_PATH" \
    --sweep_id "$SWEEP_ID" \
    --num_sweeps "$NUM_SWEEPS" \
    --sweep \
    --distributed
