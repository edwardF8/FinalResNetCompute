#!/bin/bash
# train.sh — launched via: srun bash train.sh
# Runs on EACH node; SLURM sets NODE_RANK automatically via SLURM_NODEID.
# Vista: 1 H200 per node → nproc_per_node=1, nnodes=2 → world_size=2.

CONDA_BASE="${WORK}/miniforge3"
CONFIG_PATH="sweep_config_cnn.json"
NUM_SWEEPS="${NUM_SWEEPS:-5}"
MASTER_PORT="${MASTER_PORT:-29500}"

module purge
module load gcc cuda/12.6
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate training

: "${SWEEP_ID:?ERROR: SWEEP_ID must be exported by submit_job.sh before calling srun}"

echo "=== Node ${SLURM_NODEID}/${SLURM_NNODES} (${SLURMD_NODENAME}) | Sweep ${SWEEP_ID} ==="

torchrun \
    --nnodes="${SLURM_NNODES}" \
    --node_rank="${SLURM_NODEID}" \
    --nproc_per_node=1 \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    --rdzv_id="${SLURM_JOB_ID}" \
    train.py \
    --config     "${CONFIG_PATH}" \
    --sweep_id   "${SWEEP_ID}" \
    --num_sweeps "${NUM_SWEEPS}" \
    --distributed
