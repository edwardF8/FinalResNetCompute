#!/bin/bash
#
# Quick functional test for an idev session — single GPU, no DDP, no staging.
# Run from the project directory after activating your conda env.
#
# Usage:
#   bash test_idev.sh resnet50   (default)
#   bash test_idev.sh resnet18

MODEL="${1:-resnet50}"

module load gcc cuda/12.6
CONDA_BASE="${WORK}/miniforge3"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate training

if [ "${MODEL}" = "resnet18" ]; then
    BASE_CONFIG="sweep_config_resnet18.json"
else
    BASE_CONFIG="sweep_config_cnn.json"
fi

echo "========================================"
echo "Model  : ${MODEL}"
echo "Config : ${BASE_CONFIG}"
echo "Epochs : 2  |  Sweeps : 1  |  No staging"
echo "========================================"

# Build a temp config with 2 epochs so the test finishes quickly
TMP_CONFIG=$(mktemp /tmp/test_config_XXXX.json)
python3 -c "
import json, sys
with open('${BASE_CONFIG}') as f:
    d = json.load(f)
d['parameters']['num_epochs']['value'] = 2
json.dump(d, sys.stdout)
" > "${TMP_CONFIG}"

# Create a wandb sweep from the temp config
SWEEP_ID=$(wandb sweep \
    --project final-cnn-results \
    --entity egfriedm-carnegie-mellon-university \
    "${TMP_CONFIG}" 2>&1 | awk '/Creating sweep with ID:/{print $NF}')

echo "Sweep ID : ${SWEEP_ID}"
echo ""

# Single GPU, 1 sweep run, no DDP
python train.py \
    --config    "${TMP_CONFIG}" \
    --sweep_id  "${SWEEP_ID}" \
    --num_sweeps 1

rm "${TMP_CONFIG}"
