#!/usr/bin/env bash
# Fastest single-node 8x Ascend NPU (64GB) feature extraction.
#
# Strategy:
#   * 8 processes, one per NPU; tar list sliced across ranks.
#   * 8 DataLoader workers per process to overlap JPEG decode + PIL transforms
#     with NPU compute. Total CPU workers = 64; tune NUM_WORKERS down on small
#     boxes (cores/2 is a good starting point).
#   * batch_size=128 fits unimed_b/mri_clip/urfm/panderm/gpfm at 224x224 in
#     the activations of a 64GB NPU; bump to 192 or 256 if memory allows.
#   * bfloat16 autocast on the teacher forward (lossless re-cast: we already
#     store outputs as bf16 on disk).
#
# Usage:
#   bash scripts/run_extract_features_npu.sh
#   NUM_WORKERS=4 BATCH_SIZE=64 bash scripts/run_extract_features_npu.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# ---- Ascend env --------------------------------------------------------------
export HOME="${HOME:-/path/to/workspace}"
if [[ -f /path/to/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /path/to/Ascend/ascend-toolkit/set_env.sh
fi
mkdir -p /path/to/ascend/log
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=0

# Use all 8 NPUs
export ASCEND_VISIBLE_DEVICES="${ASCEND_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
echo "NPU devices: ${ASCEND_VISIBLE_DEVICES}"
python -c "import torch, torch_npu; print('available NPUs:', torch.npu.device_count())"

# ---- Tunables ---------------------------------------------------------------
NUM_PROCESSES="${NUM_PROCESSES:-8}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-8}"
AUTOCAST_DTYPE="${AUTOCAST_DTYPE:-bfloat16}"
EXTRACT_CONFIG="${EXTRACT_CONFIG:-configs/preprocessing/setting2_uinmed_3_offline.yaml}"

# Avoid PIL/OMP oversubscription when num_workers is high.
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

echo "Launching extraction:"
echo "  config       = ${EXTRACT_CONFIG}"
echo "  num_processes= ${NUM_PROCESSES}"
echo "  batch_size   = ${BATCH_SIZE}"
echo "  num_workers  = ${NUM_WORKERS}"
echo "  autocast     = ${AUTOCAST_DTYPE}"

accelerate launch --multi_gpu \
    --num_processes "${NUM_PROCESSES}" \
    scripts/extract_teacher_features.py \
    --config "${EXTRACT_CONFIG}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --autocast-dtype "${AUTOCAST_DTYPE}"
