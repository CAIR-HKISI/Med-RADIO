#!/usr/bin/env bash
# nohup wrapper around scripts/run_extract_features_npu.sh.
#
# Detaches the 8x NPU extraction job from the current shell and writes both
# stdout and stderr to logs/extract_<timestamp>.log. Exits immediately after
# launch and prints the PID + log path.
#
# Usage:
#   bash scripts/run_extract_features_npu_nohup.sh
#   BATCH_SIZE=192 NUM_WORKERS=8 bash scripts/run_extract_features_npu_nohup.sh
#   EXTRACT_CONFIG=configs/preprocessing/setting2_offline.yaml \
#       bash scripts/run_extract_features_npu_nohup.sh
#
# Env passthrough (forwarded to run_extract_features_npu.sh):
#   NUM_PROCESSES, BATCH_SIZE, NUM_WORKERS, AUTOCAST_DTYPE,
#   EXTRACT_CONFIG, ASCEND_VISIBLE_DEVICES
#
# Tracking:
#   tail -f logs/extract_<ts>.log
#   ps -ef | grep extract_teacher_features | grep -v grep
#   pkill -f extract_teacher_features.py    # stop all ranks

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p logs
TS="$(date +%Y%m%d_%H%M%S)"
LOG="logs/extract_${TS}.log"

# Run the real launcher under nohup, fully detached.
nohup bash scripts/run_extract_features_npu.sh \
    > "${LOG}" 2>&1 &

PID=$!
disown "${PID}" || true

echo "Launched extraction in background."
echo "  PID = ${PID}"
echo "  LOG = ${REPO_ROOT}/${LOG}"
echo
echo "Follow:  tail -f ${LOG}"
echo "Stop:    pkill -f extract_teacher_features.py"
