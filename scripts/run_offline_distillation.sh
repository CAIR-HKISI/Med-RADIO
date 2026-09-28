#!/usr/bin/env bash
# End-to-end offline distillation: cache features, then train.
#
#   bash scripts/run_offline_distillation.sh [extract|train|all]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

EXTRACT_CONFIG="configs/preprocessing/setting2_offline.yaml"
TRAIN_CONFIG="configs/experiment/setting2_medical_only_offline.yaml"

NPROC="${NPROC:-8}"
EXTRACT_BS="${EXTRACT_BS:-32}"

step="${1:-all}"

if [[ "${step}" == "extract" || "${step}" == "all" ]]; then
    echo "[1/2] Extracting teacher features ..."
    accelerate launch --num_processes "${NPROC}" \
        scripts/extract_teacher_features.py \
        --config "${EXTRACT_CONFIG}" \
        --batch-size "${EXTRACT_BS}"
fi

if [[ "${step}" == "train" || "${step}" == "all" ]]; then
    echo "[2/2] Training student on cached features ..."
    accelerate launch --num_processes "${NPROC}" \
        scripts/train_new_offline.py \
        --config "${TRAIN_CONFIG}"
fi
