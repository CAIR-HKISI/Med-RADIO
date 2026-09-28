#!/usr/bin/env bash
# Run every balancing-related test before launching real experiments.
#
# Usage:
#   bash scripts/run_balancing_tests.sh
#
# Exits non-zero on the first failure.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "============================================================"
echo "[1/4] K-feature balancers (AMTML / AdaLoss / Uncertainty CLS)"
echo "============================================================"
python src/balancing/test_balancers.py

echo
echo "============================================================"
echo "[2/4] Stream-level balancer unit tests"
echo "============================================================"
python src/balancing/test_stream_balancers.py

echo
echo "============================================================"
echo "[3/4] End-to-end integration smoke test"
echo "============================================================"
python src/balancing/test_integration.py

echo
echo "============================================================"
echo "[4/4] Experiment yaml pre-flight checks"
echo "============================================================"
python src/balancing/test_yaml_configs.py

echo
echo "============================================================"
echo "All balancing tests passed.  Safe to launch experiments."
echo "============================================================"
