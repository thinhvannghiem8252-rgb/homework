#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="${CONDA_PREFIX:+$CONDA_PREFIX/bin:}$PATH"
export PYTHONUNBUFFERED=1
cd "$ROOT_DIR"

echo "[v7.2 EVAL START] $(date)"
echo "=== Stage 2: Dev/Diagnostic Benchmarks ==="
python scripts/v7_2/run_v7_2_upgrade.py --stage eval_benchmarks

echo "=== Stage 3: P2-2 val_60 Strict OOS Full Pareto ==="
python scripts/v7_2/run_v7_2_upgrade.py --stage eval_val60_oos

echo "[v7.2 EVAL DONE] $(date)"
