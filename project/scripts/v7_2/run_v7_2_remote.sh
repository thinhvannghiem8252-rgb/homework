#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="${CONDA_PREFIX:+$CONDA_PREFIX/bin:}$PATH"
export PYTHONUNBUFFERED=1
cd "$ROOT_DIR"

echo "[v7.2 PIPELINE START] $(date)"
echo "=== Stage 1: Isolated SFT (3ep) + SFT-Anchored DPO ==="
python scripts/v7_2/run_v7_2_upgrade.py --stage train

echo "=== Stage 2: Dev/Diagnostic Benchmarks (L3 n=50 + L3b n=30) ==="
python scripts/v7_2/run_v7_2_upgrade.py --stage eval_benchmarks

echo "=== Stage 3: P2-2 val_60 Strict OOS (n=41) Full 3-Tier Pareto ==="
python scripts/v7_2/run_v7_2_upgrade.py --stage eval_val60_oos

echo "[v7.2 PIPELINE DONE] $(date)"
