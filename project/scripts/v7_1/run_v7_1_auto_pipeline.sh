#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PATH="${CONDA_PREFIX:+$CONDA_PREFIX/bin:}$PATH"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1

echo "=== [1/3] Cleaning stale pre-fix Dev profile/nollm caches (keeping calibration provenance intact) ==="
rm -f results/v7_1_eval/v7_1_profiles_*.json \
      results/v7_1_eval/v7_1_nollm_*.jsonl \
      results/v7_1_eval/v7_0_no_llm_*.jsonl \
      results/v7_1_eval/v7_1_selective_cf_bon3_*.jsonl \
      results/v7_1_eval/v7_1_full_cf_bon3_*.jsonl

echo "=== [2/3] Launching IS-RNA-Scout v7.1 Phase A (4-Config Dev/Diagnostic Ablation + Gate) ==="
python -u scripts/v7_1/run_v7_1_phase_a_and_gate.py --min_interval 0.45 --n_bon 3 --enforce_gate

echo "=== [3/3] Gate PASSED -> Auto-chaining IS-RNA-Scout v7.1 Phase B (Pool -> Profiles -> CF Distill -> SFT/DPO -> Local7B & Dual-Brain Eval) ==="
python -u scripts/v7_1/run_v7_1_phase_b_distill.py --stage build_pool
python -u scripts/v7_1/run_v7_1_phase_b_distill.py --stage prep_profiles
python -u scripts/v7_1/run_v7_1_phase_b_distill.py --stage distill --k 2 --min_interval 0.45
python -u scripts/v7_1/run_v7_1_phase_b_distill.py --stage train
python -u scripts/v7_1/run_v7_1_phase_b_distill.py --stage eval_local

echo "=== [DONE] IS-RNA-Scout v7.1 Full Auto Pipeline Finished Cleanly ==="
