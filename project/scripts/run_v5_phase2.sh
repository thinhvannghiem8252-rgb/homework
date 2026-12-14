#!/usr/bin/env bash
set -euo pipefail

cd ~/Desktop/BME1322-人工智能project
export PATH="/home/ubuntu/miniconda3/envs/is-rna-scout-a40/bin:$PATH"
export PYTHONPATH=.

echo "=== PHASE 2.2: LIGER DR.GRPO 10-STEP DRY-RUN WITH ON-POLICY DPO STOP-LOSS ==="
pip install -q liger-kernel 2>&1 | tee logs/v5_liger_install.log || true

V5_ADAPTER=""
if HF_HUB_OFFLINE=1 python -u src/models/train_rlvr_v5_liger.py \
    --dry_run_steps 10 \
    --batch_size 2 \
    --grad_accum 4 \
    --num_generations 4 \
    --max_completion_length 512 2>&1 | tee logs/v5_liger_grpo_dryrun.log; then
  echo "=== LIGER DR.GRPO DRY-RUN PASSED -> RUNNING FULL 1-EPOCH ==="
  if HF_HUB_OFFLINE=1 python -u src/models/train_rlvr_v5_liger.py \
      --dry_run_steps 0 \
      --epochs 1 \
      --batch_size 2 \
      --grad_accum 4 \
      --num_generations 4 \
      --max_completion_length 512 2>&1 | tee logs/v5_liger_grpo_full.log; then
    V5_ADAPTER="models/deepseek_r1_7b_v5_rlvr"
  fi
fi

if [ -z "$V5_ADAPTER" ]; then
  echo "=== STOP-LOSS TRIGGERED -> RUNNING ON-POLICY MISTAKE-REPLAY SFT-ANCHORED DPO ==="
  HF_HUB_OFFLINE=1 python -u scripts/train_v5_onpolicy_dpo.py 2>&1 | tee logs/v5_onpolicy_dpo.log
  V5_ADAPTER="models/deepseek_r1_7b_v5_onpolicy_dpo"
fi
echo "SELECTED_V5_ADAPTER=$V5_ADAPTER"

echo "=== PHASE 2.3: 6-SYSTEM BENCHMARK ON LAYER 3 (50) AND LAYER 3B (30) ==="
HF_HUB_OFFLINE=1 python -u scripts/run_v5_benchmark.py \
  --v4_adapter models/deepseek_r1_7b_dpo_e1_best \
  --v5_adapter "$V5_ADAPTER" 2>&1 | tee logs/v5_benchmark.log

echo "=== PHASE 2.4: PLOT 4 UPGRADED 300 DPI V5 FIGURES ==="
python -u scripts/plot_v5_figures.py 2>&1 | tee logs/v5_plot_figures.log
ls -lh figures/fig*_v5_*.png figures/fig*_v5_*.pdf
