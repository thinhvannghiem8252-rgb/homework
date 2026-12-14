#!/usr/bin/env bash
set -euo pipefail

cd ~/Desktop/BME1322-人工智能project
export PATH="/home/ubuntu/miniconda3/envs/is-rna-scout-a40/bin:$PATH"
export PYTHONPATH=.
export HF_HUB_OFFLINE=1

rm -f data/gold_standard/.v5_evidence_layer3_50.json data/gold_standard/.v5_evidence_layer3b_30.json
python -m py_compile scripts/run_v5_benchmark.py scripts/plot_v5_figures.py

echo "=== PHASE 2.3: 6-SYSTEM BENCHMARK ON LAYER 3 (50) AND LAYER 3B (30) ==="
python -u scripts/run_v5_benchmark.py \
  --v4_adapter models/deepseek_r1_7b_dpo_e1_best \
  --v5_adapter models/deepseek_r1_7b_v5_onpolicy_dpo 2>&1 | tee logs/v5_benchmark.log

echo "=== PHASE 2.4: PLOT 4 UPGRADED 300 DPI V5 FIGURES ==="
python -u scripts/plot_v5_figures.py 2>&1 | tee logs/v5_plot_figures.log
ls -lh figures/fig*_v5_*.png figures/fig*_v5_*.pdf
