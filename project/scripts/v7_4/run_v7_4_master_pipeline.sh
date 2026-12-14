#!/usr/bin/env bash
# IS-RNA-Scout v7.4 满血强化版全自动挂机主管线（严格支持断点续跑，不修改冻结 v7.1 资产，不推送 GitHub）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="${V74_PYTHON:-$(command -v python)}"
export PYTHONUNBUFFERED=1

mkdir -p logs results/v7_4_daemon results/v7_4_eval

echo "============================================================"
echo "[v7.4 Master] Start: $(date '+%Y-%m-%d %H:%M:%S')"
echo "[v7.4 Master] ROOT=$ROOT | PY=$PY"
echo "============================================================"

echo "[Step 1/6] 检查 Manifests 与四重 0/0/0/0 审计产物..."
if [[ ! -f results/v7_4_daemon/manifests/stage1_scaling_manifest.jsonl || ! -f results/v7_4_daemon/manifests/stage2_distill_manifest.jsonl || ! -f results/v7_4_daemon/manifests/stage4_redteam_manifest.jsonl ]]; then
  "$PY" scripts/v7_4/prepare_v7_4_manifests.py --only all
else
  echo "  -> Manifests 与 Stage 4 实折缓存已就绪，跳过重复构建。"
fi

echo "[Step 2/6] Stage 1: Test-Time Scaling Law (PVS-BoN-8 Guarded ReAct + 难例 LATS-lite)..."
"$PY" scripts/run_v7_4_staged_daemon.py \
  --stage stage1_scaling \
  --workers 2 \
  --stage1-k 8 \
  --init-interval 2.2 \
  --max-tokens-budget 32000000

echo "[Step 3/6] Stage 2: 四重 0/0/0/0 扩量双轨蒸馏 (Single-Turn CF K=6 + Multi-Turn ReAct K=3)..."
"$PY" scripts/run_v7_4_staged_daemon.py \
  --stage stage2_distill \
  --workers 2 \
  --stage2-k 6 \
  --stage2-react-k 3 \
  --init-interval 2.2 \
  --max-tokens-budget 65000000

echo "[Step 4/6] 单卡 A40-16Q 独立子进程训练 v7.4-Agent-7B (3-epoch SFT + Chunked SFT-Anchored DPO)..."
"$PY" scripts/train_v7_4_agent_7b.py \
  --phase all \
  --sft-jsonl results/v7_4_daemon/exports/v7_4_multiturn_sft.jsonl \
  --dpo-jsonl results/v7_4_daemon/exports/v7_4_balanced_step_dpo.jsonl \
  --output-dir models/deepseek_r1_7b_v7_4_agent \
  --max-seq-len 3072 \
  --sft-epochs 3 \
  --dpo-epochs 1

echo "[Step 5/6] Stage 4: 200 例严格 OOS 真实物理重折二核苷酸洗牌对抗评测 (Cloud Guarded ReAct)..."
"$PY" scripts/run_v7_4_staged_daemon.py \
  --stage stage4_redteam \
  --workers 2 \
  --init-interval 2.2 \
  --max-tokens-budget 75000000

echo "[Step 6/6] 全量离线评测 v7.4-Agent-7B (单轮 6/6 门控 + 离线多轮 ReAct + Stage 4 三方 TPR/FPR)..."
"$PY" scripts/v7_4/eval_v7_4_full.py \
  --adapter-dir models/deepseek_r1_7b_v7_4_agent/dpo_adapter

echo "============================================================"
echo "[v7.4 Master] ALL 6 STEPS FINISHED SUCCESSFULLY: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
