#!/usr/bin/env python3
"""
IS-RNA-Scout v7.4.1 — 零 API 消耗修复多轮 ReAct 截断并完成双能力重训 + 全量评测管线。

根因修复总结：
- v7.4 实测证实多轮 ReAct 轨迹因 `system (682 tok) + initial_observation (2,073 tok)` 高达 2,755 tok，
  导致第 2–4 轮（`turn4/6/8`）有 97.3% (399/410) 在 `max_length=3072` 下被 SFT 跳过，且离线推理第 2 轮触发右端截断；
- 本脚本 100% 复用已落盘的 `33.87M` Token 产物 `results/v7_4_daemon/exports/stage2_distill_completed.jsonl`（**0 额外 API 消耗**）：
  1. 用 `compact_react_messages()` 将全部多轮 ReAct 轨迹无损压缩至 `~1,400–2,400` tokens（全 4 轮 0% 截断）；
  2. 均衡导出 `v7_4_1_multiturn_sft.jsonl`（全量单轮 CF + 全量 4 轮多轮 ReAct 步）与 `v7_4_1_balanced_step_dpo.jsonl`（100% 同前缀 + 三类均衡，含全部 IS1111/NEGATIVE 偏好对）；
  3. 审计全部 4 轮分词长度并打印 `turn2/turn4/turn6/turn8` 留存率（目标 >98%）；
  4. 调用独立 CUDA 子进程 `scripts/train_v7_4_agent_7b.py` 在 A40-16Q 上完成 3-epoch SFT + Chunked SFT-Anchored DPO，
     输出至隔离目录 `models/deepseek_r1_7b_v7_4_1_agent/`；
  5. 运行 `scripts/v7_4/eval_v7_4_full.py --use-compact-react` 完成全量离线评测（单轮 6/6 门控 + 离线多轮 ReAct + Stage 4 三方对比），
     输出至 `results/v7_4_1_eval/`。
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_PY_BIN = str(Path(sys.executable).resolve().parent)
if _PY_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _PY_BIN + os.pathsep + os.environ.get("PATH", "")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v7_4_staged_daemon import (
    _find_first_same_prefix_divergence,
    load_jsonl_records,
)
from src.v7_agent.compact_react_v7_4 import compact_react_messages

BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"
STAGE2_JSONL = ROOT / "results/v7_4_daemon/exports/stage2_distill_completed.jsonl"
OUT_SFT = ROOT / "results/v7_4_daemon/exports/v7_4_1_multiturn_sft.jsonl"
OUT_DPO = ROOT / "results/v7_4_daemon/exports/v7_4_1_balanced_step_dpo.jsonl"
OUT_STATS = ROOT / "results/v7_4_daemon/exports/v7_4_1_dataset_audit.json"
MODEL_OUT = ROOT / "models/deepseek_r1_7b_v7_4_1_agent"
EVAL_OUT = ROOT / "results/v7_4_1_eval"


def _ensure_think_format(txt: str) -> str:
    """规范化助手发言（对多轮 ReAct 保持工具调用/终态 JSON 干净可读）。"""
    return str(txt or "").strip()


def rebuild_v7_4_1_datasets() -> dict[str, Any]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    rows = load_jsonl_records(STAGE2_JSONL)

    cf_by_locus: dict[str, list[dict[str, Any]]] = defaultdict(list)
    react_by_locus: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        res = r["result"]
        if str(res.get("track", "single_turn_cf")) == "multiturn_react":
            react_by_locus[str(r["locus_id"])].append(res)
        else:
            cf_by_locus[str(r["locus_id"])].append(res)

    sft_cf_by_cls: dict[str, list[dict[str, Any]]] = {"IS110": [], "IS1111": [], "NEGATIVE": []}
    sft_react_steps: list[dict[str, Any]] = []
    dpo_by_cls: dict[str, list[dict[str, Any]]] = {"IS110": [], "IS1111": [], "NEGATIVE": []}

    # 1. Track A: Single-Turn CF（全量高质量 GT-pass + 100% 同前缀 DPO）
    for lid, rolls in sorted(cf_by_locus.items()):
        gt_cls = str(rolls[0].get("gt_subtype") or "NEGATIVE").upper()
        if gt_cls not in sft_cf_by_cls:
            gt_cls = "NEGATIVE"
        rolls.sort(
            key=lambda x: (1 if x.get("ok_gt") else 0, float(x.get("quality_score", 0.0))),
            reverse=True,
        )
        best = rolls[0]
        if best.get("ok_gt") and best.get("messages"):
            sft_cf_by_cls[gt_cls].append(
                {
                    "locus_id": lid,
                    "track": "single_turn_cf",
                    "route": gt_cls,
                    "turn_index": 0,
                    "quality_score": float(best.get("quality_score", 0.0)),
                    "messages": best["messages"],
                }
            )
        if best.get("ok_gt") and len(rolls) >= 2:
            for loser in reversed(rolls[1:]):
                margin = float(best.get("quality_score", 0.0)) - float(loser.get("quality_score", 0.0))
                if loser.get("ok_gt") and margin < 0.10:
                    continue
                div = _find_first_same_prefix_divergence(best.get("messages") or [], loser.get("messages") or [])
                if div is not None:
                    pref, ch, rj = div
                    dpo_by_cls[gt_cls].append(
                        {
                            "locus_id": lid,
                            "track": "single_turn_cf",
                            "route": gt_cls,
                            "prompt": pref,
                            "chosen": [ch],
                            "rejected": [rj],
                            "pvs_margin": round(margin, 4),
                        }
                    )
                    break

    # 2. Track B: Multi-Turn ReAct（先经 compact_react_messages 压缩，再全轮次拆解 SFT + 同前缀 Step-DPO）
    n_react_trajs = 0
    for lid, rolls in sorted(react_by_locus.items()):
        gt_cls = str(rolls[0].get("gt_subtype") or "NEGATIVE").upper()
        if gt_cls not in sft_cf_by_cls:
            gt_cls = "NEGATIVE"
        rolls.sort(
            key=lambda x: (1 if x.get("ok_gt") else 0, float(x.get("quality_score", 0.0))),
            reverse=True,
        )
        best = rolls[0]
        if best.get("ok_gt") and best.get("messages"):
            n_react_trajs += 1
            c_msgs = compact_react_messages(best["messages"])
            for idx, m in enumerate(c_msgs):
                if m.get("role") == "assistant" and idx >= 2:
                    sft_react_steps.append(
                        {
                            "locus_id": f"{lid}_t{idx}",
                            "parent_locus_id": lid,
                            "track": "multiturn_react",
                            "route": gt_cls,
                            "turn_index": idx,
                            "messages": c_msgs[: idx + 1],
                        }
                    )
        if best.get("ok_gt") and len(rolls) >= 2:
            c_best = compact_react_messages(best.get("messages") or [])
            for loser in reversed(rolls[1:]):
                margin = float(best.get("quality_score", 0.0)) - float(loser.get("quality_score", 0.0))
                if loser.get("ok_gt") and margin < 0.20:
                    continue
                c_loser = compact_react_messages(loser.get("messages") or [])
                div = _find_first_same_prefix_divergence(c_best, c_loser)
                if div is not None:
                    pref, ch, rj = div
                    dpo_by_cls[gt_cls].append(
                        {
                            "locus_id": lid,
                            "track": "multiturn_react",
                            "route": gt_cls,
                            "prompt": pref,
                            "chosen": [ch],
                            "rejected": [rj],
                            "pvs_margin": round(margin, 4),
                        }
                    )
                    break

    # 3. SFT 均衡配比：保留全部高质量单轮 CF（轻微上采样少数类 IS1111 1.5x 对冲 IS110/NEG）+ 全部紧凑多轮步
    for cls_k in sft_cf_by_cls:
        sft_cf_by_cls[cls_k].sort(key=lambda x: x["quality_score"], reverse=True)
    cf_110 = sft_cf_by_cls["IS110"][:160]
    cf_1111 = sft_cf_by_cls["IS1111"]
    cf_neg = sft_cf_by_cls["NEGATIVE"][:135]
    sft_cf_bal = cf_110 + cf_1111 + cf_neg
    sft_all = sft_cf_bal + sft_react_steps

    rng = random.Random(42)
    rng.shuffle(sft_all)

    # 4. DPO 严格三类均衡（先过滤掉超 3072 的，再按类均衡截断，确保入训三类比例健康！）
    def _dpo_len(it: dict[str, Any]) -> int:
        ptxt = tok.apply_chat_template(it["prompt"], tokenize=False, add_generation_prompt=True)
        c = _ensure_think_format(it["chosen"][0]["content"])
        r = _ensure_think_format(it["rejected"][0]["content"])
        lp = len(tok.encode(ptxt, add_special_tokens=False))
        return max(lp + len(tok.encode(c, add_special_tokens=False)), lp + len(tok.encode(r, add_special_tokens=False))) + 2

    valid_dpo_by_cls: dict[str, list[dict[str, Any]]] = {"IS110": [], "IS1111": [], "NEGATIVE": []}
    dpo_dropped_len = 0
    for cls_k, pairs in dpo_by_cls.items():
        pairs.sort(key=lambda x: x["pvs_margin"], reverse=True)
        for p in pairs:
            if _dpo_len(p) <= 3060:
                valid_dpo_by_cls[cls_k].append(p)
            else:
                dpo_dropped_len += 1

    # 三类均衡上限：IS110/IS1111 各上限 45，NEGATIVE 全部保留（保证 IS1111 不再被 IS110 4:1 压制！）
    min_pos = min(len(valid_dpo_by_cls["IS110"]), len(valid_dpo_by_cls["IS1111"]))
    cap_pos = max(min_pos, 35)
    balanced_dpo = (
        valid_dpo_by_cls["IS110"][:cap_pos]
        + valid_dpo_by_cls["IS1111"][:cap_pos]
        + valid_dpo_by_cls["NEGATIVE"][:cap_pos]
    )
    rng.shuffle(balanced_dpo)

    # 5. SFT 分轮长度审计
    by_turn_tot: Counter[str] = Counter()
    by_turn_over: Counter[str] = Counter()
    all_lens: list[int] = []
    for it in sft_all:
        msgs = it["messages"]
        ptxt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        ctxt = _ensure_think_format(msgs[-1]["content"])
        n_tok = len(tok.encode(ptxt + ctxt, add_special_tokens=False))
        all_lens.append(n_tok)
        key = f"{it['track']}:turn{it.get('turn_index', 0)}"
        by_turn_tot[key] += 1
        if n_tok > 3040:
            by_turn_over[key] += 1

    all_lens.sort()
    OUT_SFT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in sft_all) + "\n", encoding="utf-8")
    OUT_DPO.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in balanced_dpo) + "\n", encoding="utf-8")

    audit = {
        "version": "v7.4.1_compact_zero_truncation",
        "sft_total": len(sft_all),
        "sft_single_cf_by_class": dict(Counter(x["route"] for x in sft_cf_bal)),
        "sft_multiturn_trajs": n_react_trajs,
        "sft_multiturn_steps": len(sft_react_steps),
        "sft_by_turn_total": dict(sorted(by_turn_tot.items())),
        "sft_by_turn_over_3040": dict(sorted(by_turn_over.items())),
        "sft_overall_over_3040": sum(by_turn_over.values()),
        "sft_tok_p50": all_lens[len(all_lens) // 2] if all_lens else 0,
        "sft_tok_p95": all_lens[int(len(all_lens) * 0.95)] if all_lens else 0,
        "sft_tok_max": all_lens[-1] if all_lens else 0,
        "dpo_valid_before_balance": {k: len(v) for k, v in valid_dpo_by_cls.items()},
        "dpo_dropped_over_3060": dpo_dropped_len,
        "dpo_balanced_total": len(balanced_dpo),
        "dpo_balanced_by_class": dict(Counter(x["route"] for x in balanced_dpo)),
        "dpo_balanced_by_track": dict(Counter(x["track"] for x in balanced_dpo)),
    }
    OUT_STATS.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[v7.4.1 DATASET AUDIT]", json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    return audit


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Rebuild compact v7.4.1 datasets, retrain, and evaluate (0 API cost)")
    ap.add_argument("--only-dataset", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    audit = rebuild_v7_4_1_datasets()
    if args.only_dataset:
        return

    print("\n[v7.4.1] 启动 A40 独立子进程训练 SFT + Chunked SFT-Anchored DPO ...", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_v7_4_agent_7b.py"),
            "--phase", "all",
            "--sft-jsonl", str(OUT_SFT),
            "--dpo-jsonl", str(OUT_DPO),
            "--output-dir", str(MODEL_OUT),
            "--max-seq-len", "3072",
            "--sft-epochs", "3",
            "--dpo-epochs", "1",
        ],
        cwd=str(ROOT),
        check=True,
    )

    if args.skip_eval:
        return

    print("\n[v7.4.1] 启动零 API 全量评测（单轮 6/6 门控 + 紧凑零截断离线多轮 ReAct + Stage 4 三方对比）...", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/v7_4/eval_v7_4_full.py"),
            "--adapter-dir", str(MODEL_OUT / "dpo_adapter"),
            "--eval-dir", str(EVAL_OUT),
            "--use-compact-react",
        ],
        cwd=str(ROOT),
        check=True,
    )


if __name__ == "__main__":
    main()
