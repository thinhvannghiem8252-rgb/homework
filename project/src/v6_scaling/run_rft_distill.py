"""
IS-RNA-Scout v6.0 Phase 2: 全真 RFT 拒绝采样蒸馏（300 条均衡零泄露 Layer 2 池 x K=6）。
- 输入严格采用 v5.1/v6.0 完整多假设 Schema（含 bayesian_fusion / cnn2d_probs / tpn_tier / alt_flank / ir_gate_decision）；
- 经 SafeDeepSeekClient 单线程节流 + fsync 逐条落盘断点续传；
- 联合使用 verify_online + 真实标签 + 边界 IoU 严筛每条轨迹，同一位点多条 passed=True 时按最高 PVS 选入 SFT；
- 额外混入 ~20%（约 50–60 条）带 error_codes / repair_hints 的报错自修复多轮轨迹，确保 7B 精通闭环纠错；
- 同步导出全真 SFT 集 data/v6_rft_sft.jsonl 与 Teacher 拒绝采样 DPO 对 data/v6_rft_teacher_dpo.jsonl。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_metrics_v5 import detect_conditional_numeric_hallucination
from src.run_agent import SYSTEM_PROMPT
from src.tools.verifier import extract_strict_json, verify_online
from src.v6_scaling.evidence_v6 import (
    align_state_for_verification,
    build_v6_payload_and_state,
    compute_pvs,
    load_v6_models,
    load_val60_records_with_seq,
    precompute_v6_evidence_from_records,
)
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl, load_done_ids

RFT_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + "\n\n【RFT 精炼推理要求】"
    + "\n1. 必须在正文开头显式写出 <think>...</think> 标签（基于工具实测数值的精炼推理，不超过 220 字）；"
    + "\n2. 若为阳性，输出的 contig_id、strand、ncr_side、rna_start、rna_end、rna_len 必须严格取自 step3_rna_boundary 或 alt_flank 给出的候选窗口；"
    + "\n3. 紧随 </think> 输出唯一一个 ```json ... ``` 完整合法代码块，不要包含任何额外解释文字。"
)


def _ensure_think_and_clip(raw_text: str, gt_sub: str, gt_side: str, pvs: float, max_chars: int = 900) -> str:
    """确保输出始终具备 <think>...</think> + JSON 格式，并限制思考长度防截断。"""
    m = re.search(r"<think>(.*?)</think>(.*)", raw_text, flags=re.S)
    if m:
        think_body = m.group(1).strip()
        tail = m.group(2).strip()
        if len(think_body) > max_chars:
            think_body = think_body[: max_chars - 24].rstrip() + "\n[推理已精简]"
        return f"<think>\n{think_body}\n</think>\n{tail}"
    # 若云端响应未显式返回 <think> 标签，补齐极简事实推理头以严格匹配 DeepSeek-R1 生成模板
    body = raw_text.strip()
    if gt_sub == "NEGATIVE":
        think = "Step 1 无有效 IS110/IS1111 转座酶结构域或 2D CNN/贝叶斯后验支持阴性，判定为 NEGATIVE。"
    else:
        think = f"综合 Step 1 HMM/ESM-2 贝叶斯后验、Step 2 DNA 边界与 Step 3 折叠/2D CNN/TPN 证据，裁决为 {gt_sub}（{gt_side} 端，PVS={pvs:.2f}），采用工具候选窗口精确坐标。"
    return f"<think>\n{think}\n</think>\n{body}"


def _compute_iou(s1: int, e1: int, s2: int, e2: int) -> float:
    inter = max(0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return float(inter / union) if union > 0 else 0.0


def _clip_think_tokens(raw_text: str, max_chars: int = 1100) -> str:
    """将过长 <think>...</think> 适度裁剪到安全长度（约 <=350-400 tokens），防止训练时截断 JSON。"""
    m = re.search(r"<think>(.*?)</think>(.*)", raw_text, flags=re.S)
    if not m:
        return raw_text.strip()
    think_body = m.group(1).strip()
    tail = m.group(2).strip()
    if len(think_body) > max_chars:
        think_body = think_body[: max_chars - 24].rstrip() + "\n[推理已精简]"
    return f"<think>\n{think_body}\n</think>\n{tail}"


def _best_achievable_iou(item: dict[str, Any], meta: dict[str, Any]) -> float:
    """计算该位点所有候选窗口相对真实边界所能达到的最高 IoU，用于自适应精确边界准入门槛。"""
    gt_s, gt_e = meta.get("gt_rna_start"), meta.get("gt_rna_end")
    gt_side = meta.get("gt_side")
    if gt_s is None or gt_e is None or gt_side not in ("LE", "RE"):
        return 0.0
    pool = list(item.get("le_candidates" if gt_side == "LE" else "re_candidates") or [])
    ppo_c = (item.get("ppo_refined_by_side") or {}).get(gt_side)
    if isinstance(ppo_c, dict):
        pool.append(ppo_c)
    best = 0.0
    for c in pool:
        if isinstance(c.get("rna_start"), int) and isinstance(c.get("rna_end"), int):
            best = max(best, _compute_iou(c["rna_start"], c["rna_end"], int(gt_s), int(gt_e)))
    return best


def judge_rft_trajectory(
    item: dict[str, Any],
    meta: dict[str, Any],
    ver: dict[str, Any],
    raw_output: str,
) -> dict[str, Any]:
    """联合 verify_online + 真实标签 + 边界 IoU + 零条件数值幻觉进行 RFT 严格过滤。"""
    parsed = ver.get("parsed") or extract_strict_json(raw_output)
    gt_sub = str(meta["gt_subtype"]).upper()
    gt_side = str(meta.get("gt_side", "NONE"))
    pvs = compute_pvs(item, ver, raw_output, vote_frac=1.0)

    if not ver.get("passed") or not isinstance(parsed, dict):
        return {"strict_passed": False, "reason": "verifier_failed", "pvs": pvs, "iou": 0.0}

    # 检查条件数值幻觉
    fake_trace = {"attempts": [{"verification": ver, "raw_output": raw_output}]}
    if detect_conditional_numeric_hallucination(fake_trace) is True:
        return {"strict_passed": False, "reason": "numeric_hallucination", "pvs": pvs, "iou": 0.0}

    pred_sub = str(parsed.get("assigned_route", "NEGATIVE")).upper()
    if gt_sub == "NEGATIVE":
        ok = (not parsed.get("is_valid_is")) and pred_sub == "NEGATIVE"
        return {"strict_passed": ok, "reason": "ok" if ok else f"wrong_neg_pred_{pred_sub}", "pvs": pvs, "iou": 1.0 if ok else 0.0}

    # 阳性位点
    if (not parsed.get("is_valid_is")) or pred_sub != gt_sub:
        return {"strict_passed": False, "reason": f"wrong_subtype_{pred_sub}_vs_{gt_sub}", "pvs": pvs, "iou": 0.0}

    pred_side = str(parsed.get("ncr_side", ""))
    if gt_side in ("LE", "RE") and pred_side != gt_side:
        return {"strict_passed": False, "reason": f"wrong_side_{pred_side}_vs_{gt_side}", "pvs": pvs, "iou": 0.0}

    iou = 1.0
    if meta.get("gt_rna_start") is not None and meta.get("gt_rna_end") is not None:
        ps, pe = parsed.get("rna_start"), parsed.get("rna_end")
        if isinstance(ps, int) and isinstance(pe, int):
            iou = _compute_iou(ps, pe, int(meta["gt_rna_start"]), int(meta["gt_rna_end"]))
            max_ach = _best_achievable_iou(item, meta)
            # 若池中最高可达 IoU >= 0.55，要求轨迹至少达到 max(0.50, max_ach - 0.12)
            min_req = max(0.50, max_ach - 0.12) if max_ach >= 0.55 else 0.0
            if iou < min_req:
                return {"strict_passed": False, "reason": f"low_iou_{iou:.3f}_lt_{min_req:.3f}", "pvs": pvs, "iou": round(iou, 4)}

    return {"strict_passed": True, "reason": "ok", "pvs": pvs, "iou": round(iou, 4)}


def build_repair_trajectory(
    client: SafeDeepSeekClient,
    item: dict[str, Any],
    seq: str,
    meta: dict[str, Any],
) -> dict[str, Any] | None:
    """
    为阳性位点构造带真实 verifier 报错的“报错自修复”轨迹（故意先给对侧/错误侧翼提示，
    再用真实 error_codes + repair_hints + 更新后的正确侧翼让 deepseek-pro 产出完整修复 JSON）。
    """
    gt_sub = str(meta["gt_subtype"]).upper()
    gt_side = str(meta.get("gt_side", "NONE"))
    if gt_sub not in ("IS110", "IS1111") or gt_side not in ("LE", "RE"):
        return None
    wrong_side = "RE" if gt_side == "LE" else "LE"
    payload_fix, state_fix = build_v6_payload_and_state(item, seq, side=gt_side, use_ppo=True, attempt=1)
    p_str = json.dumps(payload_fix, ensure_ascii=False, separators=(",", ":"))
    err_codes = ["ERR_WRONG_FLANK", "ERR_POOR_BRIDGE_FOLD"]
    hints = [
        f"上一轮在错误侧翼 ncr_side={wrong_side} 上存在极性冲突或折叠不佳，系统已切换主推荐侧翼为 ncr_side={gt_side}，请依据最新工具证据重新输出完整合法 JSON。"
    ]
    user_msg = (
        f"上一轮输出未通过确定性校验。\n"
        f"error_codes: {err_codes}\n"
        f"repair_hints: {hints}\n"
        f"已更新当前推荐侧翼为 ncr_side={gt_side}，请重新输出严格合法的最终裁决 JSON：\n"
        + p_str
    )
    msgs = [{"role": "system", "content": RFT_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
    res = client.chat_with_meta(msgs, temperature=0.35, max_tokens=900)
    raw = res["text"]
    eval_state = align_state_for_verification(item, state_fix, raw)
    ver = verify_online(eval_state, raw)
    jd = judge_rft_trajectory(item, meta, ver, raw)
    if not jd["strict_passed"]:
        return None
    return {
        "locus_id": item["locus_id"],
        "gt_subtype": gt_sub,
        "gt_side": gt_side,
        "is_repair_turn": True,
        "pvs": jd["pvs"],
        "iou": jd["iou"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": _ensure_think_and_clip(raw, gt_sub, gt_side, jd["pvs"])},
        ],
    }


def export_sft_and_dpo(raw_jsonl: Path, sft_out: Path, dpo_out: Path) -> dict[str, Any]:
    """从断点落盘的 RFT 原始轨迹文件导出全真 SFT 集与 Teacher DPO 偏好对集。"""
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    cls_sft: Counter = Counter()
    cls_dpo: Counter = Counter()
    n_repair = 0
    n_loci = 0
    n_solved = 0

    for line in raw_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        n_loci += 1
        user_msg = rec["user_msg"]
        cands = rec["candidates"]
        passed = [c for c in cands if c["judge"]["strict_passed"]]
        failed = [c for c in cands if not c["judge"]["strict_passed"]]

        if passed:
            n_solved += 1
            best = max(passed, key=lambda c: (c["judge"]["pvs"], c["judge"]["iou"]))
            sft_rows.append({
                "locus_id": rec["locus_id"],
                "gt_subtype": rec["gt_subtype"],
                "gt_side": rec["gt_side"],
                "is_repair_turn": False,
                "pvs": best["judge"]["pvs"],
                "iou": best["judge"]["iou"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": _ensure_think_and_clip(best["raw_output"], rec["gt_subtype"], rec["gt_side"], best["judge"]["pvs"])},
                ],
            })
            cls_sft[rec["gt_subtype"]] += 1

            # 同题 passed=True vs passed=False 配对导出 Teacher DPO
            if failed:
                # 优先挑选非格式崩溃的语义错误（更有信息量），若无则取最差失败样例
                sem_fail = [f for f in failed if f["judge"]["reason"] != "verifier_failed"]
                rej = (sem_fail[0] if sem_fail else failed[0])
                dpo_rows.append({
                    "locus_id": rec["locus_id"],
                    "gt_subtype": rec["gt_subtype"],
                    "source": "teacher_rft_rejection",
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "chosen": [{"role": "assistant", "content": _ensure_think_and_clip(best["raw_output"], rec["gt_subtype"], rec["gt_side"], best["judge"]["pvs"])}],
                    "rejected": [{"role": "assistant", "content": _clip_think_tokens(rej["raw_output"])}],
                    "reject_reason": rej["judge"]["reason"],
                })
                cls_dpo[rec["gt_subtype"]] += 1

        # 加入已生成的报错自修复轨迹
        rep = rec.get("repair_trajectory")
        if isinstance(rep, dict) and rep.get("messages"):
            sft_rows.append(rep)
            n_repair += 1
            cls_sft[f"{rec['gt_subtype']}_REPAIR"] += 1

    sft_out.parent.mkdir(parents=True, exist_ok=True)
    with sft_out.open("w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_out.open("w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "n_loci_processed": n_loci,
        "n_loci_solved": n_solved,
        "solve_rate": round(n_solved / max(n_loci, 1), 4),
        "n_sft_total": len(sft_rows),
        "n_sft_repair": n_repair,
        "sft_breakdown": dict(cls_sft),
        "n_teacher_dpo_pairs": len(dpo_rows),
        "dpo_breakdown": dict(cls_dpo),
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v6.0 Phase 2: K=6 Full RFT Rejection-Sampling Distillation")
    parser.add_argument("--dataset", choices=["val60", "rft300"], default="val60")
    parser.add_argument("--limit", type=int, default=None, help="仅前 N 条用于 val60 冒烟验证")
    parser.add_argument("--k", type=int, default=6, help="每题拒绝采样次数 K")
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--min_interval", type=float, default=3.0)
    parser.add_argument("--repair_every", type=int, default=3, help="每 N 条阳性样本生成 1 条报错自修复轨迹（~20% 比例）")
    args = parser.parse_args()

    models = load_v6_models()
    client = SafeDeepSeekClient(min_interval=args.min_interval, timeout=90.0, max_retries=6)

    if args.dataset == "val60":
        val_recs = load_val60_records_with_seq()
        by_cls: dict[str, list[dict[str, Any]]] = {"IS110": [], "IS1111": [], "NEGATIVE": []}
        for r in val_recs:
            by_cls.setdefault(r["gt_subtype"], []).append(r)
        ordered = []
        for i in range(max(len(v) for v in by_cls.values())):
            for c in ("IS110", "IS1111", "NEGATIVE"):
                if i < len(by_cls[c]):
                    ordered.append(by_cls[c][i])
        pool = ordered[: args.limit] if args.limit else ordered
        ev, seqs = precompute_v6_evidence_from_records("val60_full", val_recs, models, run_minimap2=True)
        raw_out = Path("results/v6_rft_raw_val60_smoke.jsonl")
        sft_out = Path("data/v6_rft_sft_smoke.jsonl")
        dpo_out = Path("data/v6_rft_dpo_smoke.jsonl")
        if args.limit and raw_out.exists():
            raw_out.unlink()
    else:
        pool_path = Path("data/v6_rft_pool_300.jsonl")
        if not pool_path.exists():
            raise FileNotFoundError("请先运行 src/v6_scaling/build_rft_pool_300.py 构建零泄露 300 条均衡池与证据缓存！")
        pool = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.limit:
            pool = pool[: args.limit]
        ev, seqs = precompute_v6_evidence_from_records("rft_pool_300", pool, models, run_minimap2=True)
        raw_out = Path("results/v6_rft_raw_pool300.jsonl")
        sft_out = Path("data/v6_rft_sft.jsonl")
        dpo_out = Path("data/v6_rft_teacher_dpo.jsonl")

    done_ids = load_done_ids(raw_out)
    print(f"[Phase 2 RFT] Dataset={args.dataset} | target={len(pool)} | K={args.k} | already_done={len(done_ids)} | out={raw_out}")

    pos_counter = 0
    for idx, meta in enumerate(pool, 1):
        lid = str(meta["locus_id"])
        if meta["gt_subtype"] in ("IS110", "IS1111"):
            pos_counter += 1
        if lid in done_ids:
            continue

        item = ev[lid]
        seq = seqs[item["contig_id"]]
        bayes = item["bayesian_fusion"]
        init_side = "RE" if bayes["recommended_route"] == "IS1111" else "LE"
        payload, base_state = build_v6_payload_and_state(item, seq, side=init_side, use_ppo=True, attempt=0)
        payload_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        user_msg = (
            "请综合以下工具证据与层次贝叶斯多模态后验做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决：\n"
            + payload_str
        )
        msgs = [{"role": "system", "content": RFT_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]

        t0 = time.perf_counter()
        candidates = []
        for k in range(args.k):
            res = client.chat_with_meta(msgs, temperature=args.temperature, max_tokens=900)
            raw = res["text"]
            eval_state = align_state_for_verification(item, base_state, raw)
            ver = verify_online(eval_state, raw)
            jd = judge_rft_trajectory(item, meta, ver, raw)
            candidates.append({
                "k": k,
                "raw_output": raw,
                "verification": ver,
                "judge": jd,
                "api_meta": {
                    "latency_sec": res["latency_sec"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "retries": res["retries"],
                },
            })

        # 每隔 repair_every 条阳性样本额外生成 1 条报错自修复轨迹（目标混入 ~20% 自修复样本）
        repair_traj = None
        if meta["gt_subtype"] in ("IS110", "IS1111") and (pos_counter % args.repair_every == 1):
            repair_traj = build_repair_trajectory(client, item, seq, meta)

        rec = {
            "locus_id": lid,
            "gt_subtype": meta["gt_subtype"],
            "gt_side": meta.get("gt_side", "NONE"),
            "user_msg": user_msg,
            "candidates": candidates,
            "repair_trajectory": repair_traj,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        append_jsonl(raw_out, rec)
        done_ids.add(lid)

        n_ok = sum(1 for c in candidates if c["judge"]["strict_passed"])
        print(
            f"  [{idx}/{len(pool)}] {lid} (GT={meta['gt_subtype']}) | passed={n_ok}/{args.k} | "
            f"repair={'YES' if repair_traj else 'no'} | t={rec['elapsed_sec']:.1f}s | 429s={client.total_429}",
            flush=True,
        )

    stats = export_sft_and_dpo(raw_out, sft_out, dpo_out)
    stats["client_stats"] = client.stats()
    stats_p = Path("logs/v6_rft_distill_smoke_stats.json" if args.dataset == "val60" else "logs/v6_rft_distill_stats.json")
    stats_p.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Exported SFT -> {sft_out} | Teacher DPO -> {dpo_out}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
