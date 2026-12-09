"""
IS-RNA-Scout v6.0 Phase 1: Test-Time Scaling（N=1 -> BoN-3 -> BoN-5 -> Multi-Agent Debate）。
- 强制经 SafeDeepSeekClient 单线程节流（min_interval=2.2s）+ fsync 逐条落盘断点续传；
- 冒烟测试严格限定在 val_internal_60，保护 Layer 3b 盲测纯洁性；
- Best-of-3 / Best-of-5 采用无标签连续 PVS 打分打破 verify_online 离散平局；
- Role B 采用条件证伪与冲突质询，严格防止在困难阴性上抬高 FPR；
- Role C 严格仅从工具候选坐标选择，被 verifier 拦截时同步切换侧翼状态重审（最多 2 轮修复）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v5_benchmark import compute_v5_metrics
from src.run_agent import SYSTEM_PROMPT
from src.tools.verifier import extract_strict_json, verify_online
from src.v6_scaling.evidence_v6 import (
    align_state_for_verification,
    build_v6_payload_and_state,
    compute_pvs,
    get_or_build_v6_gold_evidence,
    load_v6_models,
    load_val60_records_with_seq,
    pick_best_window_v6,
    precompute_v6_evidence_from_records,
    select_best_of_k,
)
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl, load_done_ids

ROLE_A_SYSTEM = """你是【Role A：蛋白进化专家】，仅根据 Step 1 蛋白质证据（Pfam DEDD/Tnp HMM、催化基序、ESM-2 概率、Top-2 ORF 多拷贝情况）做出简明专业判断。
硬性约束：
1. 你看不到任何 DNA IR、RNA 折叠或 1D/2D CNN 证据，绝不能臆测核酸侧翼特征；
2. 若 top_hmm_hits 为空（无 IS110/IS1111 转座酶结构域），必须明确判为 NEGATIVE；
3. 请在 180 字以内输出 3 条要点：① 蛋白初判（IS110 / IS1111 / NEGATIVE）；② 关键量化依据（E-value、ESM-2 概率、催化基序）；③ 潜在疑点（例如 ESM-2 可能跨物种过自信、或存在多拷贝 ORF 歧义）。不要输出 JSON。"""

ROLE_B_SYSTEM = """你是【Role B：核酸机制专家】，仅根据核酸边界与结构证据（空位对齐、0–2mm 亚末端 IR、1D/2D BPPM CNN 概率、ViennaRNA 茎环折叠能量、TPN 供体配对、贝叶斯冲突熵与 modal_kl）审核 Role A 的蛋白判断。
硬性约束（条件证伪与防误报红线）：
1. 防假阳性红线：若 has_pfam_hit=false 或所有候选侧翼均呈现 cnn2d(FAKE_HAIRPIN) > 0.70 / 折叠无效，你【必须附议驳回为 NEGATIVE】，严禁强行替假发夹辩护！
2. 条件反驳：仅当核酸定量证据（如合法 0–2mm 亚末端 IR + RE 端显著更优、空位实测侧翼长度反转、或对侧 2D CNN/TPN 压倒性占优）与 Role A 结论明确矛盾时，才针对 Role A 的 ESM-2 过自信发起精准定量反驳；
3. 请在 200 字以内输出 3 条要点：① 附议或反驳立场；② 推荐侧翼（LE / RE / NONE）及候选窗口坐标范围；③ 关键核酸定量依据。不要输出 JSON。"""

ROLE_C_SYSTEM = (
    SYSTEM_PROMPT
    + "\n\n【Role C 总控仲裁补充规范】\n"
    + "1. 你将同时看到完整多模态工具 JSON、Role A（蛋白专家）观点与 Role B（核酸专家）条件证伪意见；\n"
    + "2. 若为阳性，输出的 contig_id、strand、ncr_side、rna_start、rna_end、rna_len 必须严格取自工具 payload 中给出的 step3_rna_boundary 或 alt_flank 候选窗口（绝对禁止自行编造不存在的坐标或长度）；\n"
    + "3. 最终只输出一段简短 <think>...</think>（不超过 250 字）+ 严格合法的完整 JSON。"
)


def run_single_role_n5(
    client: SafeDeepSeekClient,
    item: dict[str, Any],
    seq: str,
    use_ppo: bool = True,
    n_samples: int = 5,
    temperature: float = 0.6,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """执行单角色 N=5 采样并产出 n1 / bon3 / bon5。"""
    bayes = item["bayesian_fusion"]
    init_side = "RE" if bayes["recommended_route"] == "IS1111" else "LE"
    payload, base_state = build_v6_payload_and_state(item, seq, side=init_side, use_ppo=use_ppo, attempt=0)
    payload_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    user_msg = (
        "请综合以下工具证据与层次贝叶斯多模态后验做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决"
        "（阳性坐标须严格取自 step3_rna_boundary 或 alt_flank）：\n"
        + payload_str
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]

    samples: list[dict[str, Any]] = []
    for k in range(n_samples):
        meta = client.chat_with_meta(messages, temperature=temperature, max_tokens=900)
        raw_out = meta["text"]
        eval_state = align_state_for_verification(item, base_state, raw_out)
        ver = verify_online(eval_state, raw_out)
        snap = eval_state["step3_rna_boundary"]
        samples.append({
            "sample_idx": k,
            "raw_output": raw_out,
            "verification": ver,
            "step3_snapshot": {
                "ncr_side": snap.get("ncr_side"),
                "rna_start": snap.get("rna_start"),
                "rna_end": snap.get("rna_end"),
                "rna_len": snap.get("rna_len"),
                "source": snap.get("source"),
                "tpn_metrics": snap.get("tpn_metrics"),
            } if isinstance(snap, dict) else {},
            "api_meta": {
                "latency_sec": meta["latency_sec"],
                "prompt_tokens": meta["prompt_tokens"],
                "completion_tokens": meta["completion_tokens"],
                "retries": meta["retries"],
            },
        })

    n1 = {
        "chosen_idx": 0,
        "pvs": compute_pvs(item, samples[0]["verification"], samples[0]["raw_output"], vote_frac=1.0),
        "raw_output": samples[0]["raw_output"],
        "verification": samples[0]["verification"],
        "step3_snapshot": samples[0]["step3_snapshot"],
    }
    bon3 = select_best_of_k(item, samples, 3)
    bon5 = select_best_of_k(item, samples, 5)
    return samples, n1, bon3, bon5


def run_three_role_debate(
    client: SafeDeepSeekClient,
    item: dict[str, Any],
    seq: str,
    use_ppo: bool = True,
    max_repair_rounds: int = 2,
) -> dict[str, Any]:
    """执行三角色多智能体辩论（Role A 蛋白 -> Role B 条件证伪核酸 -> Role C 仲裁与侧翼同步重审）。"""
    bayes = item["bayesian_fusion"]
    side = "RE" if bayes["recommended_route"] == "IS1111" else "LE"
    payload0, base_state = build_v6_payload_and_state(item, seq, side=side, use_ppo=use_ppo, attempt=0)
    has_pfam = bool(item["step1"].get("top_hmm_hits"))

    # Role A: 仅蛋白质进化证据
    role_a_input = json.dumps(payload0["step1_protein"], ensure_ascii=False, separators=(",", ":"))
    meta_a = client.chat_with_meta(
        [
            {"role": "system", "content": ROLE_A_SYSTEM},
            {"role": "user", "content": f"以下是位点 {item['locus_id']} 的蛋白证据，请给出专家判断：\n{role_a_input}"},
        ],
        temperature=0.3,
        max_tokens=400,
    )
    role_a_text = (meta_a["content_only"] or meta_a["text"]).strip()

    # Role B: 仅核酸证据 + 冲突指标 + has_pfam_hit + Role A 观点
    role_b_bundle = {
        "has_pfam_hit": has_pfam,
        "bayesian_conflict": {
            "entropy": payload0["bayesian_fusion"]["entropy"],
            "modal_kl": payload0["bayesian_fusion"]["modal_kl"],
            "posterior": payload0["bayesian_fusion"]["posterior"],
        },
        "step2_dna_boundary": payload0["step2_dna_boundary"],
        "step3_rna_boundary": payload0["step3_rna_boundary"],
        "alt_flank": payload0["alt_flank"],
    }
    role_b_input = json.dumps(role_b_bundle, ensure_ascii=False, separators=(",", ":"))
    meta_b = client.chat_with_meta(
        [
            {"role": "system", "content": ROLE_B_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"【Role A（蛋白专家）观点】\n{role_a_text}\n\n"
                    f"【核酸与多模态冲突证据】\n{role_b_input}\n\n"
                    "请按条件证伪规范给出你的附议或定量反驳意见："
                ),
            },
        ],
        temperature=0.3,
        max_tokens=400,
    )
    role_b_text = (meta_b["content_only"] or meta_b["text"]).strip()

    # Role C: 总控仲裁 + verifier 闭环重审（Attempt 0 + 最多 max_repair_rounds 轮修复）
    attempts_log: list[dict[str, Any]] = []
    last_ver: dict[str, Any] | None = None
    cur_side = side
    total_attempts = 1 + max_repair_rounds

    for attempt in range(total_attempts):
        payload_cur, state_cur = build_v6_payload_and_state(item, seq, side=cur_side, use_ppo=use_ppo, attempt=attempt)
        p_str = json.dumps(payload_cur, ensure_ascii=False, separators=(",", ":"))
        if attempt == 0:
            user_c = (
                f"【Role A（蛋白专家）】\n{role_a_text}\n\n"
                f"【Role B（核酸机制专家）】\n{role_b_text}\n\n"
                f"【完整多模态工具证据 JSON】\n{p_str}\n\n"
                "请综合双方辩论与工具证据输出最终裁决 JSON："
            )
        else:
            user_c = (
                f"上一轮仲裁未通过确定性校验。\n"
                f"error_codes: {last_ver['error_codes'] if last_ver else []}\n"
                f"repair_hints: {last_ver['repair_hints'] if last_ver else []}\n"
                f"系统已同步切换主推荐侧翼为 ncr_side={cur_side}，最新工具证据如下：\n{p_str}\n"
                "请严格按工具坐标重新输出合法完整的最终裁决 JSON："
            )
        meta_c = client.chat_with_meta(
            [
                {"role": "system", "content": ROLE_C_SYSTEM},
                {"role": "user", "content": user_c},
            ],
            temperature=0.2,
            max_tokens=900,
        )
        raw_c = meta_c["text"]
        eval_state = align_state_for_verification(item, state_cur, raw_c)
        ver = verify_online(eval_state, raw_c)
        last_ver = ver
        snap = eval_state["step3_rna_boundary"]
        attempts_log.append({
            "attempt": attempt,
            "side_used": cur_side,
            "raw_output": raw_c,
            "verification": ver,
            "step3_snapshot": {
                "ncr_side": snap.get("ncr_side"),
                "rna_start": snap.get("rna_start"),
                "rna_end": snap.get("rna_end"),
                "rna_len": snap.get("rna_len"),
                "source": snap.get("source"),
                "tpn_metrics": snap.get("tpn_metrics"),
            } if isinstance(snap, dict) else {},
            "api_meta": {
                "latency_sec": meta_c["latency_sec"],
                "prompt_tokens": meta_c["prompt_tokens"],
                "completion_tokens": meta_c["completion_tokens"],
                "retries": meta_c["retries"],
            },
        })

        if ver["passed"] or attempt == total_attempts - 1:
            break

        # 同步切换侧翼状态重审
        parsed = extract_strict_json(raw_c) or {}
        action = parsed.get("repair_action") if isinstance(parsed.get("repair_action"), dict) else {}
        if any(e in ver["error_codes"] for e in ("ERR_WRONG_FLANK", "ERR_SIDE_COORD_MISMATCH", "ERR_POOR_BRIDGE_FOLD")):
            cur_side = action.get("ncr_side") if action.get("ncr_side") in ("LE", "RE") else ("RE" if cur_side == "LE" else "LE")

    final_att = attempts_log[-1]
    return {
        "role_a_opinion": role_a_text,
        "role_b_rebuttal": role_b_text,
        "role_a_meta": {k: meta_a[k] for k in ("latency_sec", "prompt_tokens", "completion_tokens", "retries")},
        "role_b_meta": {k: meta_b[k] for k in ("latency_sec", "prompt_tokens", "completion_tokens", "retries")},
        "n_attempts": len(attempts_log),
        "attempts": attempts_log,
        "attempt0_verification": attempts_log[0]["verification"],
        "final_verification": final_att["verification"],
        "final_raw_output": final_att["raw_output"],
        "pvs": compute_pvs(item, final_att["verification"], final_att["raw_output"], vote_frac=1.0),
        "tpn_metrics": (final_att["step3_snapshot"] or {}).get("tpn_metrics"),
    }


def _to_trace_for_metrics(rec: dict[str, Any], mode: str) -> dict[str, Any]:
    """将落盘 JSONL 记录转换为 scripts/run_v5_benchmark.py:compute_v5_metrics 兼容格式。"""
    if mode in ("n1", "bon3", "bon5"):
        sub = rec[mode]
        att0 = {"attempt": 0, "raw_output": sub["raw_output"], "verification": sub["verification"]}
        return {
            "locus_id": rec["locus_id"],
            "elapsed_sec": rec.get("elapsed_single_n5_sec", 0.0) * (1 / 5 if mode == "n1" else (3 / 5 if mode == "bon3" else 1.0)),
            "n_attempts": 1,
            "attempts": [att0],
            "attempt0_verification": sub["verification"],
            "final_verification": sub["verification"],
            "final_raw_output": sub["raw_output"],
            "tpn_metrics": (sub.get("step3_snapshot") or {}).get("tpn_metrics"),
            "brain_used": "cloud_api",
        }
    deb = rec["debate"]
    return {
        "locus_id": rec["locus_id"],
        "elapsed_sec": rec.get("elapsed_debate_sec", 0.0),
        "n_attempts": deb["n_attempts"],
        "attempts": deb["attempts"],
        "attempt0_verification": deb["attempt0_verification"],
        "final_verification": deb["final_verification"],
        "final_raw_output": deb["final_raw_output"],
        "tpn_metrics": deb.get("tpn_metrics"),
        "brain_used": "cloud_api",
    }


def run_dataset_scaling(
    dataset_name: str,
    loci_order: list[str],
    evidence: dict[str, Any],
    seqs: dict[str, str],
    out_jsonl: Path,
    client: SafeDeepSeekClient,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    done_ids = load_done_ids(out_jsonl)
    target_ids = loci_order[:limit] if limit is not None else loci_order
    print(f"[Phase 1] Dataset={dataset_name} | target={len(target_ids)} | already_done={len(done_ids)} | out={out_jsonl}")

    for idx, lid in enumerate(target_ids, 1):
        if lid in done_ids:
            continue
        item = evidence[lid]
        seq = seqs[item["contig_id"]]
        t0 = time.perf_counter()
        samples, n1, bon3, bon5 = run_single_role_n5(client, item, seq, use_ppo=True, n_samples=5, temperature=0.6)
        t_n5 = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        debate = run_three_role_debate(client, item, seq, use_ppo=True, max_repair_rounds=2)
        t_deb = round(time.perf_counter() - t1, 3)

        rec = {
            "locus_id": lid,
            "dataset": dataset_name,
            "ir_gate_decision": item["step2"].get("ir_gate_decision"),
            "bayesian_recommended": item["bayesian_fusion"].get("recommended_route"),
            "elapsed_single_n5_sec": t_n5,
            "elapsed_debate_sec": t_deb,
            "n5_samples": samples,
            "n1": n1,
            "bon3": bon3,
            "bon5": bon5,
            "debate": debate,
            "client_stats_snapshot": client.stats(),
        }
        append_jsonl(out_jsonl, rec)
        done_ids.add(lid)

        p_n1 = (n1["verification"].get("parsed") or {}).get("assigned_route")
        p_b5 = (bon5["verification"].get("parsed") or {}).get("assigned_route")
        p_db = (debate["final_verification"].get("parsed") or {}).get("assigned_route")
        print(
            f"  [{idx}/{len(target_ids)}] {lid} | IR={rec['ir_gate_decision']} | "
            f"n1={p_n1}(pass={n1['verification']['passed']}) "
            f"bon5={p_b5}(pvs={bon5['pvs']:.2f}) "
            f"debate={p_db}(pass={debate['final_verification']['passed']}, att={debate['n_attempts']}) | "
            f"t={t_n5+t_deb:.1f}s | 429s={client.total_429}",
            flush=True,
        )

    rows = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 按 target_ids 顺序过滤去重（防止重复追加）
    by_id = {str(r["locus_id"]): r for r in rows}
    return [by_id[lid] for lid in target_ids if lid in by_id]


def summarize_gold_scaling(tsv_path: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.read_csv(tsv_path, sep="\t")
    sub_ids = {r["locus_id"] for r in records}
    df_sub = df[df["locus_id"].isin(sub_ids)].copy()
    out: dict[str, Any] = {}
    for mode in ("n1", "bon3", "bon5", "debate"):
        traces = [_to_trace_for_metrics(r, mode) for r in records]
        out[mode] = compute_v5_metrics(df_sub, traces)
    return out


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v6.0 Phase 1: BoN-5 & Multi-Agent Debate Scaling")
    parser.add_argument("--dataset", choices=["val60", "layer3", "layer3b", "both"], default="val60")
    parser.add_argument("--limit", type=int, default=None, help="仅前 N 条用于冒烟测试（严格仅在 val60 使用）")
    parser.add_argument("--min_interval", type=float, default=2.2)
    args = parser.parse_args()

    if args.limit is not None and args.dataset != "val60":
        raise ValueError("科研纪律拦截：--limit 冒烟测试仅允许在 val60 上执行，禁止在 Layer 3/3b 局部窥探！")

    models = load_v6_models()
    client = SafeDeepSeekClient(min_interval=args.min_interval, timeout=90.0, max_retries=6)

    if args.dataset == "val60":
        val_recs = load_val60_records_with_seq()
        # 优先选取含 1 IS110 + 1 IS1111 + 1 NEGATIVE 的均衡冒烟子集
        by_cls: dict[str, list[dict[str, Any]]] = {"IS110": [], "IS1111": [], "NEGATIVE": []}
        for r in val_recs:
            by_cls.setdefault(r["gt_subtype"], []).append(r)
        ordered: list[dict[str, Any]] = []
        for i in range(max(len(v) for v in by_cls.values())):
            for c in ("IS110", "IS1111", "NEGATIVE"):
                if i < len(by_cls[c]):
                    ordered.append(by_cls[c][i])
        sub_recs = ordered[: args.limit] if args.limit else ordered
        ev, seqs = precompute_v6_evidence_from_records(
            f"val60_n{len(sub_recs)}", sub_recs, models, run_minimap2=True
        )
        out_p = Path("results/v6_debate_val60_smoke.jsonl" if args.limit else "results/v6_debate_val60.jsonl")
        if args.limit and out_p.exists():
            out_p.unlink()
        rows = run_dataset_scaling(
            "val60", [r["locus_id"] for r in sub_recs], ev, seqs, out_p, client, limit=args.limit
        )
        gt_map = {r["locus_id"]: r["gt_subtype"] for r in sub_recs}
        print("\n=== VAL60 SMOKE VERIFICATION ===")
        for r in rows:
            lid = r["locus_id"]
            print(
                f"  {lid} (GT={gt_map[lid]}): "
                f"n1={(r['n1']['verification'].get('parsed') or {}).get('assigned_route')} "
                f"bon3={(r['bon3']['verification'].get('parsed') or {}).get('assigned_route')} "
                f"bon5={(r['bon5']['verification'].get('parsed') or {}).get('assigned_route')} "
                f"debate={(r['debate']['final_verification'].get('parsed') or {}).get('assigned_route')} "
                f"(pass={r['debate']['final_verification']['passed']}, att={r['debate']['n_attempts']})"
            )
        print("Client stats:", json.dumps(client.stats(), ensure_ascii=False))
        return

    summary_path = Path("results/v6_phase1_scaling_summary.json")
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"version": "v6.0_phase1"}
    )

    if args.dataset in ("layer3", "both"):
        tsv = Path("data/gold_standard/gold_standard_50.tsv")
        fa = Path("data/gold_standard/gold_standard_50.fa")
        df = pd.read_csv(tsv, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence("layer3_50", tsv, fa, models)
        recs = run_dataset_scaling(
            "layer3_50", [str(x) for x in df["locus_id"]], ev, seqs, Path("results/v6_debate_layer3.jsonl"), client
        )
        summary["layer3_50"] = summarize_gold_scaling(tsv, recs)

    if args.dataset in ("layer3b", "both"):
        tsv = Path("data/gold_standard/layer3b_prospective_30.tsv")
        fa = Path("data/gold_standard/layer3b_prospective_30.fa")
        df = pd.read_csv(tsv, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence("layer3b_30", tsv, fa, models)
        recs = run_dataset_scaling(
            "layer3b_30", [str(x) for x in df["locus_id"]], ev, seqs, Path("results/v6_debate_layer3b.jsonl"), client
        )
        summary["layer3b_30"] = summarize_gold_scaling(tsv, recs)

    summary["client_stats"] = client.stats()
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Phase 1 Test-Time Scaling summary -> {summary_path}")


if __name__ == "__main__":
    main()
