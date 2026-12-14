#!/usr/bin/env python3
"""
IS-RNA-Scout v7.4-Agent-7B 全量离线评测与 6/6 A/B 门控验收脚本（0% 云端 API）。

评测内容（全部隔离输出至 `results/v7_4_eval/`，严禁触碰冻结 v7.1 产物）：
1. Part A — 单轮紧凑反事实 + P2-1a 约束解码（L3 50 / L3b 30 / val_60 OOS 41）与 6/6 A/B 晋级门控；
2. Part B — 纯本地离线多轮 Guarded ReAct（0% API 自主调用 6 大生信工具 + 校验自修复，L3 / L3b / val_60）；
3. Part C — Stage 4 严格 OOS 真实物理重折二核苷酸洗牌对抗三方硬碰硬（100 原阳性 TPR vs 100 洗牌诱饵 FPR）：
   `v7.1 NoLLM` vs `v7.4-Agent-7B (Local)` vs `Cloud Guarded ReAct`!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_PY_BIN = str(Path(sys.executable).resolve().parent)
if _PY_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _PY_BIN + os.pathsep + os.environ.get("PATH", "")

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v5_benchmark import compute_v5_metrics
from scripts.v7_1.calibrate_v7_1_layer2 import (
    DEFAULT_OUT as DEFAULT_CALIBRATION_PATH,
    load_layer2_calibration_sets,
)
from scripts.v7_1.run_agentic_ablation import _to_eval_record, summarize_agentic_trajectories
from scripts.v7_1.run_v7_1_phase_a_and_gate import (
    build_v7_1_fusion,
    get_or_build_v7_1_profiles_for_dataset,
)
from scripts.v7_2.run_v7_2_upgrade import _compute_val60_metrics
from scripts.v7_3.run_v7_3_aligned_distill import COMPACT_SYSTEM_PROMPT_V7_3
from src.tools.verifier import extract_strict_json, verify_online
from src.v6_scaling.eval_v6_final import Local7BV6Runner, count_schema_errors
from src.v6_scaling.evidence_v6 import (
    compute_pvs,
    get_or_build_v6_gold_evidence,
    load_v6_models,
    load_val60_records_with_seq,
)
from src.v7_agent.compact_prompt_v7_2 import build_compact_user_msg_v7_2
from src.v7_agent.counterfactual_judge import (
    build_counterfactual_packet,
    materialize_counterfactual_action,
    select_best_nollm_v7_1_locus,
)
from src.v7_agent.guarded_react_agent import (
    GuardedReActExecutor,
    normalize_agent_decision,
    run_guarded_react_locus,
)
from src.v7_agent.multi_orf_evidence import build_v7_1_multi_orf_profiles
from src.v7_agent.react_cloud_agent import V7ToolExecutor, annotate_mechanistic_wetlab_design

DEFAULT_ADAPTER_DIR = ROOT / "models/deepseek_r1_7b_v7_4_agent/dpo_adapter"
EVAL_DIR = ROOT / "results/v7_4_eval"


def _infer_single_turn_cf(
    runner: Local7BV6Runner,
    locus_id: str,
    contig_id: str,
    seq: str,
    input_fasta: str,
    profiles: list[dict[str, Any]],
    models: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    packet, cand_lookup = build_counterfactual_packet(locus_id, contig_id, len(seq), profiles)
    msgs = [
        {"role": "system", "content": COMPACT_SYSTEM_PROMPT_V7_3},
        {"role": "user", "content": build_compact_user_msg_v7_2(packet)},
    ]
    raw_txt = runner.generate(
        msgs, max_new_tokens=900, use_constrained_decoding=True, max_think_tokens=280
    )
    parsed = extract_strict_json(raw_txt)
    orf_idx, _pvs_item, ver, _ = materialize_counterfactual_action(
        seq=seq,
        contig_id=contig_id,
        input_fasta=input_fasta,
        profiles=profiles,
        cand_lookup=cand_lookup,
        parsed=parsed,
        raw_output=raw_txt,
        cnn2d=models["cnn2d"],
        device=models["device"],
    )
    return {
        "locus_id": locus_id,
        "brain_used": "v7_4_agent_7b_single_cf",
        "orf_idx_used": orf_idx,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "final_verification": ver,
        "final_raw_output": raw_txt,
        "attempts": [{"verification": ver, "raw_output": raw_txt}],
    }


def _infer_offline_multiturn_react(
    runner: Local7BV6Runner,
    locus_id: str,
    dataset_tag: str,
    contig_id: str,
    seq: str,
    input_fasta: str,
    profiles: list[dict[str, Any]],
    models: dict[str, Any],
    max_turns: int = 4,
    use_compact_react: bool = False,
) -> dict[str, Any]:
    """纯离线 7B 多轮 Guarded ReAct（0% API 自主调用 6 大生信工具并校验自修复）。"""
    t0 = time.perf_counter()
    base_exec = V7ToolExecutor(
        locus_id=locus_id,
        contig_id=contig_id,
        seq=seq,
        input_fasta=input_fasta,
        orf_profiles=profiles,
        cnn2d=models["cnn2d"],
        device=models["device"],
    )

    def wetlab_fn(orf_idx: int, side: str, rs: int, re_: int) -> dict[str, Any]:
        prof = base_exec._get_profile(orf_idx)
        pool = list(prof["le_candidates"]) + list(prof["re_candidates"]) + list(base_exec.dynamic_candidates)
        cand = next((c for c in pool if c.get("rna_start") == rs and c.get("rna_end") == re_), None)
        return annotate_mechanistic_wetlab_design(seq, prof["orf"], cand)

    ex = GuardedReActExecutor(base_executor=base_exec, wetlab_annotator=wetlab_fn)

    def ver_fn(orf_idx: int, parsed: dict[str, Any]) -> dict[str, Any]:
        norm = normalize_agent_decision(parsed, base_exec, orf_idx)
        _pi, st = base_exec.build_verifier_item_and_state(orf_idx, norm)
        return verify_online(st, json.dumps(norm, ensure_ascii=False))

    def pvs_fn(orf_idx: int, parsed: dict[str, Any], ver: dict[str, Any]) -> float:
        norm = normalize_agent_decision(parsed, base_exec, orf_idx)
        pi, _st = base_exec.build_verifier_item_and_state(orf_idx, norm)
        return float(
            compute_pvs(pi, ver, json.dumps(norm, ensure_ascii=False), vote_frac=1.0, balanced_neg_scale=True)
        )

    nl_idx, nl_ans, nl_cand = select_best_nollm_v7_1_locus(profiles, contig_id)
    nl_state = {
        "input_fasta": input_fasta,
        "contig_seqs": {contig_id: seq},
        "step1_protein": profiles[nl_idx]["step1"],
        "step2_dna_boundary": profiles[nl_idx]["step2"],
        "step3_rna_boundary": nl_cand if nl_cand is not None else {"status": "not_applicable_negative"},
    }
    nl_ver = verify_online(nl_state, json.dumps(nl_ans, ensure_ascii=False))

    def local_llm_call(msgs: list[dict[str, str]]) -> str:
        if use_compact_react:
            from src.v7_agent.compact_react_v7_4 import compact_react_messages

            clean_msgs = compact_react_messages(msgs)
        else:
            from scripts.run_v7_4_staged_daemon import _compact_obs_for_context

            clean_msgs = []
            for m in msgs:
                if m.get("role") == "user" and '"tool_observation"' in str(m.get("content", "")):
                    try:
                        obj = json.loads(m["content"])
                        obj["tool_observation"] = _compact_obs_for_context(obj["tool_observation"])
                        clean_msgs.append({"role": "user", "content": json.dumps(obj, ensure_ascii=False)})
                        continue
                    except Exception:
                        pass
                clean_msgs.append(m)
        # 多轮模式下不强行锁定 ```json```，允许模型自主输出 ```tool_call``` 或 ```json```
        return runner.generate(clean_msgs, max_new_tokens=900, use_constrained_decoding=False)

    res = run_guarded_react_locus(
        locus_id=locus_id,
        assembly=dataset_tag,
        primary_aa_seq="",
        executor=ex,
        llm_call=local_llm_call,
        verifier_fn=ver_fn,
        pvs_fn=pvs_fn,
        memory=None,
        initial_nollm_ver=nl_ver,
        max_turns=max_turns,
        require_tool_before_abstain=True,
    )
    res["dataset"] = dataset_tag
    res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return res


def evaluate_stage4_three_way(
    runner: Local7BV6Runner,
    models: dict[str, Any],
    eval_dir: Path = EVAL_DIR,
) -> dict[str, Any]:
    """三方硬碰硬评测 Stage 4 真实物理重折 200 例（100 OOS 原阳性 TPR vs 100 洗牌诱饵 FPR）。"""
    m_path = ROOT / "results/v7_4_daemon/manifests/stage4_redteam_manifest.jsonl"
    p_path = ROOT / "results/v7_4_daemon/stage4_real_refold_profiles.json"
    if not m_path.exists() or not p_path.exists():
        return {"status": "skipped_missing_stage4_manifest"}

    manifest = [json.loads(l) for l in m_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    prof_cache = json.loads(p_path.read_text(encoding="utf-8"))

    def _agg(preds: list[dict[str, Any]]) -> dict[str, Any]:
        orig = [x for x in preds if x["decoy_type"] == "original_positive"]
        dec = [x for x in preds if x["decoy_type"] == "dinucleotide_shuffled_flank"]
        orig_tp = sum(1 for x in orig if x["pred_route"] == x["expected_route"] and x["verifier_passed"])
        orig_pos = sum(1 for x in orig if x["pred_route"] in ("IS110", "IS1111"))
        dec_fp = sum(1 for x in dec if x["pred_route"] in ("IS110", "IS1111"))
        return {
            "orig_n": len(orig),
            "orig_tpr_exact": round(orig_tp / max(1, len(orig)), 4),
            "orig_positive_call_rate": round(orig_pos / max(1, len(orig)), 4),
            "decoy_n": len(dec),
            "decoy_fpr": round(dec_fp / max(1, len(dec)), 4),
            "decoy_rejection_rate": round(1.0 - dec_fp / max(1, len(dec)), 4),
            "selectivity_gap_tpr_minus_fpr": round((orig_pos / max(1, len(orig))) - (dec_fp / max(1, len(dec))), 4),
        }

    nollm_preds, local7b_preds = [], []
    for row in manifest:
        lid = str(row["locus_id"])
        item = prof_cache[lid]
        profs = item["profiles"]
        seq = item["seq"]
        fa_p = item["input_fasta"]
        exp_rt = str(row["expected_route"]).upper()
        dtype = str(row["decoy_type"])

        # 1) v7.1 NoLLM
        nl_idx, nl_ans, nl_cand = select_best_nollm_v7_1_locus(profs, lid)
        nl_state = {
            "input_fasta": fa_p,
            "contig_seqs": {lid: seq},
            "step1_protein": profs[nl_idx]["step1"],
            "step2_dna_boundary": profs[nl_idx]["step2"],
            "step3_rna_boundary": nl_cand if nl_cand is not None else {"status": "not_applicable_negative"},
        }
        nl_ver = verify_online(nl_state, json.dumps(nl_ans, ensure_ascii=False))
        nl_p = nl_ver.get("parsed") or {}
        nl_rt = str(nl_p.get("assigned_route", "NEGATIVE")).upper() if nl_p.get("is_valid_is") else "NEGATIVE"
        nollm_preds.append({"locus_id": lid, "decoy_type": dtype, "expected_route": exp_rt, "pred_route": nl_rt, "verifier_passed": bool(nl_ver.get("passed"))})

        # 2) v7.4-Agent-7B (Local 0% API)
        loc_rec = _infer_single_turn_cf(runner, lid, lid, seq, fa_p, profs, models)
        lv = loc_rec["final_verification"]
        lp = lv.get("parsed") or {}
        loc_rt = str(lp.get("assigned_route", "NEGATIVE")).upper() if lp.get("is_valid_is") else "NEGATIVE"
        local7b_preds.append({"locus_id": lid, "decoy_type": dtype, "expected_route": exp_rt, "pred_route": loc_rt, "verifier_passed": bool(lv.get("passed"))})

    out: dict[str, Any] = {
        "v7_1_nollm": _agg(nollm_preds),
        "v7_4_agent_7b_local": _agg(local7b_preds),
    }

    cloud_s4_sum = ROOT / "results/v7_4_daemon/exports/v7_4_stage4_redteam_summary.json"
    if cloud_s4_sum.exists():
        out["cloud_guarded_react"] = json.loads(cloud_s4_sum.read_text(encoding="utf-8"))

    (eval_dir / "v7_4_stage4_three_way.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("[v7.4 Stage 4 3-Way Adversarial]", json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate v7.4-Agent-7B (Single-Turn CF + Offline Multi-Turn ReAct + Stage 4)")
    ap.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    ap.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    ap.add_argument("--use-compact-react", action="store_true")
    ap.add_argument("--skip-multiturn", action="store_true")
    ap.add_argument("--skip-stage4", action="store_true")
    args = ap.parse_args()

    eval_dir = args.eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    models = load_v6_models()
    fusion = build_v7_1_fusion(models["fusion"].empirical_tables, DEFAULT_CALIBRATION_PATH)
    runner = Local7BV6Runner(str(args.adapter_dir))

    bench: dict[str, Any] = {
        "version": "v7.4.1_agent_7b_compact_dual_capability" if args.use_compact_react else "v7.4_agent_7b_dual_capability",
        "adapter_dir": str(args.adapter_dir),
        "use_compact_react": bool(args.use_compact_react),
        "single_turn_cf": {},
        "offline_multiturn_react": {},
    }

    # --- L3 (50) & L3b (30) ---
    for ds_tag, tsv_rel, fa_rel, cache_rel in [
        ("layer3_50", "data/gold_standard/gold_standard_50.tsv", "data/gold_standard/gold_standard_50.fa", "results/v7_1_eval/v7_1_profiles_layer3_50.json"),
        ("layer3b_30", "data/gold_standard/layer3b_prospective_30.tsv", "data/gold_standard/layer3b_prospective_30.fa", "results/v7_1_eval/v7_1_profiles_layer3b_30.json"),
    ]:
        df = pd.read_csv(ROOT / tsv_rel, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence(ds_tag, ROOT / tsv_rel, ROOT / fa_rel, models)
        profs_by_lid = get_or_build_v7_1_profiles_for_dataset(ds_tag, df, ev, seqs, models, fusion, ROOT / cache_rel)

        # Part A: Single-Turn CF + Constrained Decoding
        cf_recs = []
        t0 = time.perf_counter()
        for _, row in df.iterrows():
            lid = str(row["locus_id"])
            it = ev[lid]
            cf_recs.append(_infer_single_turn_cf(runner, lid, it["contig_id"], seqs[it["contig_id"]], it["input_fasta"], profs_by_lid[lid], models))
        (eval_dir / f"v7_4_single_cf_{ds_tag}.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in cf_recs) + "\n", encoding="utf-8"
        )
        m_cf = compute_v5_metrics(df, cf_recs)
        m_cf["schema_error_counts"] = count_schema_errors(cf_recs)
        m_cf["total_elapsed_sec"] = round(time.perf_counter() - t0, 1)
        bench["single_turn_cf"][ds_tag] = m_cf
        print(
            f"[v7.4 Single-CF {ds_tag}] F1={m_cf['macro_f1_3class']:.4f} IoU={m_cf['mean_iou']:.4f} "
            f"FPR={m_cf['hard_neg_fpr']:.4f} JSON={m_cf['valid_json_rate']:.4f} Halluc={m_cf['conditional_numeric_hallucination_rate']:.4f}",
            flush=True,
        )

        # Part B: Offline Multi-Turn Guarded ReAct (0% API)
        if not args.skip_multiturn:
            mt_raw_recs = []
            t1 = time.perf_counter()
            for _, row in df.iterrows():
                lid = str(row["locus_id"])
                it = ev[lid]
                mt_raw_recs.append(
                    _infer_offline_multiturn_react(
                        runner, lid, ds_tag, it["contig_id"], seqs[it["contig_id"]], it["input_fasta"], profs_by_lid[lid], models,
                        max_turns=4, use_compact_react=args.use_compact_react,
                    )
                )
            (eval_dir / f"v7_4_offline_react_{ds_tag}.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in mt_raw_recs) + "\n", encoding="utf-8"
            )
            mt_eval_recs = [_to_eval_record(r["locus_id"], r) for r in mt_raw_recs]
            m_mt = compute_v5_metrics(df, mt_eval_recs)
            kpi_mt = summarize_agentic_trajectories(mt_raw_recs)
            bench["offline_multiturn_react"][ds_tag] = {
                "metrics": m_mt,
                "trajectory_kpi": kpi_mt,
                "total_elapsed_sec": round(time.perf_counter() - t1, 1),
            }
            print(
                f"[v7.4 Offline-ReAct {ds_tag}] F1={m_mt['macro_f1_3class']:.4f} IoU={m_mt['mean_iou']:.4f} "
                f"FPR={m_mt['hard_neg_fpr']:.4f} tools={kpi_mt.get('tool_use_breakdown')} repaired={kpi_mt.get('self_repaired_count')}",
                flush=True,
            )

    # --- val_60 严格 OOS (41) ---
    val60_items, _, _ = load_layer2_calibration_sets(exclude_cnn2d_train=True)
    val_recs = load_val60_records_with_seq()
    rec_by_id = {str(r["locus_id"]): r for r in val_recs}
    v60_cache_p = ROOT / "results/v7_2_eval/val60_oos41_profiles.json"
    cached_v60 = json.loads(v60_cache_p.read_text(encoding="utf-8")) if v60_cache_p.exists() else {}
    v60_fa_dir = eval_dir / "val60_fa"
    v60_fa_dir.mkdir(parents=True, exist_ok=True)
    gt_rows, cf60_recs, mt60_raw = [], [], []
    for lid, gt_cls, item in val60_items:
        rec = rec_by_id[lid]
        cid = str(item.get("contig_id") or rec.get("contig_id") or lid)
        seq = str(rec["seq"]).upper()
        fa_p = Path(str(item.get("input_fasta") or ""))
        if not fa_p.exists():
            fa_p = v60_fa_dir / f"{lid}.fa"
            if not fa_p.exists():
                fa_p.write_text(f">{cid}\n{seq}\n", encoding="utf-8")
        profs = cached_v60[lid] if lid in cached_v60 else build_v7_1_multi_orf_profiles(
            item=item, seq=seq, cnn1d=models["cnn1d"], cnn2d=models["cnn2d"],
            ppo=models["ppo"], fusion=fusion, device=models["device"], max_orfs=3,
        )
        gt_side = str(rec.get("gt_side") or ("LE" if gt_cls == "IS110" else ("RE" if gt_cls == "IS1111" else ""))).upper()
        gt_rows.append({"locus_id": lid, "gt_subtype": gt_cls, "gt_side": gt_side})
        cf60_recs.append(_infer_single_turn_cf(runner, lid, cid, seq, str(fa_p), profs, models))
        if not args.skip_multiturn:
            mt60_raw.append(
                _infer_offline_multiturn_react(
                    runner, lid, "val60_oos41", cid, seq, str(fa_p), profs, models,
                    max_turns=4, use_compact_react=args.use_compact_react,
                )
            )

    (eval_dir / "v7_4_single_cf_val60_oos41.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in cf60_recs) + "\n", encoding="utf-8"
    )
    m60_cf = _compute_val60_metrics(gt_rows, cf60_recs, n_boot=2000)
    bench["single_turn_cf"]["val60_strict_oos_41"] = m60_cf
    print(f"[v7.4 Single-CF val60 OOS 41] F1={m60_cf['macro_f1_3class']:.4f} FPR={m60_cf['hard_neg_fpr']:.4f}", flush=True)

    if not args.skip_multiturn:
        (eval_dir / "v7_4_offline_react_val60_oos41.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in mt60_raw) + "\n", encoding="utf-8"
        )
        mt60_eval = [_to_eval_record(r["locus_id"], r) for r in mt60_raw]
        m60_mt = _compute_val60_metrics(gt_rows, mt60_eval, n_boot=2000)
        kpi60_mt = summarize_agentic_trajectories(mt60_raw)
        bench["offline_multiturn_react"]["val60_strict_oos_41"] = {
            "metrics": m60_mt,
            "trajectory_kpi": kpi60_mt,
        }
        print(
            f"[v7.4 Offline-ReAct val60 OOS 41] F1={m60_mt['macro_f1_3class']:.4f} FPR={m60_mt['hard_neg_fpr']:.4f} tools={kpi60_mt.get('tool_use_breakdown')}",
            flush=True,
        )

    # --- 6/6 A/B 门控验收（对比冻结 v7.1 Local 7B） ---
    v71_phb = json.loads((ROOT / "results/v7_1_eval/v7_1_phase_b_summary.json").read_text(encoding="utf-8"))
    v71_l3 = v71_phb["datasets"]["layer3_50"]["v7_1_local_7b"]
    v71_l3b = v71_phb["datasets"]["layer3b_30"]["v7_1_local_7b"]
    l3_m = bench["single_turn_cf"]["layer3_50"]
    l3b_m = bench["single_turn_cf"]["layer3b_30"]
    checks = {
        "l3_f1_ge_v71": l3_m["macro_f1_3class"] >= v71_l3["macro_f1_3class"] - 0.01,
        "l3b_f1_gt_v71": l3b_m["macro_f1_3class"] > v71_l3b["macro_f1_3class"],
        "l3b_iou_ge_v71": l3b_m["mean_iou"] >= v71_l3b["mean_iou"],
        "zero_fpr_all": l3_m["hard_neg_fpr"] == 0.0 and l3b_m["hard_neg_fpr"] == 0.0 and m60_cf["hard_neg_fpr"] == 0.0,
        "zero_halluc_all": (
            l3_m["conditional_numeric_hallucination_rate"] == 0.0
            and l3b_m["conditional_numeric_hallucination_rate"] == 0.0
            and m60_cf["conditional_numeric_hallucination_rate"] == 0.0
        ),
        "val60_oos_strong": m60_cf["macro_f1_3class"] >= 0.80,
    }
    bench["ab_gate_vs_v7_1_local_7b"] = {
        "checks": checks,
        "passed_count": f"{sum(checks.values())}/{len(checks)}",
        "decision": "PROMOTE_V7_4_AGENT_7B" if all(checks.values()) else "KEEP_V7_1_FROZEN_MAINLINE",
        "v7_1_ref": {
            "l3_f1": v71_l3["macro_f1_3class"],
            "l3_iou": v71_l3["mean_iou"],
            "l3b_f1": v71_l3b["macro_f1_3class"],
            "l3b_iou": v71_l3b["mean_iou"],
        },
    }

    # --- Part C: Stage 4 真实物理重折对抗三方评测 ---
    if not args.skip_stage4:
        bench["stage4_real_refold_adversarial"] = evaluate_stage4_three_way(runner, models, eval_dir=eval_dir)

    out_path = eval_dir / "v7_4_full_benchmark_summary.json"
    out_path.write_text(json.dumps(bench, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[v7.4 A/B GATE]", json.dumps(bench["ab_gate_vs_v7_1_local_7b"], ensure_ascii=False, indent=2), flush=True)
    runner.close()


if __name__ == "__main__":
    main()
