"""
IS-RNA-Scout v7.1 任务三（Phase A + 门控）：
在 Dev / Diagnostic 集（Layer 3 n=50 与 Layer 3b n=30）上对比评测以下 4 组配置并执行自动质量门控：
  1) v7_0_no_llm             （v7.0 零 API 启发式基线，作为严格参照）
  2) v7_1_nollm              （多拷贝 ORF + 确定性边界束搜索 + Layer 2 重标定，0% API）
  3) v7_1_selective_cf_bon3  （仅高熵/JS 冲突/多拷贝/校验失败升级全袋反事实 PVS-BoN-3）
  4) v7_1_full_cf_bon3       （100% 全量全袋反事实 PVS-BoN-3，测算不计成本天花板）

科研红线：所有输出显式标注 `eval_split_status: "Dev / Diagnostic"`，严禁任何单样本特判规则。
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
from src.tools.verifier import verify_online
from src.v6_scaling.evidence_v6 import (
    get_or_build_v6_gold_evidence,
    load_v6_models,
    pick_best_window_v6,
)
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl, load_done_ids
from src.v7_agent.counterfactual_judge import run_v7_1_locus
from src.v7_agent.multi_orf_evidence import (
    DEFAULT_CALIBRATION_PATH,
    build_v7_1_fusion,
    build_v7_1_multi_orf_profiles,
)
from src.v7_agent.react_cloud_agent import build_v7_fusion

OUT_DIR = ROOT / "results/v7_1_eval"
DEFAULT_SUMMARY = OUT_DIR / "v7_1_benchmark_summary.json"


def run_v7_0_no_llm_baseline(
    dataset_tag: str,
    df: pd.DataFrame,
    ev: dict[str, Any],
    seqs: dict[str, str],
    emp_tables: dict[str, Any],
    out_jsonl: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """复现 v7.0 零 API 基线（单 best_orf + v7.0 启发式缩放 + pick_best_window_v6）作为严格参照。"""
    v70_fusion = build_v7_fusion(emp_tables)
    recs: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        lid = str(row["locus_id"])
        it = json.loads(json.dumps(ev[lid]))
        s1, s2 = it["step1"], it["step2"]
        le_c, re_c = it.get("le_candidates") or [], it.get("re_candidates") or []
        best_le = max(le_c, key=lambda c: float((c.get("cnn2d_probs") or {}).get("IS110_FOLD", 0.0)) + (1.0 - float((c.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0)))) if le_c else None
        best_re = max(re_c, key=lambda c: float((c.get("cnn2d_probs") or {}).get("IS1111_FOLD", 0.0)) + (1.0 - float((c.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0)))) if re_c else None
        best_c2d = None
        if best_le and best_re:
            lq = float(best_le["cnn2d_probs"].get("IS110_FOLD", 0.0)) + (1.0 - float(best_le["cnn2d_probs"].get("FAKE_HAIRPIN", 1.0)))
            rq = float(best_re["cnn2d_probs"].get("IS1111_FOLD", 0.0)) + (1.0 - float(best_re["cnn2d_probs"].get("FAKE_HAIRPIN", 1.0)))
            best_c2d = best_le["cnn2d_probs"] if lq >= rq else best_re["cnn2d_probs"]
        elif best_le or best_re:
            best_c2d = (best_le or best_re)["cnn2d_probs"]

        bayes = v70_fusion.fuse(
            esm2_probs=s1.get("esm2_probs") or {"OTHER_OR_NEG": 0.98, "IS110": 0.01, "IS1111": 0.01},
            ir_info=s2.get("subterminal_ir"),
            le_len=s2.get("le_len"),
            re_len=s2.get("re_len"),
            cnn2d_probs=best_c2d if s1.get("top_hmm_hits") else None,
            has_pfam_hit=bool(s1.get("top_hmm_hits")),
            protein_pident=s1.get("max_protein_pident"),
        )
        it["bayesian_fusion"] = bayes
        route = bayes["recommended_route"]
        seq = seqs[it["contig_id"]]
        if route == "NEGATIVE" or not s1.get("top_hmm_hits"):
            s3 = {"status": "not_applicable_negative"}
            raw = json.dumps({"is_valid_is": False, "assigned_route": "NEGATIVE", "contig_id": it["contig_id"], "strand": None, "ncr_side": None, "rna_start": None, "rna_end": None, "rna_len": None}, ensure_ascii=False)
        else:
            side = "RE" if route == "IS1111" else "LE"
            s3 = pick_best_window_v6(it, side, use_ppo=True)
            if s3.get("status") == "not_applicable_negative":
                raw = json.dumps({"is_valid_is": False, "assigned_route": "NEGATIVE"}, ensure_ascii=False)
            else:
                raw = json.dumps({
                    "is_valid_is": True,
                    "assigned_route": route,
                    "contig_id": s3["contig_id"],
                    "strand": s3["strand"],
                    "ncr_side": s3["ncr_side"],
                    "rna_start": int(s3["rna_start"]),
                    "rna_end": int(s3["rna_end"]),
                    "rna_len": int(s3["rna_len"]),
                }, ensure_ascii=False)
        state = {"input_fasta": it["input_fasta"], "contig_seqs": {it["contig_id"]: seq}, "step1_protein": s1, "step2_dna_boundary": s2, "step3_rna_boundary": s3}
        ver = verify_online(state, raw)
        recs.append({
            "locus_id": lid,
            "dataset": dataset_tag,
            "brain_used": "no_llm",
            "elapsed_sec": 0.0,
            "n_attempts": 1,
            "final_verification": ver,
            "attempts": [{"attempt": 0, "raw_output": raw, "verification": ver}],
            "tpn_metrics": s3.get("tpn_metrics") if isinstance(s3, dict) else None,
            "api_usage": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_sec": 0.0},
        })

    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    return recs, compute_v5_metrics(df, recs)


def get_or_build_v7_1_profiles_for_dataset(
    dataset_tag: str,
    df: pd.DataFrame,
    ev: dict[str, Any],
    seqs: dict[str, str],
    models: dict[str, Any],
    fusion: Any,
    cache_path: Path,
) -> dict[str, list[dict[str, Any]]]:
    """预计算或加载全量多拷贝 ORF + 确定性束搜索候选袋，确保 3 组 v7.1 实验输入完全一致。"""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(str(r["locus_id"]) in cached for _, r in df.iterrows()):
            print(f"[v7.1 Profiles] Loaded cached {cache_path} ({len(cached)} loci)", flush=True)
            return cached

    print(f"[v7.1 Profiles] Computing Multi-ORF + Boundary Beam Search profiles for {dataset_tag} ({len(df)} loci)...", flush=True)
    t0 = time.perf_counter()
    profiles_by_lid: dict[str, list[dict[str, Any]]] = {}
    for idx, row in enumerate(df.to_dict(orient="records"), 1):
        lid = str(row["locus_id"])
        it = ev[lid]
        seq = seqs[it["contig_id"]]
        profs = build_v7_1_multi_orf_profiles(
            item=it,
            seq=seq,
            cnn1d=models["cnn1d"],
            cnn2d=models["cnn2d"],
            ppo=models["ppo"],
            fusion=fusion,
            device=models["device"],
            max_orfs=3,
        )
        profiles_by_lid[lid] = profs
        if idx % 10 == 0 or idx == len(df):
            n_multi = sum(1 for p in profiles_by_lid.values() if len(p) > 1)
            print(f"  [{idx}/{len(df)}] multi_orf_detected={n_multi} ({time.perf_counter() - t0:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(profiles_by_lid, ensure_ascii=False), encoding="utf-8")
    return profiles_by_lid


def run_v7_1_config(
    config_name: str,
    dataset_tag: str,
    df: pd.DataFrame,
    ev: dict[str, Any],
    seqs: dict[str, str],
    profiles_by_lid: dict[str, list[dict[str, Any]]],
    models: dict[str, Any],
    client: SafeDeepSeekClient | None,
    cloud_mode: str,
    out_jsonl: Path,
    n_bon: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    done_ids = load_done_ids(out_jsonl)
    rows = df.to_dict(orient="records")
    print(f"\n=== [{dataset_tag}] {config_name} (mode={cloud_mode}, targets={len(rows)}, done={len(done_ids)}) ===", flush=True)

    for idx, row in enumerate(rows, 1):
        lid = str(row["locus_id"])
        if lid in done_ids:
            continue
        it = ev[lid]
        cid = it["contig_id"]
        seq = seqs[cid]
        profs = profiles_by_lid[lid]

        t0 = time.perf_counter()
        res = run_v7_1_locus(
            locus_id=lid,
            contig_id=cid,
            seq=seq,
            input_fasta=it["input_fasta"],
            profiles=profs,
            cnn2d=models["cnn2d"],
            device=models["device"],
            client=client if cloud_mode != "none" else None,
            cloud_mode=cloud_mode,
            n_bon=n_bon,
        )
        res["dataset"] = dataset_tag
        res["config"] = config_name
        res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        res["n_attempts"] = 1
        append_jsonl(out_jsonl, res)

        parsed = res["final_verification"].get("parsed") or {}
        if cloud_mode != "none" or idx % 10 == 0 or idx == len(rows):
            print(
                f"  [{idx}/{len(rows)}] {lid}: brain={res['brain_used']} "
                f"pred={parsed.get('assigned_route')}({parsed.get('ncr_side')}) "
                f"[{parsed.get('rna_start')},{parsed.get('rna_end')}) "
                f"orf={res['orf_idx_used']}/{len(profs)} api_calls={res['api_usage']['calls']} "
                f"pass={res['final_verification'].get('passed')}",
                flush=True,
            )

    recs = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    order_ids = {str(r["locus_id"]) for r in rows}
    recs = [r for r in recs if str(r["locus_id"]) in order_ids]
    metrics = compute_v5_metrics(df, recs)
    metrics["total_http_api_calls"] = sum(int((r.get("api_usage") or {}).get("calls", 0)) for r in recs)
    metrics["total_prompt_tokens"] = sum(int((r.get("api_usage") or {}).get("prompt_tokens", 0)) for r in recs)
    metrics["total_completion_tokens"] = sum(int((r.get("api_usage") or {}).get("completion_tokens", 0)) for r in recs)
    return recs, metrics


def _compact_table_row(m: dict[str, Any]) -> dict[str, Any]:
    pf = m.get("per_class_f1") or {}
    return {
        "macro_f1": m.get("macro_f1_3class"),
        "macro_f1_ci95": m.get("macro_f1_ci95"),
        "is110_f1": pf.get("IS110"),
        "is1111_f1": pf.get("IS1111"),
        "negative_f1": pf.get("NEGATIVE"),
        "hard_neg_fpr": m.get("hard_neg_fpr"),
        "mean_iou": m.get("mean_iou"),
        "mean_iou_ci95": m.get("mean_iou_ci95"),
        "median_iou": m.get("median_iou"),
        "median_ae_5p_bp": m.get("median_ae_5p_bp"),
        "median_ae_3p_bp": m.get("median_ae_3p_bp"),
        "cloud_api_call_ratio": m.get("cloud_api_call_ratio"),
        "total_http_api_calls": m.get("total_http_api_calls", 0),
        "conditional_numeric_hallucination_rate": m.get("conditional_numeric_hallucination_rate"),
        "valid_json_rate": m.get("valid_json_rate"),
    }


def evaluate_phase_a_gate(summary: dict[str, Any]) -> dict[str, Any]:
    """硬性教师质量门控：直接校验蒸馏教师 Full-CF-BoN3 在 L3 & L3b 上的绝对质量阈值。"""
    l3 = summary["datasets"]["layer3_50"]["configs"]
    l3b = summary["datasets"]["layer3b_30"]["configs"]

    full3 = l3["v7_1_full_cf_bon3"]
    full3b = l3b["v7_1_full_cf_bon3"]

    checks = {
        "l3_full_macro_f1_ge_0_88": float(full3["macro_f1"]) >= 0.88,
        "l3_full_mean_iou_ge_0_64": float(full3["mean_iou"]) >= 0.64,
        "l3_full_fpr_eq_0": float(full3["hard_neg_fpr"]) == 0.0,
        "l3b_full_macro_f1_ge_0_90": float(full3b["macro_f1"]) >= 0.90,
        "l3b_full_mean_iou_ge_0_66": float(full3b["mean_iou"]) >= 0.66,
        "l3b_full_fpr_eq_0": float(full3b["hard_neg_fpr"]) == 0.0,
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "decision": "PASS_AUTO_PROCEED_PHASE_B" if passed else "FAIL_STOP_BEFORE_PHASE_B",
    }


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v7.1 Phase A Multi-ORF + Counterfactual Ablation & Gate")
    parser.add_argument("--calib_json", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--min_interval", type=float, default=0.5)
    parser.add_argument("--n_bon", type=int, default=3)
    parser.add_argument("--enforce_gate", action="store_true", help="若门控未通过则以非零退出码终止后续流程")
    parser.add_argument("--out", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    if not args.calib_json.exists():
        raise FileNotFoundError(f"必须先执行 Layer 2 校准生成 {args.calib_json}，严禁未经纯上游锁定直接跑 L3/L3b！")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = load_v6_models()
    emp_tables = json.loads((ROOT / "models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    fusion = build_v7_1_fusion(emp_tables=emp_tables, calib_path=args.calib_json)
    client = SafeDeepSeekClient(min_interval=args.min_interval, timeout=90.0, max_retries=6)

    datasets = [
        ("layer3_50", ROOT / "data/gold_standard/gold_standard_50.tsv", ROOT / "data/gold_standard/gold_standard_50.fa"),
        ("layer3b_30", ROOT / "data/gold_standard/layer3b_prospective_30.tsv", ROOT / "data/gold_standard/layer3b_prospective_30.fa"),
    ]

    summary: dict[str, Any] = {
        "version": "v7.1_phase_a_ablation",
        "eval_split_status": "Dev / Diagnostic (Layer 3 n=50 & Layer 3b n=30; hyperparameters calibrated strictly on Layer 2/val_60)",
        "calibration_provenance_file": str(args.calib_json),
        "locked_params": json.loads(args.calib_json.read_text(encoding="utf-8"))["locked_params"],
        "datasets": {},
    }

    for tag, tsv_p, fa_p in datasets:
        df = pd.read_csv(tsv_p, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence(tag, tsv_p, fa_p, models)

        _, m_v70 = run_v7_0_no_llm_baseline(tag, df, ev, seqs, emp_tables, OUT_DIR / f"v7_0_no_llm_{tag}.jsonl")
        profiles_by_lid = get_or_build_v7_1_profiles_for_dataset(
            tag, df, ev, seqs, models, fusion, OUT_DIR / f"v7_1_profiles_{tag}.json"
        )

        _, m_nollm = run_v7_1_config(
            "v7_1_nollm", tag, df, ev, seqs, profiles_by_lid, models,
            client=None, cloud_mode="none", out_jsonl=OUT_DIR / f"v7_1_nollm_{tag}.jsonl", n_bon=1,
        )
        _, m_sel = run_v7_1_config(
            "v7_1_selective_cf_bon3", tag, df, ev, seqs, profiles_by_lid, models,
            client=client, cloud_mode="selective", out_jsonl=OUT_DIR / f"v7_1_selective_cf_bon3_{tag}.jsonl", n_bon=args.n_bon,
        )
        _, m_full = run_v7_1_config(
            "v7_1_full_cf_bon3", tag, df, ev, seqs, profiles_by_lid, models,
            client=client, cloud_mode="all", out_jsonl=OUT_DIR / f"v7_1_full_cf_bon3_{tag}.jsonl", n_bon=args.n_bon,
        )

        summary["datasets"][tag] = {
            "eval_split_status": "Dev / Diagnostic",
            "n_total": int(len(df)),
            "configs": {
                "v7_0_no_llm": _compact_table_row(m_v70),
                "v7_1_nollm": _compact_table_row(m_nollm),
                "v7_1_selective_cf_bon3": _compact_table_row(m_sel),
                "v7_1_full_cf_bon3": _compact_table_row(m_full),
            },
            "full_metrics": {
                "v7_0_no_llm": {k: v for k, v in m_v70.items() if k != "per_locus_positive_boundary"},
                "v7_1_nollm": {k: v for k, v in m_nollm.items() if k != "per_locus_positive_boundary"},
                "v7_1_selective_cf_bon3": {k: v for k, v in m_sel.items() if k != "per_locus_positive_boundary"},
                "v7_1_full_cf_bon3": {k: v for k, v in m_full.items() if k != "per_locus_positive_boundary"},
            },
        }

    summary["gate_result"] = evaluate_phase_a_gate(summary)
    summary["client_stats"] = client.stats()
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"[v7.1 Phase A COMPLETE] -> {args.out}")
    print("Gate result:", json.dumps(summary["gate_result"], indent=2, ensure_ascii=False))
    for tag in ("layer3_50", "layer3b_30"):
        print(f"\n--- {tag} (Dev / Diagnostic) ---")
        for cname, row in summary["datasets"][tag]["configs"].items():
            print(
                f"  {cname:24s} | MacroF1={row['macro_f1']:.4f} | IS110={row['is110_f1']:.4f} | "
                f"IS1111={row['is1111_f1']:.4f} | FPR={row['hard_neg_fpr']:.4f} | "
                f"MeanIoU={row['mean_iou']:.4f} | Med5p/3p={row['median_ae_5p_bp']}/{row['median_ae_3p_bp']} | "
                f"API={row['cloud_api_call_ratio']:.2%} ({row['total_http_api_calls']} calls)"
            )

    if args.enforce_gate and not summary["gate_result"]["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
