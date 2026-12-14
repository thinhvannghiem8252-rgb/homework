"""
IS-RNA-Scout v7.0 Track A: 不受 API 限制的多轮 ReAct + 反事实对比智能体双盲测评测
在冻结的 Layer 3 (n=50) 与 Layer 3b (n=30) 上执行，输出逐位点轨迹 JSONL 与汇总指标 JSON。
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

from scripts.eval_metrics_v5 import bootstrap_ci
from scripts.run_v5_benchmark import compute_v5_metrics
from src.v6_scaling.evidence_v6 import get_or_build_v6_gold_evidence, load_v6_models
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl, load_done_ids
from src.v7_agent.react_cloud_agent import (
    V7ToolExecutor,
    build_multi_orf_profiles_from_item,
    build_v7_fusion,
    run_v7_react_trajectory,
)

OUT_DIR = ROOT / "results/v7_0_eval"


def run_dataset(
    dataset_tag: str,
    tsv_path: Path,
    fa_path: Path,
    models: dict[str, Any],
    fusion: Any,
    client: SafeDeepSeekClient,
    out_jsonl: Path,
    limit_ids: list[str] | None = None,
    k_conflict: int = 2,
    max_turns: int = 6,
) -> dict[str, Any]:
    df = pd.read_csv(tsv_path, sep="\t")
    ev, seqs = get_or_build_v6_gold_evidence(dataset_tag, tsv_path, fa_path, models)
    done_ids = load_done_ids(out_jsonl)

    target_rows = df.to_dict(orient="records")
    if limit_ids:
        id_set = set(limit_ids)
        target_rows = [r for r in target_rows if str(r["locus_id"]) in id_set]

    print(f"[V7 ReAct Eval] dataset={dataset_tag} | targets={len(target_rows)} | already_done={len(done_ids)}", flush=True)

    for idx, row in enumerate(target_rows, 1):
        lid = str(row["locus_id"])
        if lid in done_ids:
            continue
        item = ev[lid]
        cid = item["contig_id"]
        seq = seqs[cid]
        profiles = build_multi_orf_profiles_from_item(
            item=item,
            seq=seq,
            cnn1d=models["cnn1d"],
            cnn2d=models["cnn2d"],
            ppo=models["ppo"],
            fusion=fusion,
            device=models["device"],
            max_orfs=2,
        )
        ex = V7ToolExecutor(
            locus_id=lid,
            contig_id=cid,
            seq=seq,
            input_fasta=item["input_fasta"],
            orf_profiles=profiles,
            cnn2d=models["cnn2d"],
            device=models["device"],
        )

        # 高冲突、多拷贝 ORF 或无空位样本运行 K 路轨迹并按 balanced PVS 择优
        p0_bf = profiles[0]["bayesian_fusion"]
        is_conflict = (
            len(profiles) > 1
            or bool(p0_bf.get("escalate_to_cloud"))
            or float(p0_bf.get("modal_js", 0.0)) >= 0.12
            or int(profiles[0]["step2"].get("empty_site_hits", 0) or 0) == 0
        )
        n_rollouts = k_conflict if (is_conflict and bool(profiles[0]["step1"].get("top_hmm_hits"))) else 1

        rollouts: list[dict[str, Any]] = []
        temps = [0.15, 0.45, 0.65]
        for r_i in range(n_rollouts):
            # 每次 rollout 重置活跃 ORF 到 0
            ex.active_orf_idx = 0
            traj = run_v7_react_trajectory(
                client=client,
                executor=ex,
                max_turns=max_turns,
                temperature=temps[min(r_i, len(temps) - 1)],
                max_tokens=1600,
            )
            rollouts.append(traj)

        best_traj = max(
            rollouts,
            key=lambda tr: (
                1 if tr["final_verification"].get("passed") else 0,
                float(tr.get("pvs_balanced", -99.0)),
            ),
        )

        parsed = best_traj["final_verification"].get("parsed") or {}
        rec_out = {
            "locus_id": lid,
            "dataset": dataset_tag,
            "n_orfs_scanned": len(profiles),
            "n_rollouts": n_rollouts,
            "orf_idx_used": best_traj["orf_idx_used"],
            "tool_calls_count": best_traj["tool_calls_count"],
            "pvs_balanced": best_traj["pvs_balanced"],
            "final_verification": best_traj["final_verification"],
            "attempts": [{
                "verification": best_traj["final_verification"],
                "raw_output": best_traj["final_raw_output"],
            }],
            "wetlab_design": best_traj["wetlab_design"],
            "tool_trace": best_traj["tool_trace"],
            "api_usage": {
                "calls": sum(x["api_usage"]["calls"] for x in rollouts),
                "prompt_tokens": sum(x["api_usage"]["prompt_tokens"] for x in rollouts),
                "completion_tokens": sum(x["api_usage"]["completion_tokens"] for x in rollouts),
                "latency_sec": round(sum(x["api_usage"]["latency_sec"] for x in rollouts), 2),
            },
        }
        append_jsonl(out_jsonl, rec_out)
        print(
            f"  [{idx}/{len(target_rows)}] {lid}: pred={parsed.get('assigned_route')}({parsed.get('ncr_side')}) "
            f"[{parsed.get('rna_start')},{parsed.get('rna_end')}) orf={best_traj['orf_idx_used']}/{len(profiles)} "
            f"tools={best_traj['tool_calls_count']} rollouts={n_rollouts} pvs={best_traj['pvs_balanced']:.2f} "
            f"pass={best_traj['final_verification'].get('passed')}",
            flush=True,
        )

    all_recs = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit_ids:
        id_set = set(limit_ids)
        df_eval = df[df["locus_id"].isin(id_set)].copy()
        recs_eval = [r for r in all_recs if r["locus_id"] in id_set]
    else:
        df_eval = df
        recs_eval = all_recs

    metrics = compute_v5_metrics(df_eval, recs_eval)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v7.0 Unconstrained Cloud ReAct Benchmark")
    parser.add_argument("--smoke", action="store_true", help="先在 3 条典型疑难样本（ISEc11, IS4321L, IS621）做快速冒烟测试")
    parser.add_argument("--min_interval", type=float, default=1.0)
    parser.add_argument("--k_conflict", type=int, default=2)
    parser.add_argument("--max_turns", type=int, default=6)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = load_v6_models()
    emp_tables = json.loads((ROOT / "models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    fusion = build_v7_fusion(emp_tables)
    client = SafeDeepSeekClient(min_interval=args.min_interval, timeout=90.0, max_retries=6)

    if args.smoke:
        smoke_jsonl = OUT_DIR / "v7_react_smoke3.jsonl"
        if smoke_jsonl.exists():
            smoke_jsonl.unlink()
        m = run_dataset(
            "layer3_50",
            ROOT / "data/gold_standard/gold_standard_50.tsv",
            ROOT / "data/gold_standard/gold_standard_50.fa",
            models, fusion, client, smoke_jsonl,
            limit_ids=["GS_IS1111_01_ISEc11", "GS_IS1111_04_IS4321L", "GS_IS110_01_IS621"],
            k_conflict=args.k_conflict,
            max_turns=args.max_turns,
        )
        print("\n[SMOKE 3 RESULT]", json.dumps(m, indent=2, ensure_ascii=False))
        return

    t0 = time.perf_counter()
    m_l3 = run_dataset(
        "layer3_50",
        ROOT / "data/gold_standard/gold_standard_50.tsv",
        ROOT / "data/gold_standard/gold_standard_50.fa",
        models, fusion, client, OUT_DIR / "v7_react_layer3.jsonl",
        k_conflict=args.k_conflict, max_turns=args.max_turns,
    )
    m_l3b = run_dataset(
        "layer3b_30",
        ROOT / "data/gold_standard/layer3b_prospective_30.tsv",
        ROOT / "data/gold_standard/layer3b_prospective_30.fa",
        models, fusion, client, OUT_DIR / "v7_react_layer3b.jsonl",
        k_conflict=args.k_conflict, max_turns=args.max_turns,
    )
    summary = {
        "version": "v7.0_unconstrained_cloud_react",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "client_stats": client.stats(),
        "layer3_50": m_l3,
        "layer3b_30": m_l3b,
    }
    out_p = OUT_DIR / "v7_cloud_react_benchmark_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[V7 CLOUD REACT DONE] Saved -> {out_p}", flush=True)
    print(json.dumps({"L3": {"macro_f1": m_l3["macro_f1_3class"], "iou": m_l3["mean_iou"]}, "L3b": {"macro_f1": m_l3b["macro_f1_3class"], "iou": m_l3b["mean_iou"]}}, indent=2))


if __name__ == "__main__":
    main()
