"""
IS-RNA-Scout v7.x — Agentic 专项消融与端到端预算帕累托评估脚本（run_agentic_ablation.py）。

功能：
1. 纯函数工具（零 GPU / 零网络，供单元测试与离线聚合复用）：
   - `summarize_agentic_trajectories(records)`：计算自修复挽回率、工具调用频次分布、记忆命中率（含完好 vs 侧翼退化）、平均轮次；
   - `evaluate_budget_pareto(items, budgets, strict_budget=True)`：计算多档预算下的实际升级占比、硬故障与多拷贝捕获率；
   - `evaluate_hybrid_end2end_pareto(...)`：结合 System 1 (`v7.1 NoLLM`) 与 System 2 (`Guarded ReAct`) 全量实测结果，
     直接算出 `budget_ratio ∈ {0%, 10%, 20%, 30%, 50%, 100%}` 下的**真实端到端 Macro-F1 / Mean IoU / 校验通过率**！
2. 完整服务器实跑模式（`--run-full-eval`）：
   - 利用学校不限量 API（支持多线程并发 + 断点续传 JSONL），依次完成：
     * Layer 3 (`n=50`) 与 Layer 3b (`n=30`) 全量 Guarded ReAct（`max_turns=4`）+ `max_turns=1` 单轮消融 + 真实端到端帕累托曲线；
     * `val_60` 严格 OOS (`n=41`) 全量 Guarded ReAct + 真实端到端帕累托曲线；
     * Phase 3 全部 `342` 条严格未见野生位点流式 Guarded ReAct（开启带侧翼复核的 `EpisodicMemoryStore` + 离线 Foldseek）
       + 野生 OOD 预算帕累托曲线（将 `72.2%` 升级漂移精准控回 `10%–30%` 预算并测出真实校验挽回率）！
   - 汇总输出至 `results/agentic_ablation_summary.json`，并自动提取 1 条最具代表性的真实
     “首轮校验拦截 -> 自主调用工具 -> 校验通过”完整轨迹写入 `results/agentic_self_repair_case.md`。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

# 确保 conda bin（含 RNAfold / mmseqs / minimap2）在非交互 SSH 模式下始终位于 PATH
_PY_BIN = str(Path(sys.executable).resolve().parent)
if _PY_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _PY_BIN + os.pathsep + os.environ.get("PATH", "")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v7_agent.budget_router import BudgetAwareRouter, adapt_flat_phase3_record_for_router
from src.v7_agent.episodic_memory import EpisodicMemoryStore
from src.v7_agent.guarded_react_agent import (
    GuardedReActExecutor,
    normalize_agent_decision,
    run_guarded_react_locus,
)


# ---------------------------------------------------------------------------
# 1. 轨迹聚合与预算帕累托纯函数（零 GPU，可独立单测）
# ---------------------------------------------------------------------------
def summarize_agentic_trajectories(records: list[dict[str, Any]]) -> dict[str, Any]:
    """聚合多条 run_guarded_react_locus 输出，计算 Agentic 核心 KPI。"""
    n_total = len(records)
    if n_total == 0:
        return {"n_total": 0}

    n_mem_hit = sum(1 for r in records if r.get("mode") == "episodic_memory_paralog_hit")
    n_mem_degraded = sum(1 for r in records if r.get("paralog_flank_status") == "paralog_flank_degraded")
    n_passed = sum(1 for r in records if r.get("verifier_passed"))
    n_repaired = sum(1 for r in records if r.get("self_repaired"))
    n_abstain = sum(1 for r in records if r.get("mode") == "safe_abstain_fallback")

    # 统计条件数值幻觉率（若有 ERR_NUMERIC_HALLUCINATION 出现）
    n_halluc = 0
    for r in records:
        ver_err = []
        for step in r.get("trajectory") or []:
            v = step.get("verification") or {}
            ver_err.extend(v.get("error_codes") or [])
        if r.get("verifier_passed") and "ERR_NUMERIC_HALLUCINATION" in ver_err:
            n_halluc += 1

    tool_counter: Counter[str] = Counter()
    total_turns = 0
    for r in records:
        total_turns += int(r.get("n_turns", 0))
        for tc in r.get("tool_calls") or []:
            tool_counter[str(tc.get("tool") or "unknown")] += 1

    return {
        "n_total": n_total,
        "episodic_memory_hit_count": n_mem_hit,
        "episodic_memory_hit_rate": round(n_mem_hit / n_total, 4),
        "paralog_flank_degraded_count": n_mem_degraded,
        "verifier_pass_count": n_passed,
        "verifier_pass_rate": round(n_passed / n_total, 4),
        "self_repaired_count": n_repaired,
        "self_repaired_rate": round(n_repaired / n_total, 4),
        "safe_abstain_count": n_abstain,
        "final_numeric_hallucination_rate": round(n_halluc / max(n_passed, 1), 4),
        "mean_turns": round(total_turns / n_total, 3),
        "tool_use_breakdown": dict(tool_counter.most_common()),
    }


def evaluate_budget_pareto(
    items: list[dict[str, Any]],
    budgets: list[float] | None = None,
    strict_budget: bool = False,
) -> list[dict[str, Any]]:
    """在多档预算比例下评估 BudgetAwareRouter 的实际升级占比与故障/多拷贝捕获率。"""
    budgets = budgets or [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
    norm_items = [
        adapt_flat_phase3_record_for_router(it, max_pident=it.get("max_pident"))
        if ("profiles" not in it and "s3_summary" in it)
        else it
        for it in items
    ]
    n = max(len(norm_items), 1)
    n_fail_total = sum(1 for it in norm_items if not (it.get("nollm_ver") or {}).get("passed", True))
    n_multi_total = sum(1 for it in norm_items if len(it.get("profiles") or []) > 1)
    n_remote_total = sum(1 for it in norm_items if it.get("max_pident") is not None and float(it["max_pident"]) < 50.0)

    curve: list[dict[str, Any]] = []
    for b in budgets:
        router = BudgetAwareRouter(
            budget_ratio=b,
            always_escalate_verifier_fail=(b > 0.0) and (not strict_budget),
            strict_budget=strict_budget,
        )
        decs = router.route_batch(norm_items)
        esc_ids = {d.locus_id for d in decs if d.escalate}
        fail_cov = sum(
            1 for it in norm_items if str(it["locus_id"]) in esc_ids and not (it.get("nollm_ver") or {}).get("passed", True)
        )
        multi_cov = sum(
            1 for it in norm_items if str(it["locus_id"]) in esc_ids and len(it.get("profiles") or []) > 1
        )
        remote_cov = sum(
            1 for it in norm_items
            if str(it["locus_id"]) in esc_ids and it.get("max_pident") is not None and float(it["max_pident"]) < 50.0
        )
        curve.append(
            {
                "target_budget_ratio": b,
                "strict_budget": strict_budget,
                "actual_escalation_count": len(esc_ids),
                "actual_escalation_ratio": round(len(esc_ids) / n, 4),
                "verifier_fail_capture_rate": round(fail_cov / max(n_fail_total, 1), 4),
                "multi_orf_capture_rate": round(multi_cov / max(n_multi_total, 1), 4),
                "remote_novelty_capture_rate": round(remote_cov / max(n_remote_total, 1), 4) if n_remote_total else None,
            }
        )
    return curve


def evaluate_hybrid_end2end_pareto(
    router_items: list[dict[str, Any]],
    nollm_by_id: dict[str, dict[str, Any]],
    react_by_id: dict[str, dict[str, Any]],
    metric_fn: Callable[[list[dict[str, Any]]], dict[str, Any]],
    budgets: list[float] | None = None,
    strict_budget: bool = True,
) -> list[dict[str, Any]]:
    """
    结合 System 1 (`NoLLM`) 与 System 2 (`Guarded ReAct`) 全量落盘结果，
    计算每个预算档位下的**真实端到端混合指标**（Macro-F1 / Mean IoU / FPR / Verifier Pass Rate）。
    """
    budgets = budgets or [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
    base_curve = evaluate_budget_pareto(router_items, budgets=budgets, strict_budget=strict_budget)
    norm_items = [
        adapt_flat_phase3_record_for_router(it, max_pident=it.get("max_pident"))
        if ("profiles" not in it and "s3_summary" in it)
        else it
        for it in router_items
    ]
    out: list[dict[str, Any]] = []
    for pt in base_curve:
        b = pt["target_budget_ratio"]
        router = BudgetAwareRouter(
            budget_ratio=b,
            always_escalate_verifier_fail=(b > 0.0) and (not strict_budget),
            strict_budget=strict_budget,
        )
        decs = router.route_batch(norm_items)
        esc_ids = {d.locus_id for d in decs if d.escalate}
        hybrid_recs: list[dict[str, Any]] = []
        for it in norm_items:
            lid = str(it["locus_id"])
            if lid in esc_ids and lid in react_by_id:
                hybrid_recs.append(react_by_id[lid])
            else:
                hybrid_recs.append(nollm_by_id[lid])
        pt_full = dict(pt)
        pt_full["hybrid_metrics"] = metric_fn(hybrid_recs)
        out.append(pt_full)
    return out


# ---------------------------------------------------------------------------
# 2. 完整服务器实跑流水线（L3 + L3b + val_60 + Phase 3 342 严格未见池）
# ---------------------------------------------------------------------------
def _to_eval_record(locus_id: str, react_res: dict[str, Any]) -> dict[str, Any]:
    """将 run_guarded_react_locus 返回转为 compute_v5_metrics / _compute_val60_metrics 兼容格式。"""
    dec = react_res.get("final_decision") or {}
    raw_str = json.dumps(dec, ensure_ascii=False)
    ver = {
        "passed": bool(react_res.get("verifier_passed")),
        "parsed": dec,
        "error_codes": [] if react_res.get("verifier_passed") else ["ERR_SAFE_ABSTAIN"],
    }
    return {
        "locus_id": locus_id,
        "brain_used": "guarded_react",
        "elapsed_sec": react_res.get("elapsed_sec", 0.0),
        "final_verification": ver,
        "final_raw_output": raw_str,
        "attempts": [{"verification": ver, "raw_output": raw_str}],
        "mode": react_res.get("mode"),
        "self_repaired": react_res.get("self_repaired", False),
        "n_turns": react_res.get("n_turns", 0),
        "tool_calls": react_res.get("tool_calls", []),
    }


def _build_self_repair_case_md(all_records: list[dict[str, Any]], out_path: Path) -> dict[str, Any] | None:
    """从全部真实轨迹中挑选最具代表性的‘首轮拦截 -> 自主调用工具 -> 校验通过’案例并生成 Markdown。"""
    cands = [
        r for r in all_records
        if r.get("self_repaired") and r.get("verifier_passed") and len(r.get("tool_calls") or []) >= 1
    ]
    if not cands:
        return None
    # 优先选阳性确证、工具数丰富（2-3个）且来自 Phase 3 或 L3b 的案例
    cands.sort(
        key=lambda r: (
            1 if (r.get("final_decision") or {}).get("assigned_route") in ("IS110", "IS1111") else 0,
            1 if str(r.get("locus_id", "")).startswith("L2_") else 0,
            1 if r.get("foldseek_hit") else 0,
            len(r.get("tool_calls") or []),
        ),
        reverse=True,
    )
    best = cands[0]
    dec = best.get("final_decision") or {}
    lines = [
        f"# Guarded ReAct 真实诊断驱动自修复轨迹案例（`{best['locus_id']}`）",
        "",
        f"- **来源数据集**：`{best.get('dataset', 'unknown')}` | **物种/Assembly**：`{best.get('assembly', 'N/A')}`",
        f"- **最终裁决**：`{dec.get('assigned_route')}` | `ncr_side={dec.get('ncr_side')}` | 坐标 `[{dec.get('rna_start')}, {dec.get('rna_end')})` (`{dec.get('rna_len')} nt`)",
        f"- **自修复统计**：`verifier_passed={best.get('verifier_passed')}` | `self_repaired={best.get('self_repaired')}` | 总轮次 `{best.get('n_turns')}` | 工具链 `{' -> '.join(tc['tool'] for tc in best.get('tool_calls') or [])}`",
        "",
        "## 逐轮可审计轨迹（Thought -> Tool Call -> Observation -> Verify）",
        "",
    ]
    for step in best.get("trajectory") or []:
        t = step.get("turn")
        at = step.get("action_type")
        lines.append(f"### Turn {t} (`{at}`)")
        if at == "tool_call":
            lines.append(f"- **工具调用**：`{step.get('tool')}({json.dumps(step.get('args'), ensure_ascii=False)})`")
            obs_s = json.dumps(step.get("observation"), ensure_ascii=False)
            if len(obs_s) > 450:
                obs_s = obs_s[:450] + " ...}"
            lines.append(f"- **物理观察**：`{obs_s}`")
        elif at == "final_candidate":
            v = step.get("verification") or {}
            lines.append(f"- **候选裁决**：`{json.dumps(step.get('parsed'), ensure_ascii=False)}`")
            lines.append(f"- **确定性校验器 (`verifier.py`)**：`passed={v.get('passed')}` | `error_codes={v.get('error_codes')}`")
        else:
            lines.append(f"- **详情**：`{json.dumps({k: v for k, v in step.items() if k != 'assistant_reply'}, ensure_ascii=False)[:350]}`")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "locus_id": best["locus_id"],
        "dataset": best.get("dataset"),
        "route": dec.get("assigned_route"),
        "tool_chain": [tc["tool"] for tc in best.get("tool_calls") or []],
        "n_turns": best.get("n_turns"),
        "case_md_path": str(out_path.relative_to(ROOT).as_posix()),
    }


def _run_labeled_dataset_react(
    dataset_tag: str,
    df: Any,
    ev: dict[str, Any],
    seqs: dict[str, str],
    profiles_by_lid: dict[str, list[dict[str, Any]]],
    models: dict[str, Any],
    out_jsonl: Path,
    max_turns: int = 4,
    workers: int = 5,
    min_interval: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """在带真值基准集（L3 / L3b / val_60）上并发实跑全量 Guarded ReAct（断点续传）并产出 router_items。"""
    from src.tools.verifier import verify_online
    from src.v6_scaling.evidence_v6 import compute_pvs
    from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl
    from src.v7_agent.counterfactual_judge import select_best_nollm_v7_1_locus
    from src.v7_agent.react_cloud_agent import V7ToolExecutor, annotate_mechanistic_wetlab_design

    done_map: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                done_map[str(rec["locus_id"])] = rec
            except Exception:
                continue

    # 先构建全量 NoLLM 基线与 router_items（毫秒级）
    nollm_by_id: dict[str, dict[str, Any]] = {}
    router_items: list[dict[str, Any]] = []
    todo_rows: list[dict[str, Any]] = []

    rows = df.to_dict(orient="records") if hasattr(df, "to_dict") else list(df)
    for row in rows:
        lid = str(row["locus_id"])
        it = ev[lid]
        cid = it["contig_id"]
        seq = seqs[cid]
        profs = profiles_by_lid[lid]
        nl_idx, nl_ans, nl_cand = select_best_nollm_v7_1_locus(profs, cid)
        nl_raw = json.dumps(nl_ans, ensure_ascii=False)
        nl_state = {
            "input_fasta": it["input_fasta"],
            "contig_seqs": {cid: seq},
            "step1_protein": profs[nl_idx]["step1"],
            "step2_dna_boundary": profs[nl_idx]["step2"],
            "step3_rna_boundary": nl_cand if nl_cand is not None else {"status": "not_applicable_negative"},
        }
        nl_ver = verify_online(nl_state, nl_raw)
        nollm_by_id[lid] = {
            "locus_id": lid,
            "brain_used": "no_llm",
            "elapsed_sec": 0.0,
            "final_verification": nl_ver,
            "final_raw_output": nl_raw,
            "attempts": [{"verification": nl_ver, "raw_output": nl_raw}],
        }
        router_items.append({"locus_id": lid, "profiles": profs, "nollm_ver": nl_ver, "max_pident": None})
        if lid not in done_map:
            todo_rows.append({"lid": lid, "it": it, "seq": seq, "profs": profs, "nl_ver": nl_ver})

    print(f"[{dataset_tag}] total={len(rows)}, cached={len(done_map)}, todo={len(todo_rows)}, max_turns={max_turns}", flush=True)
    if todo_rows:
        client = SafeDeepSeekClient(min_interval=min_interval)

        def _work(task: dict[str, Any]) -> dict[str, Any]:
            t0 = time.perf_counter()
            lid = task["lid"]
            it = task["it"]
            cid = it["contig_id"]
            seq = task["seq"]
            profs = task["profs"]
            base_exec = V7ToolExecutor(
                locus_id=lid, contig_id=cid, seq=seq, input_fasta=it["input_fasta"],
                orf_profiles=profs, cnn2d=models["cnn2d"], device=models["device"],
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
                return float(compute_pvs(pi, ver, json.dumps(norm, ensure_ascii=False), vote_frac=1.0, balanced_neg_scale=True))

            def llm_call(msgs: list[dict[str, str]]) -> str:
                return str(client.chat_with_meta(msgs, temperature=0.15, max_tokens=1000)["text"])

            res = run_guarded_react_locus(
                locus_id=lid,
                assembly=dataset_tag,
                primary_aa_seq="",
                executor=ex,
                llm_call=llm_call,
                verifier_fn=ver_fn,
                pvs_fn=pvs_fn,
                memory=None,
                initial_nollm_ver=task["nl_ver"],
                max_turns=max_turns,
                require_tool_before_abstain=(max_turns > 1),
            )
            res["dataset"] = dataset_tag
            res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
            return res

        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_work, t): t["lid"] for t in todo_rows}
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                lid = futs[fut]
                rec = fut.result()
                append_jsonl(out_jsonl, rec)
                done_map[lid] = rec
                done_cnt += 1
                if done_cnt % 10 == 0 or done_cnt == len(todo_rows):
                    print(
                        f"  [{dataset_tag}] {done_cnt}/{len(todo_rows)} done "
                        f"({time.perf_counter() - t_start:.1f}s) | last={lid} pass={rec['verifier_passed']} rep={rec['self_repaired']}",
                        flush=True,
                    )

    ordered = [done_map[str(r["locus_id"])] for r in rows if str(r["locus_id"]) in done_map]
    return ordered, nollm_by_id, router_items


def _run_phase3_342_streaming_react(
    models: dict[str, Any],
    out_jsonl: Path,
    mem_dir: Path,
    max_turns: int = 4,
    workers: int = 5,
    min_interval: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """
    在 Phase 3 全部 342 条严格未见野生位点上按基因组分组运行 Guarded ReAct：
    - 同一基因组内顺序执行以真实触发带侧翼物理复核的 `EpisodicMemoryStore`（精准区分 paralog_verified_hit 与 paralog_flank_degraded）；
    - 不同基因组之间多线程并发加速（约 10-15 分钟跑完 342 条）。
    """
    from Bio import SeqIO
    from scripts.v7_1.live_agent_cli import make_live_executors_for_bundle
    from src.tools.verifier import verify_online
    from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl
    from src.v7_agent.counterfactual_judge import select_best_nollm_v7_1_locus

    stage1_path = ROOT / "results/v7_1_phase3/phase3_stage1_nollm.jsonl"
    prof_cache = ROOT / "results/v7_1_phase3/phase3_profiles_cache.jsonl"
    nov_path = ROOT / "results/v7_1_phase3/phase3_stage2_novelty.json"
    fna_path = ROOT / "data/layer2/l2_candidates_raw.fna"

    unseen_recs: list[dict[str, Any]] = []
    for ln in stage1_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        if obj.get("is_strict_unseen"):
            unseen_recs.append(obj)
    unseen_ids = {str(r["locus_id"]) for r in unseen_recs}

    profs_map: dict[str, list[dict[str, Any]]] = {}
    for ln in prof_cache.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        lid = str(obj["locus_id"])
        if lid in unseen_ids:
            profs_map[lid] = obj["profiles"]

    nov_data = json.loads(nov_path.read_text(encoding="utf-8"))
    per_locus_nov = nov_data.get("per_locus") or {}

    seqs_map: dict[str, str] = {}
    for rec in SeqIO.parse(str(fna_path), "fasta"):
        key = rec.id.split("|")[0].split()[0]
        if key in unseen_ids:
            seqs_map[key] = str(rec.seq).upper()

    done_map: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                done_map[str(rec["locus_id"])] = rec
            except Exception:
                continue

    memory = EpisodicMemoryStore(mem_dir)
    nollm_by_id: dict[str, dict[str, Any]] = {}
    router_items: list[dict[str, Any]] = []
    by_assembly: dict[str, list[dict[str, Any]]] = {}

    for r in unseen_recs:
        lid = str(r["locus_id"])
        mp = float(per_locus_nov[lid]["max_pident"]) if lid in per_locus_nov else None
        profs = profs_map[lid]
        nl_ver = r.get("final_verification") or {"passed": bool(r.get("verifier_passed")), "error_codes": r.get("error_codes") or []}
        nollm_by_id[lid] = r
        router_items.append({"locus_id": lid, "profiles": profs, "nollm_ver": nl_ver, "max_pident": mp})
        if lid not in done_map:
            asm = str(r.get("assembly") or "UNKNOWN_ASM")
            by_assembly.setdefault(asm, []).append({"rec": r, "max_pident": mp})

    n_todo = sum(len(v) for v in by_assembly.values())
    print(f"[phase3_unseen_342] total={len(unseen_recs)}, cached={len(done_map)}, todo={n_todo} across {len(by_assembly)} genomes", flush=True)

    if n_todo > 0:
        client = SafeDeepSeekClient(min_interval=min_interval)

        def _process_genome(asm_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            # 同基因组内按 locus_id 顺序流式运行，真实检验多拷贝 EpisodicMemory 命中与侧翼退化
            outs: list[dict[str, Any]] = []
            for item in sorted(asm_items, key=lambda x: str(x["rec"]["locus_id"])):
                r = item["rec"]
                lid = str(r["locus_id"])
                t0 = time.perf_counter()
                profs = profs_map[lid]
                cid = str(profs[0].get("contig_id") or lid)
                seq = seqs_map[lid]
                bundle = {
                    "locus_id": lid,
                    "contig_id": cid,
                    "assembly": str(r.get("assembly") or "UNKNOWN_ASM"),
                    "aa_seq": str(r.get("aa_seq") or ""),
                    "seq": seq,
                    "input_fasta": str(fna_path),
                    "profiles": profs,
                    "stage1_rec": r,
                    "max_pident": item["max_pident"],
                }
                base_exec, ex, ver_fn, pvs_fn = make_live_executors_for_bundle(
                    bundle, cnn2d=models["cnn2d"], device=models["device"]
                )

                # 生物学严谨的侧翼物理复核器：命中同源蛋白签名后毫秒级校验当前拷贝真实侧翼
                def paralog_flank_verifier(paralog_hit: dict[str, Any]) -> dict[str, Any]:
                    target_route = str(paralog_hit["route"])
                    target_side = str(paralog_hit["ncr_side"])
                    # 从当前拷贝所有 ORF 的对应侧翼寻找最佳通过 verifier 的候选
                    for o_i, p in enumerate(profs):
                        pool = p.get("le_candidates") if target_side == "LE" else p.get("re_candidates")
                        if not pool:
                            continue
                        c0 = pool[0]
                        cand_dec = {
                            "assigned_route": target_route,
                            "is_valid_is": True,
                            "orf_idx": o_i,
                            "ncr_side": target_side,
                            "rna_start": int(c0["rna_start"]),
                            "rna_end": int(c0["rna_end"]),
                            "confidence": 0.92,
                            "rationale": f"Paralog memory verified hit from {paralog_hit['canonical_locus_id']}",
                        }
                        v = ver_fn(o_i, cand_dec)
                        if v.get("passed"):
                            return {
                                "passed": True,
                                "orf_idx": o_i,
                                "decision": normalize_agent_decision(cand_dec, base_exec, o_i),
                                "pvs_score": pvs_fn(o_i, cand_dec, v),
                                "error_codes": [],
                            }
                    return {"passed": False, "error_codes": ["ERR_PARALOG_FLANK_DEGRADED"]}

                def llm_call(msgs: list[dict[str, str]]) -> str:
                    return str(client.chat_with_meta(msgs, temperature=0.15, max_tokens=1000)["text"])

                nl_ver = r.get("final_verification") or {"passed": bool(r.get("verifier_passed")), "error_codes": r.get("error_codes") or []}
                res = run_guarded_react_locus(
                    locus_id=lid,
                    assembly=bundle["assembly"],
                    primary_aa_seq=bundle["aa_seq"],
                    executor=ex,
                    llm_call=llm_call,
                    verifier_fn=ver_fn,
                    pvs_fn=pvs_fn,
                    memory=memory,
                    initial_nollm_ver=nl_ver,
                    max_turns=max_turns,
                    paralog_flank_verifier=paralog_flank_verifier,
                    require_tool_before_abstain=True,
                )
                res["dataset"] = "phase3_strict_unseen_342"
                res["assembly"] = bundle["assembly"]
                res["max_pident"] = item["max_pident"]
                res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
                append_jsonl(out_jsonl, res)
                outs.append(res)
            return outs

        t_start = time.perf_counter()
        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_genome, items) for items in by_assembly.values()]
            for fut in concurrent.futures.as_completed(futs):
                batch = fut.result()
                for rec in batch:
                    done_map[str(rec["locus_id"])] = rec
                    done_cnt += 1
                if done_cnt % 20 == 0 or done_cnt == n_todo:
                    print(
                        f"  [phase3_unseen_342] {done_cnt}/{n_todo} done "
                        f"({time.perf_counter() - t_start:.1f}s) | mem={memory.stats()}",
                        flush=True,
                    )

    ordered = [done_map[str(r["locus_id"])] for r in unseen_recs if str(r["locus_id"]) in done_map]
    return ordered, nollm_by_id, router_items, memory.stats()


def run_full_server_ablation(
    workers: int = 5,
    max_turns: int = 4,
    out_summary: Path = ROOT / "results/agentic_ablation_summary.json",
    out_case_md: Path = ROOT / "results/agentic_self_repair_case.md",
) -> dict[str, Any]:
    """一键运行 L3 (50) + L3b (30) + val_60 (41) + Phase 3 (342) 全量 Guarded ReAct 与真实帕累托评估。"""
    import pandas as pd
    from scripts.run_v5_benchmark import compute_v5_metrics
    from scripts.v7_1.calibrate_v7_1_layer2 import load_layer2_calibration_sets
    from scripts.v7_1.run_v7_1_phase_a_and_gate import build_v7_1_fusion, get_or_build_v7_1_profiles_for_dataset
    from scripts.v7_2.run_v7_2_upgrade import _compute_val60_metrics
    from src.v6_scaling.evidence_v6 import get_or_build_v6_gold_evidence, load_v6_models, load_val60_records_with_seq
    from src.v7_agent.multi_orf_evidence import DEFAULT_CALIBRATION_PATH, build_v7_1_multi_orf_profiles

    out_dir = ROOT / "results/v7_3_agentic"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = load_v6_models()
    fusion = build_v7_1_fusion(models["fusion"].empirical_tables, DEFAULT_CALIBRATION_PATH)

    summary: dict[str, Any] = {
        "version": "v7.3_agentic_upgrade",
        "max_turns": max_turns,
        "datasets": {},
    }
    all_trajs: list[dict[str, Any]] = []

    # 1. Layer 3 (n=50) & Layer 3b (n=30)
    for ds_tag, tsv_rel, fa_rel, prof_cache_rel in [
        ("layer3_50", "data/gold_standard/gold_standard_50.tsv", "data/gold_standard/gold_standard_50.fa", "results/v7_1_eval/v7_1_profiles_layer3_50.json"),
        ("layer3b_30", "data/gold_standard/layer3b_prospective_30.tsv", "data/gold_standard/layer3b_prospective_30.fa", "results/v7_1_eval/v7_1_profiles_layer3b_30.json"),
    ]:
        df = pd.read_csv(ROOT / tsv_rel, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence(ds_tag, ROOT / tsv_rel, ROOT / fa_rel, models)
        profs = get_or_build_v7_1_profiles_for_dataset(ds_tag, df, ev, seqs, models, fusion, ROOT / prof_cache_rel)
        react_recs, nollm_map, r_items = _run_labeled_dataset_react(
            ds_tag, df, ev, seqs, profs, models, out_dir / f"agentic_{ds_tag}_t{max_turns}.jsonl",
            max_turns=max_turns, workers=workers,
        )
        all_trajs.extend(react_recs)
        react_eval_map = {str(r["locus_id"]): _to_eval_record(str(r["locus_id"]), r) for r in react_recs}

        # 单轮 max_turns=1 消融（控制变量验证多轮工具与自修复净收益）
        react_t1_recs, _, _ = _run_labeled_dataset_react(
            f"{ds_tag}_t1", df, ev, seqs, profs, models, out_dir / f"agentic_{ds_tag}_t1.jsonl",
            max_turns=1, workers=workers,
        )
        t1_eval_list = [_to_eval_record(str(r["locus_id"]), r) for r in react_t1_recs]

        def _ds_metric(recs: list[dict[str, Any]], _df=df) -> dict[str, Any]:
            m = compute_v5_metrics(_df, recs)
            return {
                "macro_f1_3class": m["macro_f1_3class"],
                "macro_f1_ci95": m.get("macro_f1_ci95"),
                "mean_iou": m.get("mean_iou"),
                "mean_iou_ci95": m.get("mean_iou_ci95"),
                "hard_neg_fpr": m.get("hard_neg_fpr"),
                "median_ae_5p_bp": m.get("median_ae_5p_bp"),
                "median_ae_3p_bp": m.get("median_ae_3p_bp"),
                "valid_json_rate": m.get("valid_json_rate"),
                "conditional_numeric_hallucination_rate": m.get("conditional_numeric_hallucination_rate"),
            }

        pareto_strict = evaluate_hybrid_end2end_pareto(
            r_items, nollm_map, react_eval_map, _ds_metric, strict_budget=True
        )
        summary["datasets"][ds_tag] = {
            "eval_split_status": "Dev / Diagnostic",
            "trajectory_kpi": summarize_agentic_trajectories(react_recs),
            "full_guarded_react_metrics": _ds_metric(list(react_eval_map.values())),
            "single_turn_ablation_metrics": _ds_metric(t1_eval_list),
            "single_turn_kpi": summarize_agentic_trajectories(react_t1_recs),
            "budget_pareto_strict": pareto_strict,
        }

    # 2. val_60 严格 OOS (n=41)（复用已缓存的 val60_oos41_profiles.json）
    val60_items, _, _ = load_layer2_calibration_sets(exclude_cnn2d_train=True)
    val_recs = load_val60_records_with_seq()
    rec_by_id = {str(r["locus_id"]): r for r in val_recs}
    v60_gt_rows = []
    v60_ev = {}
    v60_seqs = {}
    v60_profs = {}
    v60_prof_cache = ROOT / "results/v7_2_eval/val60_oos41_profiles.json"
    if not v60_prof_cache.exists():
        v60_prof_cache = out_dir / "v7_1_profiles_val60_41.json"
    cached_v60 = json.loads(v60_prof_cache.read_text(encoding="utf-8")) if v60_prof_cache.exists() else {}
    v60_fa_dir = out_dir / "val60_loci_fa"
    v60_fa_dir.mkdir(parents=True, exist_ok=True)
    for lid, gt_cls, item in val60_items:
        rec = rec_by_id[lid]
        cid = str(item.get("contig_id") or rec.get("contig_id") or lid)
        seq = str(rec["seq"]).upper()
        fa_p = Path(str(item.get("input_fasta") or ""))
        if not fa_p.exists():
            fa_p = v60_fa_dir / f"{lid}.fa"
            if not fa_p.exists():
                fa_p.write_text(f">{cid}\n{seq}\n", encoding="utf-8")
        it_copy = dict(item)
        it_copy["contig_id"] = cid
        it_copy["input_fasta"] = str(fa_p)
        v60_ev[lid] = it_copy
        v60_seqs[cid] = seq
        gt_side = str(rec.get("gt_side") or ("LE" if gt_cls == "IS110" else ("RE" if gt_cls == "IS1111" else ""))).upper()
        v60_gt_rows.append({"locus_id": lid, "gt_subtype": gt_cls, "gt_side": gt_side})
        if lid in cached_v60:
            v60_profs[lid] = cached_v60[lid]
        else:
            v60_profs[lid] = build_v7_1_multi_orf_profiles(
                item=it_copy, seq=seq, cnn1d=models["cnn1d"], cnn2d=models["cnn2d"],
                ppo=models["ppo"], fusion=fusion, device=models["device"], max_orfs=3,
            )
    if not v60_prof_cache.exists():
        v60_prof_cache.write_text(json.dumps(v60_profs, ensure_ascii=False), encoding="utf-8")

    v60_react, v60_nollm_map, v60_r_items = _run_labeled_dataset_react(
        "val60_oos_41", v60_gt_rows, v60_ev, v60_seqs, v60_profs, models,
        out_dir / f"agentic_val60_41_t{max_turns}.jsonl", max_turns=max_turns, workers=workers,
    )
    all_trajs.extend(v60_react)
    v60_react_map = {str(r["locus_id"]): _to_eval_record(str(r["locus_id"]), r) for r in v60_react}
    v60_pareto = evaluate_hybrid_end2end_pareto(
        v60_r_items, v60_nollm_map, v60_react_map,
        lambda recs: _compute_val60_metrics(v60_gt_rows, recs, n_boot=2000),
        strict_budget=True,
    )
    summary["datasets"]["val60_oos_41"] = {
        "eval_split_status": "Strict OOS (Zero-Peeking for Cloud ReAct)",
        "trajectory_kpi": summarize_agentic_trajectories(v60_react),
        "full_guarded_react_metrics": _compute_val60_metrics(v60_gt_rows, list(v60_react_map.values()), n_boot=2000),
        "budget_pareto_strict": v60_pareto,
    }

    # 3. Phase 3 全部 342 条严格未见野生位点
    p3_react, p3_nollm_map, p3_r_items, mem_stats = _run_phase3_342_streaming_react(
        models=models,
        out_jsonl=out_dir / f"agentic_phase3_unseen_342_t{max_turns}.jsonl",
        mem_dir=out_dir / "agent_memory_phase3_342",
        max_turns=max_turns,
        workers=workers,
    )
    all_trajs.extend(p3_react)
    p3_react_by_id = {str(r["locus_id"]): r for r in p3_react}

    # 计算野生 342 条的端到端帕累托（校验通过率、阳性数、自修复挽回率）
    def _wild_metric(recs: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(len(recs), 1)
        n_pass = 0
        n_pos = 0
        n_rep = 0
        n_mem = 0
        for r in recs:
            passed = bool(r.get("verifier_passed"))
            if passed:
                n_pass += 1
            if r.get("self_repaired"):
                n_rep += 1
            if r.get("mode") == "episodic_memory_paralog_hit":
                n_mem += 1
            rt = r.get("assigned_route") or (r.get("final_decision") or {}).get("assigned_route")
            if rt in ("IS110", "IS1111"):
                n_pos += 1
        return {
            "verifier_pass_rate": round(n_pass / n, 4),
            "verifier_pass_count": n_pass,
            "positive_count": n_pos,
            "self_repaired_count": n_rep,
            "episodic_memory_hit_count": n_mem,
        }

    p3_pareto_strict = evaluate_hybrid_end2end_pareto(
        p3_r_items, p3_nollm_map, p3_react_by_id, _wild_metric, strict_budget=True
    )
    # 统计原本 NoLLM 失败的 60 例野生位点经 Guarded ReAct 后的真实挽回情况
    nollm_fail_ids = [lid for lid, r in p3_nollm_map.items() if not r.get("verifier_passed")]
    fail_recovered = sum(1 for lid in nollm_fail_ids if p3_react_by_id.get(lid, {}).get("verifier_passed"))
    fail_recovered_pos = sum(
        1 for lid in nollm_fail_ids
        if p3_react_by_id.get(lid, {}).get("verifier_passed")
        and (p3_react_by_id[lid].get("final_decision") or {}).get("assigned_route") in ("IS110", "IS1111")
    )

    summary["datasets"]["phase3_strict_unseen_342"] = {
        "eval_split_status": "Strict Zero-Peeking Wild OOD (187 Genomes)",
        "old_fixed_gate_escalation_ratio": round(sum(1 for r in p3_nollm_map.values() if r.get("escalate_flag")) / max(len(p3_nollm_map), 1), 4),
        "trajectory_kpi": summarize_agentic_trajectories(p3_react),
        "episodic_memory_store_stats": mem_stats,
        "nollm_failed_60_recovery": {
            "n_initial_nollm_failed": len(nollm_fail_ids),
            "n_recovered_verifier_pass": fail_recovered,
            "recovery_rate_all": round(fail_recovered / max(len(nollm_fail_ids), 1), 4),
            "n_recovered_positive": fail_recovered_pos,
        },
        "budget_pareto_strict": p3_pareto_strict,
    }

    summary["overall_463_loci_kpi"] = summarize_agentic_trajectories(all_trajs)
    summary["representative_self_repair_case"] = _build_self_repair_case_md(all_trajs, out_case_md)

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[SAVED AGENTIC ABLATION SUMMARY] -> {out_summary}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="聚合 Guarded ReAct 轨迹或运行全量 463 位点 Agentic 消融")
    ap.add_argument("--trajectories", type=Path, default=None, help="离线聚合已有 JSONL 轨迹")
    ap.add_argument("--run-full-eval", action="store_true", help="在服务器上实跑 L3+L3b+val60+Phase3(342) 全量消融")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "results/agentic_ablation_summary.json")
    ap.add_argument("--case-out", type=Path, default=ROOT / "results/agentic_self_repair_case.md")
    args = ap.parse_args()

    if args.run_full_eval:
        run_full_server_ablation(
            workers=args.workers,
            max_turns=args.max_turns,
            out_summary=args.out,
            out_case_md=args.case_out,
        )
        return

    if args.trajectories is None:
        ap.error("请指定 --trajectories <jsonl> 或 --run-full-eval")

    records = [
        json.loads(ln)
        for ln in args.trajectories.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    summary = summarize_agentic_trajectories(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
