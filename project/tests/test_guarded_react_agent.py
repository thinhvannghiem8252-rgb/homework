"""
IS-RNA-Scout v7.x — Guarded ReAct、Episodic Memory 与 BudgetAwareRouter 自动化单测套件（7 项）。
兼容 unittest 与 pytest，零 GPU、零网络即可在 1 秒内完成全量回归，完整覆盖接口对齐、
真实 V7ToolExecutor 签名适配、同源拷贝侧翼退化复核与严格预算控制。
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v7_1.run_agentic_ablation import (
    evaluate_budget_pareto,
    evaluate_hybrid_end2end_pareto,
    summarize_agentic_trajectories,
)
from src.v7_agent.budget_router import BudgetAwareRouter
from src.v7_agent.episodic_memory import EpisodicMemoryStore
from src.v7_agent.guarded_react_agent import (
    GuardedReActExecutor,
    build_verifier_feedback,
    extract_tool_call_or_final_json,
    normalize_agent_decision,
    render_wetlab_card_md,
    run_guarded_react_locus,
)


class _DummyBaseExecutor:
    """模拟真实 V7ToolExecutor 精确签名（含 base_start/base_end/step_bp）。"""

    def __init__(self):
        self.locus_id = "T_001"
        self.contig_id = "CTG_T001"
        self.seq = "A" * 3000
        self.active_orf_idx = 0
        self.orf_profiles = [
            {
                "orf_idx": 0,
                "orf": {"start": 100, "end": 900, "strand": "+", "aa_len": 266},
                "le_candidates": [{"rna_start": 10, "rna_end": 100, "ncr_side": "LE"}],
                "re_candidates": [{"rna_start": 900, "rna_end": 1080, "ncr_side": "RE"}],
            },
            {
                "orf_idx": 1,
                "orf": {"start": 1200, "end": 2100, "strand": "+", "aa_len": 300},
                "le_candidates": [{"rna_start": 1020, "rna_end": 1200, "ncr_side": "LE"}],
                "re_candidates": [{"rna_start": 2100, "rna_end": 2280, "ncr_side": "RE"}],
            },
        ]

    def build_initial_observation(self) -> dict[str, Any]:
        return {"locus_id": self.locus_id, "n_pfam_orfs_available": 2, "active_orf_idx": 0}

    def tool_switch_target_orf(self, orf_idx: int) -> dict[str, Any]:
        self.active_orf_idx = int(orf_idx)
        return {"active_orf_idx": self.active_orf_idx, "ok": True}

    def tool_run_counterfactual_check(self, orf_idx: int = 0) -> dict[str, Any]:
        return {"orf_idx": int(orf_idx), "best_side": "LE", "rna_start": 1020, "rna_end": 1200}

    def tool_beam_search_boundary(
        self, orf_idx: int, side: str, base_start: int, base_end: int, step_bp: int = 20
    ) -> dict[str, Any]:
        return {
            "orf_idx": int(orf_idx),
            "side": side,
            "base_start": base_start,
            "base_end": base_end,
            "step_bp": step_bp,
            "rna_start": 1020,
            "rna_end": 1200,
        }

    def tool_inspect_sequence_and_fold(self, orf_idx: int, side: str, rna_start: int, rna_end: int) -> dict[str, Any]:
        return {"orf_idx": int(orf_idx), "side": side, "rna_start": rna_start, "rna_end": rna_end, "mfe": -75.0}


class TestAgenticUpgradeKit(unittest.TestCase):
    def test_episodic_memory_paralog_and_reflection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = EpisodicMemoryStore(tmp)
            aa = "M" + "ACDEFGHIKLMNPQRSTVWY" * 10
            self.assertIsNone(mem.lookup_paralog("GCF_001", aa))
            mem.record_verified_locus("L2_01227", "GCF_001", aa, "IS110", "LE", 204, mfe_kcal_mol=-74.7)
            hit = mem.lookup_paralog("GCF_001", aa)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit["canonical_locus_id"], "L2_01227")

            mem.record_reflection(
                "L2_00991",
                tags=["MULTI_ORF", "ERR_POOR_BRIDGE_FOLD"],
                initial_errors=["ERR_POOR_BRIDGE_FOLD"],
                tool_chain=["switch_target_orf", "beam_search_boundary"],
                outcome="REPAIRED_PASS",
                lesson="双拷贝首拷贝假发夹时切换第 2 拷贝可恢复真实 Bridge RNA。",
            )
            txt = mem.format_reflections_for_prompt(["ERR_POOR_BRIDGE_FOLD"], top_k=1)
            self.assertIn("L2_00991", txt)
            self.assertIn("switch_target_orf", txt)

    def test_budget_aware_router_controls_wild_drift(self) -> None:
        items = []
        for i in range(20):
            items.append(
                {
                    "locus_id": f"L_{i:02d}",
                    "profiles": [{"bayesian_fusion": {"entropy_total": 0.72, "modal_js": 0.35}}] * (2 if i < 2 else 1),
                    "nollm_ver": {"passed": i >= 2, "error_codes": [] if i >= 2 else ["ERR_POOR_BRIDGE_FOLD"]},
                    "max_pident": 40.0 if i < 4 else 85.0,
                }
            )
        router = BudgetAwareRouter(budget_ratio=0.20, always_escalate_verifier_fail=True)
        decs = router.route_batch(items)
        esc = [d for d in decs if d.escalate]
        self.assertEqual(len(esc), 4)
        esc_ids = {d.locus_id for d in esc}
        self.assertIn("L_00", esc_ids)
        self.assertIn("L_01", esc_ids)

        curve = evaluate_budget_pareto(items, budgets=[0.0, 0.2, 0.5, 1.0])
        self.assertEqual(len(curve), 4)
        self.assertEqual(curve[1]["verifier_fail_capture_rate"], 1.0)

    def test_guarded_react_self_repair_and_memory_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = EpisodicMemoryStore(tmp)
            base = _DummyBaseExecutor()
            executor = GuardedReActExecutor(
                base_executor=base,
                foldseek_runner=lambda _i: {"status": "ok", "top1": {"target": "8wt7_C", "alntmscore": 0.91, "evalue": 1e-20, "prob": 1.0}},
            )
            replies = iter(
                [
                    '```json\n{"assigned_route": "IS110", "is_valid_is": true, "orf_idx": 0, "ncr_side": "RE", "rna_start": 900, "rna_end": 1050, "confidence": 0.6, "rationale": "初猜"}\n```',
                    '```tool_call\n{"tool": "switch_target_orf", "args": {"orf_idx": 1}}\n```',
                    '```tool_call\n{"tool": "query_structure_foldseek", "args": {"orf_idx": 1}}\n```',
                    '```json\n{"assigned_route": "IS110", "is_valid_is": true, "orf_idx": 1, "ncr_side": "LE", "rna_start": 1020, "rna_end": 1200, "confidence": 0.95, "rationale": "修复成功"}\n```',
                ]
            )

            def verifier(orf_idx: int, parsed: dict[str, Any]) -> dict[str, Any]:
                if orf_idx == 1 and parsed.get("ncr_side") == "LE" and parsed.get("assigned_route") == "IS110":
                    return {"passed": True, "error_codes": []}
                return {"passed": False, "error_codes": ["ERR_WRONG_FLANK"]}

            aa = "M" + "KLMNPQRSTVWYACDEFGHI" * 12
            res = run_guarded_react_locus(
                locus_id="T_001",
                assembly="GCF_TEST",
                primary_aa_seq=aa,
                executor=executor,
                llm_call=lambda _m: next(replies),
                verifier_fn=verifier,
                memory=mem,
                max_turns=4,
            )
            self.assertTrue(res["verifier_passed"])
            self.assertTrue(res["self_repaired"])
            self.assertEqual(res["orf_idx_used"], 1)
            self.assertEqual(res["foldseek_hit"]["target"], "8wt7_C")
            self.assertEqual(res["final_decision"]["rna_len"], 180)

            res_copy = run_guarded_react_locus(
                locus_id="T_001_copy2",
                assembly="GCF_TEST",
                primary_aa_seq=aa,
                executor=executor,
                llm_call=lambda _m: (_ for _ in ()).throw(AssertionError("命中记忆不应再调用 LLM")),
                verifier_fn=verifier,
                memory=mem,
                max_turns=4,
            )
            self.assertEqual(res_copy["mode"], "episodic_memory_paralog_hit")
            self.assertEqual(res_copy["n_turns"], 0)

            summary = summarize_agentic_trajectories([res, res_copy])
            self.assertEqual(summary["self_repaired_count"], 1)
            self.assertEqual(summary["episodic_memory_hit_count"], 1)

    def test_safe_abstain_and_wetlab_card(self) -> None:
        base = _DummyBaseExecutor()
        executor = GuardedReActExecutor(base_executor=base)
        res = run_guarded_react_locus(
            locus_id="T_FAIL",
            assembly="GCF_FAIL",
            primary_aa_seq="M" * 120,
            executor=executor,
            llm_call=lambda _m: "无效纯文本输出",
            verifier_fn=lambda _i, _p: {"passed": False, "error_codes": ["ERR_INVALID_JSON"]},
            max_turns=2,
        )
        self.assertEqual(res["mode"], "safe_abstain_fallback")
        self.assertFalse(res["verifier_passed"])
        self.assertEqual(res["final_decision"]["assigned_route"], "NEGATIVE")

        fb = build_verifier_feedback(["ERR_WRONG_FLANK", "ERR_POOR_BRIDGE_FOLD"])
        self.assertIn("run_counterfactual_check", fb["suggested_tools"])

        tc, fj = extract_tool_call_or_final_json('```tool_call\n{"tool": "switch_target_orf", "args": {"orf_idx": 1}}\n```')
        self.assertIsNotNone(tc)
        self.assertIsNone(fj)

        card = render_wetlab_card_md(
            "L2_00261",
            "IS1111",
            {"start": 2000, "end": 3020, "strand": "+", "aa_len": 340},
            {"ncr_side": "RE", "rna_start": 3023, "rna_end": 3297, "source": "subterminal_ir_mm2", "mfe_kcal_mol": -78.1, "rna_seq": "A" * 274},
            {"n_internal_loops_ge6nt": 1, "candidate_tbl_dbl_loops": ["AAUAAGAAGUUG"], "donor_junction_48bp": "ACGT" * 12},
        )
        self.assertIn("湿实验重编程交付卡片", card)
        self.assertIn("L2_00261", card)

    def test_schema_alignment_and_beam_signature_adapter(self) -> None:
        """验证真实 V7ToolExecutor 的 beam_search 签名自动适配与 assigned_route/rna_len 确定性补全。"""
        base = _DummyBaseExecutor()
        executor = GuardedReActExecutor(base_executor=base)
        # LLM 仅传 orf_idx 与 side（不传 base_start/base_end），适配器应自动从候选袋推导并无报错调用
        obs = executor.execute("beam_search_boundary", {"orf_idx": 1, "side": "LE", "min_len": 110, "max_len": 400})
        self.assertNotIn("error", obs)
        self.assertEqual(obs["base_start"], 1020)
        self.assertEqual(obs["base_end"], 1200)

        norm = normalize_agent_decision(
            {"route": "IS110", "is_valid_is": True, "orf_idx": 1, "ncr_side": "LE", "rna_start": 1020, "rna_end": 1200},
            base,
        )
        self.assertEqual(norm["assigned_route"], "IS110")
        self.assertEqual(norm["contig_id"], "CTG_T001")
        self.assertEqual(norm["strand"], "+")
        self.assertEqual(norm["rna_len"], 180)

    def test_paralog_flank_degraded_falls_through_to_react(self) -> None:
        """验证同基因组相同蛋白但新拷贝侧翼退化时，绝不盲标通过，而是标记 degraded 并进入慢轨核验。"""
        with tempfile.TemporaryDirectory() as tmp:
            mem = EpisodicMemoryStore(tmp)
            aa = "M" + "KLMNPQRSTVWYACDEFGHI" * 12
            mem.record_verified_locus("L2_COPY1", "GCF_DEGRADED", aa, "IS110", "LE", 200)
            base = _DummyBaseExecutor()
            executor = GuardedReActExecutor(base_executor=base)
            replies = iter(
                [
                    '```json\n{"assigned_route": "NEGATIVE", "is_valid_is": false, "orf_idx": 0, "ncr_side": null, "rna_start": null, "rna_end": null, "confidence": 0.9, "rationale": "侧翼退化截短拷贝"}\n```'
                ]
            )
            res = run_guarded_react_locus(
                locus_id="L2_COPY2_TRUNC",
                assembly="GCF_DEGRADED",
                primary_aa_seq=aa,
                executor=executor,
                llm_call=lambda _m: next(replies),
                verifier_fn=lambda _i, p: {"passed": p.get("assigned_route") == "NEGATIVE", "error_codes": []},
                memory=mem,
                paralog_flank_verifier=lambda _hit: {"passed": False, "error_codes": ["ERR_POOR_BRIDGE_FOLD"]},
                max_turns=2,
            )
            self.assertEqual(res["paralog_flank_status"], "paralog_flank_degraded")
            self.assertEqual(res["mode"], "guarded_react_pass")
            self.assertEqual(res["final_decision"]["assigned_route"], "NEGATIVE")
            self.assertEqual(res["n_turns"], 1)

    def test_budget_router_flat_phase3_schema_and_strict_budget(self) -> None:
        """验证平铺 phase3_stage1_nollm.jsonl 适配与 strict_budget=True 在 10% 预算下严控上限。"""
        flat_items = []
        for i in range(20):
            flat_items.append(
                {
                    "locus_id": f"L2_{i:05d}",
                    "n_orfs_in_bag": 2 if i < 2 else 1,
                    "is_multi_orf": i < 2,
                    "verifier_passed": i >= 5,  # 25% (5/20) 校验失败
                    "error_codes": [] if i >= 5 else ["ERR_POOR_BRIDGE_FOLD"],
                    "s3_summary": {"entropy": 0.80 - i * 0.02, "modal_js": 0.40 - i * 0.01},
                    "escalation_reasons": ["HIGH_ENTROPY"],
                }
            )
        curve = evaluate_budget_pareto(flat_items, budgets=[0.0, 0.1, 0.2, 0.5], strict_budget=True)
        # strict_budget=True 在 10% 预算下严格控制为 2/20 (10%)，绝不被 5 个硬故障撑爆到 25%
        self.assertEqual(curve[1]["actual_escalation_count"], 2)
        self.assertEqual(curve[1]["actual_escalation_ratio"], 0.1)
        self.assertEqual(curve[2]["actual_escalation_count"], 4)

        # 验证端到端混合帕累托聚合
        nl_map = {it["locus_id"]: {"passed": it["verifier_passed"]} for it in flat_items}
        ra_map = {it["locus_id"]: {"passed": True} for it in flat_items}
        hyb = evaluate_hybrid_end2end_pareto(
            flat_items,
            nl_map,
            ra_map,
            metric_fn=lambda rs: {"pass_rate": round(sum(1 for r in rs if r["passed"]) / len(rs), 4)},
            budgets=[0.0, 0.1, 0.5],
            strict_budget=True,
        )
        self.assertEqual(hyb[0]["hybrid_metrics"]["pass_rate"], 0.75)
        self.assertEqual(hyb[1]["hybrid_metrics"]["pass_rate"], 0.85)
        self.assertEqual(hyb[2]["hybrid_metrics"]["pass_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
