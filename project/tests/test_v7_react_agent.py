"""
IS-RNA-Scout v7.0 多轮 ReAct 智能体单元测试（含 Mock 客户端与多拷贝 ORF / 束搜索 / 反事实对比 / 自修复验证）。
"""
from __future__ import annotations

import json
from pathlib import Path

from src.v7_agent.react_cloud_agent import (
    V7ToolExecutor,
    build_v7_fusion,
    run_v7_react_trajectory,
)


class _DummyCNN2D:
    def predict_probs(self, bppm, device="cpu"):
        return {"FAKE_HAIRPIN": 0.12, "IS110_FOLD": 0.78, "IS1111_FOLD": 0.10}


class _ScriptedClient:
    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.idx = 0

    def chat_with_meta(self, messages, temperature=0.2, max_tokens=1600):
        txt = self._replies[min(self.idx, len(self._replies) - 1)]
        self.idx += 1
        return {"text": txt, "prompt_tokens": 100, "completion_tokens": 50, "latency_sec": 0.1}


def test_v7_react_multi_orf_switch_counterfactual_and_self_repair(tmp_path: Path, monkeypatch):
    # 模拟 ViennaRNA 折叠输出以便离线纯逻辑环境快速运行
    fake_db = "((((.......((((....))))..((((.......((((....))))...))))...))))" * 4
    monkeypatch.setattr(
        "src.v7_agent.react_cloud_agent.fold_rna_viennarna",
        lambda rna: {
            "viennarna_dot_bracket": fake_db[: len(rna)],
            "mfe_kcal_mol": -42.5,
            "bridge_fold_valid": True,
            "bridge_fold_metrics": {"n_stems": 6, "paired_frac": 0.62, "mfe_per_nt": -0.35},
        },
    )
    monkeypatch.setattr("src.v7_agent.react_cloud_agent.compute_bppm_matrix", lambda rna, size=128: [[0.0]])

    seq = ("AAACCCGGGTTTACGTACGTAAAATTTTCCCCGGGGTTTTACGTACGT" * 20)[:960]
    fa = tmp_path / "dual_orf.fa"
    fa.write_text(f">ctgA\n{seq}\n", encoding="utf-8")

    fusion = build_v7_fusion()
    orf0 = {"orf_id": "orf10", "start": 600, "end": 900, "strand": "+", "aa_len": 100}
    orf1 = {"orf_id": "orf7", "start": 240, "end": 540, "strand": "+", "aa_len": 100}
    s1 = {"top_hmm_hits": [{"hmm_name": "DEDD_Tnp_IS110", "evalue": 1e-25}], "esm2_probs": {"OTHER_OR_NEG": 0.01, "IS110": 0.20, "IS1111": 0.79}}

    prof0 = {
        "contig_id": "ctgA",
        "orf": orf0,
        "step1": {**s1, "best_orf": orf0},
        "step2": {"confidence": "low_ir_noisy_fallback", "empty_site_hits": 0, "le_len": 180, "re_len": 60, "subterminal_ir": {"found": True, "mismatches": 2}},
        "bayesian_fusion": fusion.fuse(s1["esm2_probs"], le_len=180, re_len=60, has_pfam_hit=True),
        "le_candidates": [{
            "contig_id": "ctgA", "strand": "+", "rna_start": 420, "rna_end": 600, "rna_len": 180,
            "ncr_side": "LE", "rna_seq": seq[420:600].replace("T", "U"), "source": "cnn1d_top1",
            "viennarna_dot_bracket": fake_db[:180], "mfe_kcal_mol": -25.0, "bridge_fold_valid": True,
            "bridge_fold_metrics": {"n_stems": 5, "paired_frac": 0.55, "mfe_per_nt": -0.28},
            "cnn2d_probs": {"FAKE_HAIRPIN": 0.10, "IS110_FOLD": 0.80, "IS1111_FOLD": 0.10},
            "tpn_metrics": {"tpn_total": 10},
        }],
        "re_candidates": [{
            "contig_id": "ctgA", "strand": "+", "rna_start": 900, "rna_end": 950, "rna_len": 50,
            "ncr_side": "RE", "rna_seq": seq[900:950].replace("T", "U"), "source": "window_260",
            "viennarna_dot_bracket": fake_db[:50], "mfe_kcal_mol": -5.0, "bridge_fold_valid": False,
            "bridge_fold_metrics": {"n_stems": 1, "paired_frac": 0.30, "mfe_per_nt": -0.10},
            "cnn2d_probs": {"FAKE_HAIRPIN": 0.78, "IS110_FOLD": 0.10, "IS1111_FOLD": 0.12},
            "tpn_metrics": {"tpn_total": 4},
        }],
    }
    prof1 = {
        **prof0,
        "orf": orf1,
        "step1": {**s1, "best_orf": orf1},
        "le_candidates": [{
            "contig_id": "ctgA", "strand": "+", "rna_start": 40, "rna_end": 240, "rna_len": 200,
            "ncr_side": "LE", "rna_seq": seq[40:240].replace("T", "U"), "source": "cnn1d_top1",
            "viennarna_dot_bracket": fake_db[:200], "mfe_kcal_mol": -40.0, "bridge_fold_valid": True,
            "bridge_fold_metrics": {"n_stems": 6, "paired_frac": 0.60, "mfe_per_nt": -0.32},
            "cnn2d_probs": {"FAKE_HAIRPIN": 0.05, "IS110_FOLD": 0.88, "IS1111_FOLD": 0.07},
            "tpn_metrics": {"tpn_total": 14},
        }],
    }

    ex = V7ToolExecutor("L_TEST", "ctgA", seq, str(fa), [prof0, prof1], cnn2d=_DummyCNN2D(), device="cpu")
    cf = ex.tool_run_counterfactual_check(0)
    assert any("LE 假发夹概率显著低于 RE" in n for n in cf["counterfactual_diagnostics"])
    assert any("2-mm" in n for n in cf["counterfactual_diagnostics"])

    # 模拟多轮 ReAct：切换 ORF1 -> 束搜索 -> 故意算错一次 rna_len 触发自修复 -> 修正并通过
    client = _ScriptedClient([
        '```tool_call\n{"tool": "switch_target_orf", "orf_idx": 1}\n```',
        '```tool_call\n{"tool": "beam_search_boundary", "orf_idx": 1, "side": "LE", "base_start": 40, "base_end": 240, "step_bp": 16}\n```',
        '```tool_call\n{"tool": "submit_final_answer", "orf_idx": 1, "answer": {"is_valid_is": true, "assigned_route": "IS110", "contig_id": "ctgA", "strand": "+", "ncr_side": "LE", "rna_start": 40, "rna_end": 240, "rna_len": 999}}\n```',
        '```tool_call\n{"tool": "submit_final_answer", "orf_idx": 1, "answer": {"is_valid_is": true, "assigned_route": "IS110", "contig_id": "ctgA", "strand": "+", "ncr_side": "LE", "rna_start": 40, "rna_end": 240, "rna_len": 200}}\n```',
    ])
    res = run_v7_react_trajectory(client, ex, max_turns=6)
    assert res["final_verification"]["passed"] is True
    assert res["orf_idx_used"] == 1
    assert res["tool_calls_count"] == 2
    assert res["final_verification"]["parsed"]["rna_start"] == 40
    assert res["wetlab_design"]["n_internal_loops_ge6nt"] >= 1
