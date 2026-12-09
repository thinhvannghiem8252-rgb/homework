"""
IS-RNA-Scout v7.1 全链路单元测试（纯逻辑离线快速验收，不依赖 GPU 或外网 API）：
1. scripts/v7_1/calibrate_v7_1_layer2.py: 纯 Layer 2 校准流程与零窥探契约验证；
2. src/v7_agent/multi_orf_evidence.py: 多拷贝 ORF 并行识别（含双域状态）、确定性束搜索
   （不越界 ORF 边界、[100,450] nt、tpn_total/sqrt(rna_len) 长度惩罚）及 Top-3 入袋；
3. src/v7_agent/counterfactual_judge.py: 全袋双侧反事实包（严格无长 ACGT 序列）、--cloud_mode all|selective、
   H1/H2/H0 推理契约、ESM-2 >= 0.85 防误翻硬护栏、合法 trim_unpaired_tail（含正负链方向校验）与 balanced PVS-BoN-3；
4. scripts/v7_1/verify_offline_foldseek.py: Foldseek TSV 解析与排序逻辑验证；
5. scripts/v7_1/run_v7_1_phase_a_and_gate.py: Phase A 门控检查逻辑验证。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from scripts.v7_1.calibrate_v7_1_layer2 import (
    compute_empirical_cnn2d_prior,
    run_layer2_calibration,
)
from scripts.v7_1.run_v7_1_phase_a_and_gate import evaluate_phase_a_gate
from scripts.v7_1.verify_offline_foldseek import parse_foldseek_tsv
from src.v7_agent.counterfactual_judge import (
    build_counterfactual_packet,
    check_counterfactual_esm2_guardrail,
    check_route_side_consistency,
    decide_escalation_v7_1,
    run_v7_1_locus,
)
from src.v7_agent.multi_orf_evidence import (
    build_v7_1_fusion,
    build_v7_1_multi_orf_profiles,
    compute_beam_physical_score,
    deterministic_boundary_beam_search,
    scan_qualifying_orfs,
    select_best_nollm_v7_1_locus,
)


class _DummyCNN1D:
    pass


class _DummyCNN2D:
    def predict_probs(self, bppm, device="cpu"):
        return {"FAKE_HAIRPIN": 0.12, "IS110_FOLD": 0.78, "IS1111_FOLD": 0.10}


class _ScriptedCFClient:
    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.idx = 0

    def chat_with_meta(self, messages, temperature=0.2, max_tokens=1400):
        txt = self._replies[min(self.idx, len(self._replies) - 1)]
        self.idx += 1
        return {"text": txt, "prompt_tokens": 120, "completion_tokens": 60, "latency_sec": 0.05}


def test_beam_physical_score_penalizes_excess_length():
    """相同 TPN 与相同折叠质量下，较短更紧致窗口的 beam_score 必须严格高于拉长拖尾窗口。"""
    c_compact = {
        "bridge_fold_valid": True,
        "rna_len": 200,
        "cnn2d_probs": {"FAKE_HAIRPIN": 0.10},
        "bridge_fold_metrics": {"mfe_per_nt": -0.35},
        "tpn_metrics": {"tpn_total": 10},
    }
    c_bloated = {
        "bridge_fold_valid": True,
        "rna_len": 400,
        "cnn2d_probs": {"FAKE_HAIRPIN": 0.10},
        "bridge_fold_metrics": {"mfe_per_nt": -0.22},
        "tpn_metrics": {"tpn_total": 10},
    }
    assert compute_beam_physical_score(c_compact) > compute_beam_physical_score(c_bloated)


def test_scan_qualifying_orfs_and_dual_domain_tags():
    s1_cache = {
        "best_orf": {"orf_id": "ctg_orf1", "contig_id": "ctg", "start": 400, "end": 1200, "strand": "+", "aa_len": 266, "hmm_evalue": 1e-25},
        "top_orfs": [
            {"orf_id": "ctg_orf1", "contig_id": "ctg", "start": 400, "end": 1200, "strand": "+", "aa_len": 266, "hmm_evalue": 1e-25},
            {"orf_id": "ctg_orf2", "contig_id": "ctg", "start": 2000, "end": 2600, "strand": "-", "aa_len": 200, "hmm_evalue": 2e-4},
            {"orf_id": "ctg_orf3", "contig_id": "ctg", "start": 3000, "end": 3400, "strand": "+", "aa_len": 133, "hmm_evalue": 5e-2},
        ],
        "top_hmm_hits": [
            {"orf_id": "ctg_orf1", "hmm_name": "DEDD_Tnp_IS110", "hmm_acc": "PF01548", "evalue": 1e-25, "score": 70.0},
            {"orf_id": "ctg_orf1", "hmm_name": "Transposase_20", "hmm_acc": "PF02371", "evalue": 2e-20, "score": 60.0},
            {"orf_id": "ctg_orf2", "hmm_name": "Transposase_20", "hmm_acc": "PF02371", "evalue": 2e-4, "score": 25.0},
        ],
    }
    quals = scan_qualifying_orfs("A" * 4000, "ctg", step1_cache=s1_cache, hmm_path="/nonexistent/hmm")
    assert len(quals) == 2
    assert quals[0]["orf_id"] == "ctg_orf1" and quals[0]["is_dual_domain"] is True
    assert quals[0]["qualifying_tier"] == "primary_e1e5_aa220"
    assert quals[1]["orf_id"] == "ctg_orf2" and quals[1]["domain_status"] == "SINGLE_PF02371"
    assert quals[1]["qualifying_tier"] == "secondary_e1e3_aa180"


def test_deterministic_beam_search_respects_orf_boundaries(monkeypatch):
    fake_db = "((((.......((((....))))..((((.......((((....))))...))))...))))" * 6
    monkeypatch.setattr(
        "src.v7_agent.multi_orf_evidence.fold_rna_fast",
        lambda rna: {
            "folder": "mock",
            "viennarna_dot_bracket": fake_db[: len(rna)],
            "mfe_kcal_mol": -40.0,
            "bridge_fold_valid": True,
            "bridge_fold_metrics": {"n_stems": 6, "paired_frac": 0.62, "mfe_per_nt": -0.32, "has_internal_or_nested_loop": True},
        },
    )
    monkeypatch.setattr("src.v7_agent.multi_orf_evidence.compute_bppm_matrix", lambda rna, size=128: [[0.0]])

    seq = ("AAACCCGGGTTTACGTACGTAAAATTTTCCCCGGGGTTTTACGTACGT" * 40)[:1600]
    orf = {"orf_id": "orf1", "start": 500, "end": 1200, "strand": "+", "aa_len": 233}
    init = [{
        "contig_id": "c1", "strand": "+", "rna_start": 310, "rna_end": 500, "rna_len": 190,
        "ncr_side": "LE", "source": "cnn1d_top1", "rna_seq": seq[310:500].replace("T", "U"),
        "viennarna_dot_bracket": fake_db[:190], "mfe_kcal_mol": -38.0, "bridge_fold_valid": True,
        "bridge_fold_metrics": {"n_stems": 6, "paired_frac": 0.60, "mfe_per_nt": -0.30, "has_internal_or_nested_loop": True},
        "cnn2d_probs": {"FAKE_HAIRPIN": 0.12, "IS110_FOLD": 0.78, "IS1111_FOLD": 0.10},
        "tpn_metrics": {"tpn_total": 10},
    }]
    top3 = deterministic_boundary_beam_search(
        seq=seq, contig_id="c1", orf=orf, side="LE", init_cands=init,
        cnn2d=_DummyCNN2D(), device="cpu", top_k=3,
    )
    assert len(top3) == 3
    for cand in top3:
        assert 0 <= cand["rna_start"] < cand["rna_end"] <= 500
        assert 100 <= cand["rna_len"] <= 450
        assert "beam_score" in cand
        # 贴近 ORF 的 3' 接头端应保持固定不脱离 ORF
        assert cand["rna_end"] == 500

    # 验证 RE 侧 subterminal_ir_mm2 锚点必须被保留在 Top-3 候选袋内
    orf_re = {"orf_id": "orf_re", "start": 100, "end": 500, "strand": "+", "aa_len": 133}
    init_re = [
        {
            "contig_id": "c1", "strand": "+", "rna_start": 500, "rna_end": 768, "rna_len": 268,
            "ncr_side": "RE", "source": "subterminal_ir_cond_2mm", "rna_seq": seq[500:768].replace("T", "U"),
            "viennarna_dot_bracket": fake_db[:268], "mfe_kcal_mol": -55.0, "bridge_fold_valid": True,
            "bridge_fold_metrics": {"n_stems": 6, "paired_frac": 0.60, "mfe_per_nt": -0.30, "has_internal_or_nested_loop": True},
            "cnn2d_probs": {"FAKE_HAIRPIN": 0.50, "IS110_FOLD": 0.10, "IS1111_FOLD": 0.40},
            "tpn_metrics": {"tpn_total": 10},
        },
        {
            "contig_id": "c1", "strand": "+", "rna_start": 500, "rna_end": 700, "rna_len": 200,
            "ncr_side": "RE", "source": "cnn1d_top1", "rna_seq": seq[500:700].replace("T", "U"),
            "viennarna_dot_bracket": fake_db[:200], "mfe_kcal_mol": -50.0, "bridge_fold_valid": True,
            "bridge_fold_metrics": {"n_stems": 6, "paired_frac": 0.60, "mfe_per_nt": -0.35, "has_internal_or_nested_loop": True},
            "cnn2d_probs": {"FAKE_HAIRPIN": 0.05, "IS110_FOLD": 0.10, "IS1111_FOLD": 0.85},
            "tpn_metrics": {"tpn_total": 10},
        },
    ]
    top3_re = deterministic_boundary_beam_search(
        seq=seq, contig_id="c1", orf=orf_re, side="RE", init_cands=init_re,
        cnn2d=_DummyCNN2D(), device="cpu", top_k=3, s2_conf="subterminal_ir_cond_2mm",
    )
    assert (500, 768) in [(c["rna_start"], c["rna_end"]) for c in top3_re]

    # 验证亚末端 IR 极性约束：subterminal_ir_* 仅允许 RE 侧标 dna_anc=1，严禁外溢污染无关 LE 侧
    from src.v7_agent.multi_orf_evidence import is_dna_anchor_source
    assert is_dna_anchor_source("subterminal_ir_high_conf_fallback", "LE", "subterminal_ir_high_conf") is False
    assert is_dna_anchor_source("subterminal_ir_high_conf_fallback", "RE", "subterminal_ir_high_conf") is True
    assert is_dna_anchor_source("subterminal_ir_mm2", "LE", "low_ir_noisy_fallback") is False
    assert is_dna_anchor_source("subterminal_ir_mm2", "RE", "low_ir_noisy_fallback") is True
    assert is_dna_anchor_source("minimap2_cigar_and_split_empty_site", "LE", "high") is True
    c_le_leak = {
        "bridge_fold_valid": True, "rna_len": 220, "ncr_side": "LE", "source": "subterminal_ir_high_conf_fallback",
        "cnn2d_probs": {"FAKE_HAIRPIN": 0.25, "IS110_FOLD": 0.65, "IS1111_FOLD": 0.10},
        "bridge_fold_metrics": {"mfe_per_nt": -0.30, "n_stems": 6}, "tpn_metrics": {"tpn_total": 10},
    }
    c_le_plain = dict(c_le_leak, source="window_260")
    assert compute_beam_physical_score(c_le_leak) == compute_beam_physical_score(c_le_plain)


def test_counterfactual_packet_no_long_raw_seq_and_esm2_guardrail_and_trim(tmp_path: Path, monkeypatch):
    # 前缀 20 个未配对 '.'，后接严格嵌套平衡双茎环结构（paired_frac >= 0.55 且 mfe 充足）
    stem_unit = "((((((..((((....))))..((((....))))..))))))"  # len=42, 24 paired (57.1%)
    def _make_valid_db(length: int) -> str:
        prefix = "." * min(20, max(0, length - 84)) if length >= 180 else ""
        rem = length - len(prefix)
        n_rep = rem // len(stem_unit)
        tail_dots = "." * (rem - n_rep * len(stem_unit))
        return prefix + (stem_unit * n_rep) + tail_dots

    monkeypatch.setattr(
        "src.v7_agent.multi_orf_evidence.fold_rna_fast",
        lambda rna: {
            "folder": "mock",
            "viennarna_dot_bracket": _make_valid_db(len(rna)),
            "mfe_kcal_mol": -75.0,
            "bridge_fold_valid": True,
            "bridge_fold_metrics": {"n_stems": 6, "paired_frac": 0.58, "mfe_per_nt": -0.35, "has_internal_or_nested_loop": True},
        },
    )
    monkeypatch.setattr("src.v7_agent.multi_orf_evidence.compute_bppm_matrix", lambda rna, size=128: [[0.0]])
    monkeypatch.setattr("src.v7_agent.multi_orf_evidence.extract_candidate_rna_window", lambda fa, s1, s2, ncr_side, search_window=260: {
        "contig_id": "ctg1", "strand": s1["best_orf"]["strand"],
        "rna_start": max(0, s1["best_orf"]["start"] - 220) if ncr_side == "LE" else s1["best_orf"]["end"],
        "rna_end": s1["best_orf"]["start"] if ncr_side == "LE" else s1["best_orf"]["end"] + 220,
        "rna_len": 220, "ncr_side": ncr_side, "rna_seq": ("A" * 220),
        "tpn_metrics": {"tpn_total": 10, "edit_potential_tier": "TIER_B"},
        "viennarna_dot_bracket": _make_valid_db(220), "mfe_kcal_mol": -75.0, "bridge_fold_valid": True,
        "bridge_fold_metrics": {"n_stems": 6, "paired_frac": 0.58, "mfe_per_nt": -0.35, "has_internal_or_nested_loop": True},
    })
    monkeypatch.setattr("src.v7_agent.multi_orf_evidence.orient_and_cnn1d_windows", lambda *a, **kw: [])
    monkeypatch.setattr("src.v7_agent.multi_orf_evidence.scan_is1111_subterminal_ir", lambda *a, **kw: {"found": False})

    seq = ("AAAACCCCGGGGTTTTACGTACGT" * 90)[:2000]
    fa = tmp_path / "test.fa"
    fa.write_text(f">ctg1\n{seq}\n", encoding="utf-8")

    # 构造 1 个高置信 IS1111 ORF 证据包（ESM-2=0.92）
    item = {
        "locus_id": "L_CF", "contig_id": "ctg1", "input_fasta": str(fa),
        "step1": {
            "best_orf": {"orf_id": "ctg1_orf1", "contig_id": "ctg1", "start": 500, "end": 1220, "strand": "+", "aa_len": 240, "hmm_evalue": 1e-25},
            "top_orfs": [{"orf_id": "ctg1_orf1", "contig_id": "ctg1", "start": 500, "end": 1220, "strand": "+", "aa_len": 240, "hmm_evalue": 1e-25}],
            "top_hmm_hits": [{"orf_id": "ctg1_orf1", "hmm_name": "Transposase_20", "hmm_acc": "PF02371", "evalue": 1e-25}],
            "esm2_probs": {"OTHER_OR_NEG": 0.02, "IS110": 0.06, "IS1111": 0.92},
        },
        "step2": {"method": "none", "confidence": "no_empty_site_or_ir", "empty_site_hits": 0, "le_len": None, "re_len": None, "subterminal_ir": {"found": False}},
    }
    fusion = build_v7_1_fusion(calib_path=tmp_path / "missing_calib.json")
    profs = build_v7_1_multi_orf_profiles(item, seq, _DummyCNN1D(), _DummyCNN2D(), None, fusion, "cpu", hmm_path="/nonexistent/hmm")
    pkt, lookup = build_counterfactual_packet("L_CF", "ctg1", len(seq), profs)
    pkt_str = json.dumps(pkt)
    assert "AAAACCCC" not in pkt_str  # 严禁喂入长段原始 ACGT 序列

    # 验证无空位反转时 IS110 + RE 跨侧翼混配被拦截
    ok_rs, err_rs = check_route_side_consistency(profs[0], {"is_valid_is": True, "assigned_route": "IS110", "ncr_side": "RE", "selected_cand_id": "orf0_RE_0"})
    assert ok_rs is False and "ERR_ROUTE_SIDE_MISMATCH" in str(err_rs)

    # ESM-2 >= 0.85 (0.92 IS1111) 且 RE 折叠有效 (FAKE=0.12) 时，盲目改判 IS110(LE) 必须被护栏拦下
    ok_g, err_g = check_counterfactual_esm2_guardrail(profs[0], {"is_valid_is": True, "assigned_route": "IS110", "ncr_side": "LE"})
    assert ok_g is False and "ERR_ESM2_COUNTERFACTUAL_GUARDRAIL" in str(err_g)

    # 若主侧本亚型折叠崩溃 (<0.15) 且无 DNA 锁定而对侧 IS110_FOLD>=0.75, FAKE<=0.10，允许安全反事实纠偏
    collapse_prof = json.loads(json.dumps(profs[0]))
    collapse_prof["re_candidates"][0]["cnn2d_probs"] = {"FAKE_HAIRPIN": 0.12, "IS110_FOLD": 0.80, "IS1111_FOLD": 0.08}
    collapse_prof["le_candidates"][0]["cnn2d_probs"] = {"FAKE_HAIRPIN": 0.05, "IS110_FOLD": 0.90, "IS1111_FOLD": 0.05}
    ok_g2, _ = check_counterfactual_esm2_guardrail(collapse_prof, {"is_valid_is": True, "assigned_route": "IS110", "ncr_side": "LE"})
    assert ok_g2 is True

    # 验证 selective 与 all 模式及 trim_unpaired_tail 合法执行
    first_re_id = "orf0_RE_0"
    _, base_re = lookup[first_re_id]
    reply_illegal_flip = json.dumps({
        "hypotheses": {"H1_IS110_LE": {"support": "s", "counter_evidence": "c"}, "H2_IS1111_RE": {"support": "s", "counter_evidence": "c"}, "H0_NEGATIVE": {"support": "s", "counter_evidence": "c"}},
        "action": "select_candidate", "selected_cand_id": "orf0_LE_0",
        "is_valid_is": True, "assigned_route": "IS110", "orf_idx": 0,
        "contig_id": "ctg1", "strand": "+", "ncr_side": "LE",
        "rna_start": lookup["orf0_LE_0"][1]["rna_start"], "rna_end": lookup["orf0_LE_0"][1]["rna_end"], "rna_len": lookup["orf0_LE_0"][1]["rna_len"],
    })
    reply_valid_trim = json.dumps({
        "hypotheses": {"H1_IS110_LE": {"support": "s", "counter_evidence": "c"}, "H2_IS1111_RE": {"support": "s", "counter_evidence": "c"}, "H0_NEGATIVE": {"support": "s", "counter_evidence": "c"}},
        "action": "trim_unpaired_tail", "selected_cand_id": first_re_id, "trim_5p": 20, "trim_3p": 0,
        "is_valid_is": True, "assigned_route": "IS1111", "orf_idx": 0,
        "contig_id": "ctg1", "strand": "+", "ncr_side": "RE",
        "rna_start": base_re["rna_start"], "rna_end": base_re["rna_end"], "rna_len": base_re["rna_len"],
    })
    client = _ScriptedCFClient([
        f"```json\n{reply_illegal_flip}\n```",  # rollout0 att0 被护栏拦下 -> 修复轮
        f"```json\n{reply_valid_trim}\n```",    # rollout0 att1 成功合法 trim 20nt
        f"```json\n{reply_valid_trim}\n```",
        f"```json\n{reply_valid_trim}\n```",
    ])
    res_full = run_v7_1_locus(
        "L_CF", "ctg1", seq, str(fa), profs, _DummyCNN2D(), "cpu",
        client=client, cloud_mode="all", n_bon=2,
    )
    assert res_full["cloud_escalated"] is True
    assert res_full["brain_used"] == "cloud_escalated"
    assert res_full["final_verification"]["passed"] is True
    p_fin = res_full["final_verification"]["parsed"]
    assert p_fin["assigned_route"] == "IS1111"
    assert p_fin["rna_start"] == base_re["rna_start"] + 20
    assert p_fin["rna_len"] == base_re["rna_len"] - 20

    # 验证 selective 在低熵无冲突单拷贝时保持 0 API；对无候选袋的纯阴性在 cloud_mode="all" 时也不越界
    profs[0]["bayesian_fusion"]["escalate_to_cloud"] = False
    profs[0]["le_candidates"][0]["cnn2d_probs"] = {"FAKE_HAIRPIN": 0.65, "IS110_FOLD": 0.20, "IS1111_FOLD": 0.15}
    profs[0]["le_candidates"][0]["beam_score"] = 2.0
    esc_s, _ = decide_escalation_v7_1(profs, {"passed": True}, cloud_mode="selective")
    assert esc_s is False

    neg_prof = [{
        "orf_idx": 0, "contig_id": "ctg1", "orf": {"orf_id": "none", "start": 0, "end": 0, "strand": "+", "aa_len": 0},
        "step1": {"top_hmm_hits": [], "esm2_probs": {"OTHER_OR_NEG": 0.99, "IS110": 0.005, "IS1111": 0.005}},
        "step2": {"method": "skipped", "empty_site_hits": 0},
        "bayesian_fusion": {"posterior": {"OTHER_OR_NEG": 0.99, "IS110": 0.005, "IS1111": 0.005}, "recommended_route": "NEGATIVE", "entropy_total": 0.06, "modal_js": 0.0, "escalate_to_cloud": False},
        "le_candidates": [], "re_candidates": [],
    }]
    neg_reply = json.dumps({
        "hypotheses": {"H1_IS110_LE": {"support": "none", "counter_evidence": "no pfam"}, "H2_IS1111_RE": {"support": "none", "counter_evidence": "no pfam"}, "H0_NEGATIVE": {"support": "neg", "counter_evidence": "none"}},
        "action": "reject_negative", "selected_cand_id": None, "is_valid_is": False, "assigned_route": "NEGATIVE",
        "contig_id": "ctg1", "strand": None, "ncr_side": None, "rna_start": None, "rna_end": None, "rna_len": None,
    })
    neg_res = run_v7_1_locus("L_NEG", "ctg1", seq, str(fa), neg_prof, _DummyCNN2D(), "cpu", client=_ScriptedCFClient([f"```json\n{neg_reply}\n```"]), cloud_mode="all", n_bon=1)
    assert neg_res["final_verification"]["passed"] is True and neg_res["final_verification"]["parsed"]["assigned_route"] == "NEGATIVE"


def test_calibration_foldseek_and_gate_helpers(tmp_path: Path):
    # 1) 测试 empirical_cnn2d prior 计算
    ds = tmp_path / "cnn2d.jsonl"
    ds.write_text("\n".join([
        json.dumps({"class_name": "FAKE_HAIRPIN"}),
        json.dumps({"class_name": "FAKE_HAIRPIN"}),
        json.dumps({"class_name": "IS110_FOLD"}),
        json.dumps({"class_name": "IS1111_FOLD"}),
    ]), encoding="utf-8")
    pr = compute_empirical_cnn2d_prior(ds)
    assert pr["prior_vector"] == [0.5, 0.25, 0.25]

    # 2) 测试 Foldseek TSV 解析与排序
    tsv = tmp_path / "hits.tsv"
    tsv.write_text(
        "q1\t8wt6_A\t0.32\t280\t1e-22\t310\t1.0\t0.68\t0.70\t0.66\t0.9\t0.9\n"
        "q1\t1abc_B\t0.18\t150\t1e-4\t90\t0.5\t0.30\t0.25\t0.20\t0.5\t0.4\n",
        encoding="utf-8",
    )
    hits = parse_foldseek_tsv(tsv, top_k=3)
    assert len(hits) == 2 and hits[0]["target"] == "8wt6_A"

    # 3) 测试 Phase A 门控逻辑
    dummy_summ = {
        "datasets": {
            "layer3_50": {"configs": {
                "v7_1_nollm": {"macro_f1": 0.85, "mean_iou": 0.60, "hard_neg_fpr": 0.0},
                "v7_1_selective_cf_bon3": {"macro_f1": 0.90, "mean_iou": 0.66, "hard_neg_fpr": 0.0},
                "v7_1_full_cf_bon3": {"macro_f1": 0.91, "mean_iou": 0.67, "hard_neg_fpr": 0.0},
            }},
            "layer3b_30": {"configs": {
                "v7_1_nollm": {"macro_f1": 0.93, "mean_iou": 0.74, "hard_neg_fpr": 0.0},
                "v7_1_selective_cf_bon3": {"macro_f1": 0.93, "mean_iou": 0.74, "hard_neg_fpr": 0.0},
                "v7_1_full_cf_bon3": {"macro_f1": 0.94, "mean_iou": 0.75, "hard_neg_fpr": 0.0},
            }},
        }
    }
    assert evaluate_phase_a_gate(dummy_summ)["passed"] is True
