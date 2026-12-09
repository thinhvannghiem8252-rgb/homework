"""IS-RNA-Scout v5.0 全量核心模块单元测试套件。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools.verifier import check_side_coord_geometry, verify_online
from src.models.bayesian_calibrator import BayesianMultimodalFusion, TemperatureScaler
from src.models.cnn1d_boundary import BoundaryDilatedCNN1D
from src.models.cnn2d_bppm import BPPMNet2D
from src.models.ppo_boundary_refiner import BoundaryRefinementEnv, PPOBoundaryRefiner
from src.models.dual_brain_orchestrator import DualBrainOrchestrator
from src.models.discovery_flywheel import FastPrototypeBank, FourGateOrthogonalFilter, regression_gate_approved
from scripts.eval_metrics_v5 import bootstrap_ci, detect_conditional_numeric_hallucination


def test_verifier_catches_is1618_side_coord_mismatch():
    """复现并拦截 v4.0 IS1618 漏洞：负链 ORF [4259, 5282)，声明 RE 却输出 LE 坐标 [5282, 5702)。"""
    assert not check_side_coord_geometry(5282, 5702, 4259, 5282, "-", "RE")
    assert check_side_coord_geometry(4000, 4259, 4259, 5282, "-", "RE")
    assert check_side_coord_geometry(5282, 5500, 4259, 5282, "-", "LE")

    seq = "A" * 6000
    state = {
        "contig_seqs": {"c1": seq},
        "step1_protein": {"best_orf": {"start": 4259, "end": 5282, "strand": "-"}},
        "step2_dna_boundary": {"le_len": 420, "re_len": 307},
        "step3_rna_boundary": {"rna_start": 5282, "rna_end": 5582, "rna_len": 300},
    }
    bad_out = '```json\n{"is_valid_is": true, "assigned_route": "IS1111", "contig_id": "c1", "strand": "-", "ncr_side": "RE", "rna_start": 5282, "rna_end": 5582, "rna_len": 300}\n```'
    res = verify_online(state, bad_out)
    assert not res["passed"]
    assert "ERR_SIDE_COORD_MISMATCH" in res["error_codes"]


def test_bayesian_calibration_and_conflict_escalation():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3.0, size=(60, 3))
    labels = np.argmax(logits, axis=1)
    scaler = TemperatureScaler()
    fit_info = scaler.fit(logits, labels)
    assert 0.5 <= fit_info["temperature"] <= 5.0

    fusion = BayesianMultimodalFusion(temperature=2.0)
    # 模拟 IS621/ISAzo22 冲突：ESM-2 误判 IS1111 (0.90)，但侧翼 LE=260 >> RE=60 且无高置信 IR
    rep = fusion.fuse(
        esm2_probs={"OTHER_OR_NEG": 0.01, "IS110": 0.09, "IS1111": 0.90},
        ir_info={"found": True, "ir_len": 13, "mismatches": 2},
        le_len=260,
        re_len=60,
    )
    assert rep["escalate_to_cloud"] is True
    assert len(rep["escalation_reasons"]) >= 1


def test_cnn1d_and_cnn2d_gradcam():
    cnn1d = BoundaryDilatedCNN1D()
    wins = cnn1d.extract_top_k_windows("ACGT" * 200, flank_genomic_start=1000, top_k=2)
    assert len(wins) <= 2

    cnn2d = BPPMNet2D()
    cam, probs = cnn2d.compute_gradcam(np.random.rand(128, 128).astype(np.float32))
    assert cam.shape == (128, 128)
    assert abs(sum(probs.values()) - 1.0) < 0.02


def test_ppo_boundary_refiner_step():
    def dummy_scorer(s: int, e: int) -> dict[str, float]:
        dist = abs(s - 200) + abs(e - 450)
        return {"cnn1d_score": max(0.0, 1.0 - dist / 200.0), "cnn2d_valid_prob": 0.85, "paired_frac": 0.60, "mfe_per_nt": -0.35}

    env = BoundaryRefinementEnv(220, 470, 1000, dummy_scorer, max_steps=6)
    ppo = PPOBoundaryRefiner()
    best = ppo.refine(env)
    assert best["start"] < best["end"]


def test_dual_brain_and_flywheel():
    orch = DualBrainOrchestrator(
        local_runner=lambda pkt: {"final_verification": {"passed": False}, "n_attempts": 2, "final_raw_output": "bad"},
        cloud_runner=lambda pkt: {"final_verification": {"passed": True}, "n_attempts": 1, "final_raw_output": "ok"},
    )
    out = orch.run_locus({"locus_id": "GS_TEST", "bayesian_fusion": {"escalate_to_cloud": False}, "multi_orf_ambiguity": False})
    assert out["brain_used"] == "cloud_escalated"
    assert orch.stats.cloud_rescued == 1

    gate = FourGateOrthogonalFilter()
    ok, reasons = gate.evaluate_candidate({
        "dedd_motif_ok": True,
        "verifier_passed": True,
        "ir_found": True,
        "ir_mismatches": 1,
        "cnn2d_probs": {"FAKE_HAIRPIN": 0.05},
        "dual_brain_consensus": True,
        "posterior_conf": 0.91,
        "overlaps_layer3": False,
    })
    assert ok and not reasons

    bank = FastPrototypeBank()
    bank.add("P1", "IS1111", np.array([1.0, 0.0, 0.0]))
    hits = bank.query(np.array([0.99, 0.1, 0.0]), top_k=1)
    assert hits[0]["protein_id"] == "P1"
    assert regression_gate_approved(
        {"old_macro_f1": 0.85, "hard_neg_fpr": 0.0, "unseen_clade_recall": 0.40},
        {"old_macro_f1": 0.845, "hard_neg_fpr": 0.0, "unseen_clade_recall": 0.72},
    )


def test_decoupled_hallucination_and_bootstrap():
    bad_json_trace = {"attempts": [{"verification": {"parsed": None, "error_codes": ["ERR_INVALID_JSON"]}, "raw_output": "bad"}]}
    assert detect_conditional_numeric_hallucination(bad_json_trace) is None
    m, lo, hi = bootstrap_ci([0.8, 0.9, 0.7, 1.0, 0.6])
    assert lo <= m <= hi


def test_tpn_and_large_cargo_v51():
    from src.tools.tpn_mechanistic_scorer import classify_insert_cargo_scale, compute_tpn_and_halfmatch

    # 构造带两个内环的测试 RNA 与互补供体/靶标 DNA
    rna = "GGGGAAACCCUUUUUUUUGGGAAACCCAAAAAAAAGGGAAACCC"
    db  = "((((...)))........(((...)))........(((...)))"
    donor_dna = "TTAAAAAAAATT"   # 与 UUUUUUUU 反向互补配对 8 bp
    target_dna = "GGTTTTTTTTGG"  # 与 AAAAAAAA 反向互补配对 8 bp
    res = compute_tpn_and_halfmatch(rna, db, donor_dna, target_dna)
    assert res["donor_pairing_bp"] >= 8
    assert res["target_pairing_bp"] >= 8
    assert res["tpn_total"] >= 16

    cargo = classify_insert_cargo_scale(12500)
    assert cargo["expanded_cargo_is110"] is True and cargo["valid_range"] is True


def test_subtype_conditional_2mm_ir_gate_v6():
    from src.tools.dna_boundary_caller import apply_subtype_conditional_ir_gate

    base_s2 = {
        "method": "no_empty_site_low_ir_fallback",
        "confidence": "low_ir_noisy_fallback",
        "empty_site_hits": 0,
        "insert_start": None,
        "insert_end": None,
        "insert_len": None,
        "le_len": None,
        "re_len": None,
        "subterminal_ir": {
            "found": True,
            "ir_len": 13,
            "mismatches": 2,
            "ir_confidence": "low",
            "est_insert_start": 400,
            "est_insert_end": 1850,
            "le_len": 48,
            "re_len": 265,
        },
    }
    dummy_seq = "A" * 2400

    # 1) 贝叶斯后验倾向 IS1111：放行 2-mm 合法亚末端 IR 边界
    s2_is1111 = apply_subtype_conditional_ir_gate(
        base_s2,
        posterior={"IS110": 0.25, "IS1111": 0.72, "NEGATIVE": 0.03},
        seq=dummy_seq,
    )
    assert s2_is1111["confidence"] == "subterminal_ir_cond_2mm"
    assert s2_is1111["insert_start"] == 400 and s2_is1111["insert_end"] == 1850
    assert s2_is1111["re_len"] == 265 and s2_is1111["ir_gate_decision"] == "promoted_2mm_ir_for_is1111"

    # 2) 贝叶斯后验倾向 IS110：拦截 2-mm 伪 IR，绝不覆盖 IS110 侧翼
    s2_is110 = apply_subtype_conditional_ir_gate(
        base_s2,
        posterior={"IS110": 0.84, "IS1111": 0.14, "NEGATIVE": 0.02},
        seq=dummy_seq,
    )
    assert s2_is110["insert_start"] is None and s2_is110["re_len"] is None
    assert s2_is110["ir_gate_decision"] == "blocked_2mm_ir_for_is110"

    # 3) 已有高置信空位命中时原样保留
    empty_s2 = {"empty_site_hits": 4, "confidence": "high", "insert_start": 380, "insert_end": 1810}
    s2_keep = apply_subtype_conditional_ir_gate(empty_s2, posterior={"IS110": 0.9, "IS1111": 0.1, "NEGATIVE": 0.0})
    assert s2_keep["insert_start"] == 380 and s2_keep["ir_gate_decision"] == "kept_existing_high_conf"
