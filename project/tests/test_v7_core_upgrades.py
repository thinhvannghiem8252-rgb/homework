"""
IS-RNA-Scout v7.0 核心架构升级单元测试（纯逻辑快速单测，不依赖 GPU）：
1. verifier.py 动态重切与自由边界精修解耦测试（释放 LLM 微调边界权，同时维持链方向/显式序列/算术零幻觉防线）
2. bayesian_calibrator.py 有界 JS 散度、先验扣除、prior_bias 生效与相似度/熵自适应温度缩放测试
3. evidence_v6.py balanced_neg_scale 消除 PVS 阳性偏置测试
4. train_v6_1_hotfix.py DPO max_length=3072 契约检查
"""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np

from src.models.bayesian_calibrator import (
    AdaptiveTemperatureScaler,
    BayesianMultimodalFusion,
    EscalationPolicy,
    js_divergence,
)
from src.tools.verifier import verify_online
from src.v6_scaling.evidence_v6 import compute_pvs


def test_verifier_v7_allows_free_boundary_refinement(tmp_path: Path):
    """LLM 微调 (rna_start, rna_end) 且未输出旧 rna_seq 时不应触发 ERR_SEQ_MISMATCH，但翻转链方向或算错长度仍须拦截。"""
    fa = tmp_path / "refine.fa"
    seq = ("GGGAAACCCUUUGGGAAACCCUUUACGTACGT" * 25).replace("U", "T")[:800]
    fa.write_text(f">c1\n{seq}\n", encoding="utf-8")

    state = {
        "input_fasta": str(fa),
        "step1_protein": {"prelim_route": "IS110", "best_orf": {"start": 300, "end": 700, "strand": "+"}},
        "step2_dna_boundary": {"le_len": 250, "re_len": 40},
        "step3_rna_boundary": {
            "rna_start": 60,
            "rna_end": 260,
            "rna_len": 200,
            "rna_seq": seq[60:260].replace("T", "U"),
        },
    }

    # 1) LLM 将 5' 端向左精修 15 bp -> [45, 260), len=215，不应因旧 rna_seq 报 ERR_SEQ_MISMATCH
    refined_out = json.dumps({
        "is_valid_is": True,
        "assigned_route": "IS110",
        "contig_id": "c1",
        "strand": "+",
        "ncr_side": "LE",
        "rna_start": 45,
        "rna_end": 260,
        "rna_len": 215,
    })
    res = verify_online(state, f"```json\n{refined_out}\n```")
    assert "ERR_SEQ_MISMATCH" not in res["error_codes"]
    assert res.get("dynamic_resliced") is True

    # 2) 若自由精修同时翻转链方向（与 ORF 链冲突），仍须报 ERR_SEQ_MISMATCH
    bad_strand_out = refined_out.replace('"strand": "+"', '"strand": "-"')
    res_bad_strand = verify_online(state, f"```json\n{bad_strand_out}\n```")
    assert "ERR_SEQ_MISMATCH" in res_bad_strand["error_codes"]

    # 3) 若算错 rna_len（215 写成 200），仍须报 ERR_NUMERIC_HALLUCINATION
    bad_len_out = refined_out.replace('"rna_len": 215', '"rna_len": 200')
    res_bad_len = verify_online(state, f"```json\n{bad_len_out}\n```")
    assert "ERR_NUMERIC_HALLUCINATION" in res_bad_len["error_codes"]


def test_bayesian_v7_js_prior_correction_and_adaptive_temp():
    # 1) JS 散度严格有界于 [0, ln(2)]
    j = js_divergence(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    assert 0.0 <= j <= math.log(2.0) + 1e-6

    # 2) 自适应温度缩放：近源高同源锐利，远源低同源平滑
    adapt = AdaptiveTemperatureScaler(t_in=0.85, t_ood=1.65)
    t_near = adapt.effective_temperature(protein_pident=85.0, entropy_esm=0.05)
    t_far = adapt.effective_temperature(protein_pident=25.0, entropy_esm=0.80)
    assert t_near < 1.05
    assert t_far > 1.50
    assert t_far > t_near

    # 3) 2D CNN 先验校正 + prior_bias 生效 + modal_js 输出
    f_biased = BayesianMultimodalFusion(
        adaptive_scaler=adapt,
        prior_bias=[0.5, 0.0, 0.0],
        cnn2d_class_prior=[0.5, 0.25, 0.25],
        cnn2d_likelihood_power=0.7,
        use_js_divergence=True,
        policy=EscalationPolicy(entropy_threshold=0.65, modal_kl_threshold=0.35),
    )
    out = f_biased.fuse(
        esm2_probs={"OTHER_OR_NEG": 0.0, "IS110": 0.90, "IS1111": 0.10},
        ir_info={"found": False},
        le_len=210,
        re_len=40,
        cnn2d_probs={"FAKE_HAIRPIN": 0.10, "IS110_FOLD": 0.80, "IS1111_FOLD": 0.10},
        protein_pident=80.0,
    )
    assert 0.0 <= out["modal_js"] <= math.log(2.0) + 1e-4
    assert out["effective_temperature"] < 1.15
    assert out["recommended_route"] == "IS110"


def test_pvs_v7_removes_positive_bias_on_pseudogene():
    """在带 Pfam 命中的高假发夹灰区假基因上，balanced_neg_scale=True 应使合法 NEGATIVE 击败弱 POSITIVE。"""
    item = {
        "bayesian_fusion": {"posterior": {"OTHER_OR_NEG": 0.72, "IS110": 0.20, "IS1111": 0.08}},
        "step1": {"top_hmm_hits": [{"hmm_name": "DEDD_Tnp_IS110", "evalue": 1e-8}]},
        "step2": {"confidence": "low", "le_len": 180, "re_len": 50, "empty_site_hits": 0},
        "le_candidates": [{
            "rna_start": 100, "rna_end": 280, "source": "cnn1d_dilated",
            "bridge_fold_valid": False,
            "cnn2d_probs": {"FAKE_HAIRPIN": 0.85, "IS110_FOLD": 0.10, "IS1111_FOLD": 0.05},
            "tpn_metrics": {"tpn_total": 4},
            "bridge_fold_metrics": {"mfe_per_nt": -0.12},
        }],
        "re_candidates": [],
    }
    neg_out = json.dumps({"is_valid_is": False, "assigned_route": "NEGATIVE", "ncr_side": None, "rna_start": None, "rna_end": None, "rna_len": None})
    pos_out = json.dumps({"is_valid_is": True, "assigned_route": "IS110", "ncr_side": "LE", "rna_start": 100, "rna_end": 280, "rna_len": 180})
    ver_neg = {"passed": True, "reward": 2.0, "parsed": json.loads(neg_out)}
    ver_pos = {"passed": True, "reward": 3.5, "parsed": json.loads(pos_out)}

    # 旧版存在显著阳性偏置（即使 P_neg=0.72, P_fake=0.85，旧版仍偏向阳性）
    pvs_neg_v6 = compute_pvs(item, ver_neg, neg_out, balanced_neg_scale=False)
    pvs_pos_v6 = compute_pvs(item, ver_pos, pos_out, balanced_neg_scale=False)
    assert pvs_pos_v6 > pvs_neg_v6

    # v7.0 平衡标度下，高假发夹 + 高阴性后验的灰区假基因应由 NEGATIVE 胜出
    pvs_neg_v7 = compute_pvs(item, ver_neg, neg_out, balanced_neg_scale=True)
    pvs_pos_v7 = compute_pvs(item, ver_pos, pos_out, balanced_neg_scale=True)
    assert pvs_neg_v7 > pvs_pos_v7


def test_dpo_max_length_fixed_to_3072():
    from src.v6_scaling.train_v6_1_hotfix import run_v6_1_dpo

    sig = inspect.signature(run_v6_1_dpo)
    assert sig.parameters["max_length"].default >= 3072
