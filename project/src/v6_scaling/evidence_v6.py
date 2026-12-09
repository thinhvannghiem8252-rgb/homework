"""
IS-RNA-Scout v6.0 独立证据构建、后置亚型条件 2-mm IR 门控与无标签连续 PVS 评分引擎。
绝不覆写 v5.1 缓存文件（独立写入 results/v6_cache/）。
"""
from __future__ import annotations

import json
import math
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from Bio.Seq import Seq

from scripts.run_v5_benchmark import (
    COMPACT_DB,
    HMM_PATH,
    batch_esm2_score,
    compact_s2,
    orient_and_cnn1d_windows,
    ppo_refine_window,
)
from src.models.bayesian_calibrator import BayesianMultimodalFusion, EscalationPolicy
from src.models.cnn1d_boundary import BoundaryDilatedCNN1D
from src.models.cnn2d_bppm import BPPMNet2D, compute_bppm_matrix
from src.models.ppo_boundary_refiner import PPOBoundaryRefiner
from src.run_agent import (
    extract_candidate_rna_window,
    fold_rna_viennarna,
    run_step1_protein_scan,
)
from src.tools.dna_boundary_caller import (
    apply_subtype_conditional_ir_gate,
    run_is110_minimap2,
)
from src.tools.tpn_mechanistic_scorer import (
    build_donor_junction_dna,
    compute_tpn_and_halfmatch,
)
from src.tools.verifier import extract_strict_json

V6_CACHE_DIR = Path("results/v6_cache")


def load_v6_models(device: str | None = None) -> dict[str, Any]:
    """加载冻结的 v5.1 轻量化视觉/序列/强化学习与贝叶斯融合组件。"""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    temp_info = json.loads(Path("models/esm2_temp_scaler.json").read_text(encoding="utf-8"))
    emp_tables = json.loads(Path("models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    t_eff = max(float(temp_info["temperature"]), 1.6)
    policy = EscalationPolicy(entropy_threshold=0.68, modal_kl_threshold=1.10, max_local_retries_before_escalate=2)
    fusion = BayesianMultimodalFusion(temperature=t_eff, policy=policy, empirical_tables=emp_tables)

    cnn1d = BoundaryDilatedCNN1D(in_channels=4, hidden=64, dilations=(1, 2, 4, 8, 16), extra_embed_dim=0).to(dev)
    cnn1d.load_state_dict(torch.load("models/cnn1d_boundary_best.pt", map_location=dev))
    cnn1d.eval()

    cnn2d = BPPMNet2D(num_classes=3, in_channels=1).to(dev)
    cnn2d.load_state_dict(torch.load("models/cnn2d_bppm_best.pt", map_location=dev))
    cnn2d.eval()

    ppo = PPOBoundaryRefiner(device=dev)
    ppo.net.load_state_dict(torch.load("models/ppo_boundary_refiner_best.pt", map_location=dev))
    ppo.net.eval()

    return {
        "device": dev,
        "fusion": fusion,
        "cnn1d": cnn1d,
        "cnn2d": cnn2d,
        "ppo": ppo,
        "temp_info": temp_info,
        "t_eff": t_eff,
    }


def _apply_v6_ir_promotion_to_item(
    item: dict[str, Any],
    seq: str,
    cnn2d: BPPMNet2D,
    device: str,
) -> dict[str, Any]:
    """
    Phase 0 核心接线：在贝叶斯融合后执行后置亚型条件 2-mm IR 门控。
    若后验倾向 IS1111 (p_is1111 >= p_is110)，将 2-mm IR 提升为 RE 首要候选窗口；
    若倾向 IS110，严格拦截。绝不覆写已有空位或 0–1mm 高置信 IR。
    """
    out = json.loads(json.dumps(item))
    s1 = out["step1"]
    s2_raw = out["step2"]
    bayes = out["bayesian_fusion"]
    s2_v6 = apply_subtype_conditional_ir_gate(s2_raw, bayes.get("posterior"), seq=seq)
    out["step2"] = s2_v6

    if s2_v6.get("ir_gate_decision") == "promoted_2mm_ir_for_is1111" and s1.get("best_orf"):
        with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as tf:
            tf.write(f">{out['contig_id']}\n{seq}\n")
            tmp_fa = tf.name
        try:
            s3_ir2 = extract_candidate_rna_window(tmp_fa, s1, s2_v6, ncr_side="RE", search_window=260)
        finally:
            Path(tmp_fa).unlink(missing_ok=True)
        c2d_p = cnn2d.predict_probs(compute_bppm_matrix(s3_ir2["rna_seq"], size=128), device=device)
        s3_ir2["cnn2d_probs"] = c2d_p
        s3_ir2["source"] = "subterminal_ir_cond_2mm"
        # 插入 RE 候选列表首位（保留原有 1D CNN / 260 nt 候选作为备选）
        out["re_candidates"] = [s3_ir2] + list(out.get("re_candidates") or [])
        if s3_ir2.get("bridge_fold_valid") and float(c2d_p.get("FAKE_HAIRPIN", 1.0)) < 0.70:
            out.setdefault("ppo_refined_by_side", {})["RE"] = s3_ir2

    return out


def get_or_build_v6_gold_evidence(
    dataset_tag: str,
    tsv_path: Path,
    fa_path: Path,
    models: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """基于只读 v5.1 证据缓存生成独立 v6.0 证据缓存（含 Phase 0 亚型条件 2-mm IR 门控）。"""
    V6_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    v6_cache_p = V6_CACHE_DIR / f"v6_evidence_{dataset_tag}.json"
    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(fa_path), "fasta")}

    if v6_cache_p.exists():
        data = json.loads(v6_cache_p.read_text(encoding="utf-8"))
        return data, seqs

    v5_cache_p = Path(f"data/gold_standard/.v5_evidence_{dataset_tag}.json")
    if not v5_cache_p.exists():
        raise FileNotFoundError(f"缺少只读基线缓存 {v5_cache_p}，请确认 v5.1 缓存完整。")

    v5_data = json.loads(v5_cache_p.read_text(encoding="utf-8"))
    v6_data: dict[str, Any] = {}
    n_promoted, n_blocked = 0, 0
    for lid, item in v5_data.items():
        cid = item["contig_id"]
        seq = seqs[cid]
        new_item = _apply_v6_ir_promotion_to_item(item, seq, models["cnn2d"], models["device"])
        dec = new_item["step2"].get("ir_gate_decision")
        if dec == "promoted_2mm_ir_for_is1111":
            n_promoted += 1
        elif dec == "blocked_2mm_ir_for_is110":
            n_blocked += 1
        v6_data[lid] = new_item

    v6_cache_p.write_text(json.dumps(v6_data, ensure_ascii=False), encoding="utf-8")
    print(f"[v6 Evidence] Built {v6_cache_p} ({len(v6_data)} loci: 2mm_IR promoted={n_promoted}, blocked={n_blocked})")
    return v6_data, seqs


def precompute_v6_evidence_from_records(
    cache_name: str,
    records: list[dict[str, Any]],
    models: dict[str, Any],
    run_minimap2: bool = True,
) -> tuple[dict[str, Any], dict[str, str]]:
    """
    为任意位点记录列表（如 val_internal_60 或 300 条 Layer 2 RFT 池）构建标准 v6.0 完整多模态证据并缓存。
    """
    V6_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = V6_CACHE_DIR / f"v6_evidence_{cache_name}.json"
    seqs = {str(r["contig_id"]): str(r["seq"]).upper() for r in records}

    if cache_p.exists():
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if len(cached) == len(records) and all(str(r["locus_id"]) in cached for r in records):
            print(f"[v6 Evidence] Loaded cached {cache_p} ({len(cached)} loci)")
            return cached, seqs

    print(f"[v6 Evidence] Computing fresh v6.0 evidence for {cache_name} ({len(records)} loci)...")
    cnn1d, cnn2d, ppo, fusion, device = (
        models["cnn1d"],
        models["cnn2d"],
        models["ppo"],
        models["fusion"],
        models["device"],
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"v6ev_{cache_name}_"))
    raw: dict[str, Any] = {}
    aa_list: list[tuple[str, str]] = []

    for r in records:
        lid = str(r["locus_id"])
        cid = str(r["contig_id"])
        seq = str(r["seq"]).upper()
        fa_p = tmp_dir / f"{lid}.fa"
        fa_p.write_text(f">{cid}\n{seq}\n", encoding="utf-8")

        s1 = run_step1_protein_scan(str(fa_p), hmm_path=HMM_PATH, esm2_adapter=None)
        best_orf = s1.get("best_orf")
        aa = ""
        if best_orf:
            sub_dna = seq[best_orf["start"] : best_orf["end"]]
            if best_orf["strand"] == "-":
                sub_dna = str(Seq(sub_dna).reverse_complement())
            aa = str(Seq(sub_dna).translate()).rstrip("*")
        aa_list.append((lid, aa))

        if run_minimap2 and s1["prelim_route"] != "NEGATIVE" and best_orf:
            s2 = run_is110_minimap2(
                str(fa_p),
                COMPACT_DB,
                orf_start=best_orf["start"],
                orf_end=best_orf["end"],
                strand=best_orf["strand"],
                exclude_contigs={cid},
            )
        else:
            s2 = {"method": "skipped", "empty_site_hits": 0, "subterminal_ir": {"found": False, "ir_confidence": "none"}}

        raw[lid] = {
            "locus_id": lid,
            "contig_id": cid,
            "input_fasta": str(fa_p),
            "step1": s1,
            "step2": s2,
            "meta": {k: v for k, v in r.items() if k != "seq"},
        }

    probs = batch_esm2_score([aa for _, aa in aa_list])
    v6_out: dict[str, Any] = {}
    for (lid, _), pr in zip(aa_list, probs):
        item = raw[lid]
        s1, s2 = item["step1"], item["step2"]
        seq = seqs[item["contig_id"]]
        s1["esm2_probs"] = pr
        has_pfam = bool(s1.get("top_hmm_hits"))
        best_orf = s1.get("best_orf")

        le_cands, re_cands = [], []
        best_cnn2d = None
        if has_pfam and best_orf:
            orf_s, orf_e, strand = int(best_orf["start"]), int(best_orf["end"]), best_orf["strand"]
            for side, bag in [("LE", le_cands), ("RE", re_cands)]:
                s3_base = extract_candidate_rna_window(item["input_fasta"], s1, s2, ncr_side=side, search_window=260)
                s3_base["cnn2d_probs"] = cnn2d.predict_probs(compute_bppm_matrix(s3_base["rna_seq"], size=128), device=device)
                s3_base["source"] = s2.get("method", "window_260")
                bag.append(s3_base)

                c1_wins = orient_and_cnn1d_windows(cnn1d, seq, orf_s, orf_e, strand, side, device=device)
                if c1_wins:
                    w0 = c1_wins[0]
                    rs, re_pos = w0["rna_start"], w0["rna_end"]
                    raw_sl = seq[rs:re_pos]
                    rna_u = (str(Seq(raw_sl).reverse_complement()) if strand == "-" else raw_sl).replace("T", "U")
                    fres = fold_rna_viennarna(rna_u)
                    dj = build_donor_junction_dna(seq, min(rs, orf_s), max(re_pos, orf_e), tip_len=24)
                    tpn = compute_tpn_and_halfmatch(rna_u, fres["viennarna_dot_bracket"], dj, target_dna=None)
                    c2d_c1 = cnn2d.predict_probs(compute_bppm_matrix(rna_u, size=128), device=device)
                    bag.append({
                        "contig_id": item["contig_id"],
                        "strand": strand,
                        "rna_start": rs,
                        "rna_end": re_pos,
                        "rna_len": re_pos - rs,
                        "ncr_side": side,
                        "search_window": re_pos - rs,
                        "rna_seq": rna_u,
                        "tpn_metrics": tpn,
                        "cnn2d_probs": c2d_c1,
                        "cnn1d_score": w0["cnn1d_score"],
                        "source": "cnn1d_dilated",
                        **fres,
                    })

            best_le = max(le_cands, key=lambda c: 1.0 - c["cnn2d_probs"]["FAKE_HAIRPIN"])
            best_re = max(re_cands, key=lambda c: 1.0 - c["cnn2d_probs"]["FAKE_HAIRPIN"])
            best_cnn2d = best_le["cnn2d_probs"] if best_le["cnn2d_probs"]["IS110_FOLD"] >= best_re["cnn2d_probs"]["IS1111_FOLD"] else best_re["cnn2d_probs"]

        eff_le, eff_re = s2.get("le_len"), s2.get("re_len")
        if eff_le is None and has_pfam and le_cands and re_cands:
            c1_le = next((c for c in le_cands if c["source"] == "cnn1d_dilated"), le_cands[0])
            c1_re = next((c for c in re_cands if c["source"] == "cnn1d_dilated"), re_cands[0])
            if c1_le.get("cnn1d_score", 0) > c1_re.get("cnn1d_score", 0) + 0.08 and c1_le.get("bridge_fold_valid"):
                eff_le, eff_re = c1_le["rna_len"], 60
            elif c1_re.get("cnn1d_score", 0) > c1_le.get("cnn1d_score", 0) + 0.08 and c1_re.get("bridge_fold_valid"):
                eff_le, eff_re = 60, c1_re["rna_len"]

        bayes = fusion.fuse(
            esm2_probs=pr,
            ir_info=s2.get("subterminal_ir"),
            le_len=eff_le,
            re_len=eff_re,
            cnn2d_probs=best_cnn2d,
            has_pfam_hit=has_pfam,
        )
        item["bayesian_fusion"] = bayes
        item["le_candidates"] = le_cands
        item["re_candidates"] = re_cands
        item["ppo_refined_by_side"] = {}

        if ppo is not None and has_pfam and best_orf:
            orf_s, orf_e, strand = int(best_orf["start"]), int(best_orf["end"]), best_orf["strand"]
            for side, bag in [("LE", le_cands), ("RE", re_cands)]:
                if not bag:
                    continue
                init_c = bag[0] if s2.get("confidence") == "subterminal_ir_high_conf" else next((c for c in bag if c["source"] == "cnn1d_dilated"), bag[0])
                rs, re_pos = ppo_refine_window(ppo, cnn1d, seq, orf_s, orf_e, strand, side, int(init_c["rna_start"]), int(init_c["rna_end"]), device=device)
                raw_sl = seq[rs:re_pos]
                rna_u = (str(Seq(raw_sl).reverse_complement()) if strand == "-" else raw_sl).replace("T", "U")
                fres = fold_rna_viennarna(rna_u)
                dj = build_donor_junction_dna(seq, min(rs, orf_s), max(re_pos, orf_e), tip_len=24)
                tpn = compute_tpn_and_halfmatch(rna_u, fres["viennarna_dot_bracket"], dj, target_dna=None)
                c2d_p = cnn2d.predict_probs(compute_bppm_matrix(rna_u, size=128), device=device)
                if c2d_p["FAKE_HAIRPIN"] < 0.70 and fres["bridge_fold_valid"]:
                    item["ppo_refined_by_side"][side] = {
                        "contig_id": item["contig_id"],
                        "strand": strand,
                        "rna_start": rs,
                        "rna_end": re_pos,
                        "rna_len": re_pos - rs,
                        "ncr_side": side,
                        "search_window": re_pos - rs,
                        "rna_seq": rna_u,
                        "tpn_metrics": tpn,
                        "cnn2d_probs": c2d_p,
                        "source": "ppo_refined",
                        **fres,
                    }
                else:
                    item["ppo_refined_by_side"][side] = init_c

        v6_out[lid] = _apply_v6_ir_promotion_to_item(item, seq, cnn2d, device)

    cache_p.write_text(json.dumps(v6_out, ensure_ascii=False), encoding="utf-8")
    print(f"[v6 Evidence] Saved {cache_p} ({len(v6_out)} loci)")
    return v6_out, seqs


def pick_best_window_v6(item: dict[str, Any], side: str, use_ppo: bool = True) -> dict[str, Any]:
    """
    v6.0 窗口选择器：
    - 空位命中、高置信 0–1mm IR 或后置放行的条件 2-mm IR（限 RE 侧）存在且折叠有效时，直接保留精确 DNA 边界坐标；
    - 否则若启用 PPO，返回 PPO 精修后的 1D CNN 窗口。
    """
    bag = item["le_candidates"] if side == "LE" else item["re_candidates"]
    if not bag:
        return {"status": "not_applicable_negative"}
    s2 = item["step2"]
    conf = s2.get("confidence")
    if conf in ("high", "medium", "subterminal_ir_high_conf"):
        if bag[0].get("bridge_fold_valid"):
            return bag[0]
    if side == "RE" and conf == "subterminal_ir_cond_2mm":
        ir2 = next((c for c in bag if c.get("source") == "subterminal_ir_cond_2mm"), bag[0])
        if ir2.get("bridge_fold_valid"):
            return ir2
    if use_ppo and side in item.get("ppo_refined_by_side", {}):
        return item["ppo_refined_by_side"][side]
    c1 = next((c for c in bag if c.get("source") == "cnn1d_dilated" and c.get("bridge_fold_valid")), None)
    return c1 if c1 is not None else bag[0]


def build_v6_payload_and_state(
    item: dict[str, Any],
    seq: str,
    side: str,
    use_ppo: bool = True,
    attempt: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """构建标准 v5.1/v6.0 紧凑多假设 JSON 输入负载及对应的 verifier state。"""
    s1, s2, bayes = item["step1"], item["step2"], item["bayesian_fusion"]
    route_rec = bayes["recommended_route"]
    has_pfam = bool(s1.get("top_hmm_hits"))
    s3_view = pick_best_window_v6(item, side, use_ppo=use_ppo) if has_pfam else {"status": "not_applicable_negative"}
    alt_side = "RE" if side == "LE" else "LE"
    alt_view = pick_best_window_v6(item, alt_side, use_ppo=use_ppo) if has_pfam else {"status": "not_applicable_negative"}

    s3_compact = (
        {"status": "not_applicable_negative"}
        if s3_view.get("status") == "not_applicable_negative"
        else {
            "contig_id": s3_view.get("contig_id"),
            "strand": s3_view.get("strand"),
            "ncr_side": s3_view.get("ncr_side"),
            "rna_start": s3_view.get("rna_start"),
            "rna_end": s3_view.get("rna_end"),
            "rna_len": s3_view.get("rna_len"),
            "mfe_kcal_mol": s3_view.get("mfe_kcal_mol"),
            "bridge_fold_valid": s3_view.get("bridge_fold_valid"),
            "cnn2d_probs": s3_view.get("cnn2d_probs"),
            "tpn_tier": (s3_view.get("tpn_metrics") or {}).get("edit_potential_tier"),
            "tpn_bp": (s3_view.get("tpn_metrics") or {}).get("tpn_total"),
            "source": s3_view.get("source"),
        }
    )
    alt_compact = (
        {"status": "not_applicable_negative"}
        if alt_view.get("status") == "not_applicable_negative"
        else {
            "ncr_side": alt_side,
            "rna_start": alt_view.get("rna_start"),
            "rna_end": alt_view.get("rna_end"),
            "rna_len": alt_view.get("rna_len"),
            "mfe_kcal_mol": alt_view.get("mfe_kcal_mol"),
            "bridge_fold_valid": alt_view.get("bridge_fold_valid"),
            "cnn2d_probs": alt_view.get("cnn2d_probs"),
            "tpn_tier": (alt_view.get("tpn_metrics") or {}).get("edit_potential_tier"),
            "tpn_bp": (alt_view.get("tpn_metrics") or {}).get("tpn_total"),
            "source": alt_view.get("source"),
        }
    )

    s2_c = compact_s2(s2)
    if s2.get("ir_gate_decision"):
        s2_c["ir_gate_decision"] = s2["ir_gate_decision"]

    payload = {
        "attempt": attempt,
        "step1_protein": {
            "n_orfs": s1["n_orfs"],
            "best_orf": s1["best_orf"],
            "top2_orfs": [
                {"id": o.get("orf_id"), "s": o.get("start"), "e": o.get("end"), "str": o.get("strand"), "ev": o.get("hmm_evalue")}
                for o in s1.get("top_orfs", [])[:2]
            ],
            "top_hmm_hits": s1.get("top_hmm_hits", [])[:2],
            "catalytic_motifs": s1.get("catalytic_motifs"),
            "esm2_probs": bayes["posterior"],
            "esm2_raw": s1.get("esm2_probs"),
            "prelim_route": route_rec,
        },
        "bayesian_fusion": {
            "posterior": bayes["posterior"],
            "recommended_route": bayes["recommended_route"],
            "entropy": bayes["entropy_total"],
            "modal_kl": bayes["modal_kl"],
        },
        "step2_dna_boundary": s2_c,
        "step3_rna_boundary": s3_compact,
        "alt_flank": alt_compact,
    }

    state = {
        "contig_seqs": {item["contig_id"]: seq},
        "step1_protein": s1,
        "step2_dna_boundary": s2,
        "step3_rna_boundary": s3_view,
        "alt_step3_rna_boundary": alt_view,
    }
    return payload, state


def align_state_for_verification(
    item: dict[str, Any],
    base_state: dict[str, Any],
    raw_output: str,
) -> dict[str, Any]:
    """
    若模型合法选择了 payload 中提供的对侧 alt_flank 真实候选窗口，将 verifier 校验用的
    step3_rna_boundary 对齐到该候选窗口，防止因沿用主侧翼 rna_seq/cnn2d 而误报 ERR_SEQ_MISMATCH。
    """
    parsed = extract_strict_json(raw_output)
    if not isinstance(parsed, dict) or not parsed.get("is_valid_is"):
        return base_state
    p_side = parsed.get("ncr_side")
    p_s, p_e = parsed.get("rna_start"), parsed.get("rna_end")
    if p_side not in ("LE", "RE") or not isinstance(p_s, int) or not isinstance(p_e, int):
        return base_state

    pool = list(item.get("le_candidates" if p_side == "LE" else "re_candidates") or [])
    ppo_c = (item.get("ppo_refined_by_side") or {}).get(p_side)
    if isinstance(ppo_c, dict):
        pool.append(ppo_c)
    for cand in pool:
        if cand.get("rna_start") == p_s and cand.get("rna_end") == p_e:
            aligned = dict(base_state)
            aligned["step3_rna_boundary"] = cand
            return aligned
    return base_state


def compute_pvs(
    item: dict[str, Any],
    ver: dict[str, Any],
    raw_output: str,
    vote_frac: float = 0.0,
    balanced_neg_scale: bool = False,
) -> float:
    """
    无标签连续过程验证分（Process Verification Score, PVS）：
    彻底打破 verify_online 离散 reward 并列平局，严格只依赖工具可观测证据，零真值泄露。
    v7.0 新增 balanced_neg_scale=True 模式：消除合法阳性与合法阴性之间 ~2.5 分的基线偏置，
    使灰区假基因能够在公平标度下由贝叶斯后验与假发夹概率裁决。
    """
    parsed = ver.get("parsed") or extract_strict_json(raw_output)
    if not ver.get("passed") or not isinstance(parsed, dict):
        return round(-10.0 + float(ver.get("reward", -3.0)), 6)

    bayes = item["bayesian_fusion"]
    post = bayes.get("posterior") or {}
    s1 = item["step1"]
    s2 = item["step2"]
    has_pfam = bool(s1.get("top_hmm_hits"))

    pred_route = str(parsed.get("assigned_route", "NEGATIVE"))
    post_key = "OTHER_OR_NEG" if pred_route == "NEGATIVE" else pred_route
    p_bayes = max(float(post.get(post_key, post.get(pred_route, 1e-4)) or 1e-4), 1e-4)
    bayes_term = 0.65 * math.log(p_bayes)

    base_ver_reward = float(ver.get("reward", 0.0))
    if not parsed.get("is_valid_is") or pred_route == "NEGATIVE":
        fake_scores = []
        poor_fold_fracs = []
        for bag in (item.get("le_candidates") or [], item.get("re_candidates") or []):
            for c in bag:
                fp = (c.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN")
                if fp is not None:
                    fake_scores.append(float(fp))
                if c.get("bridge_fold_valid") is not None:
                    poor_fold_fracs.append(0.0 if c.get("bridge_fold_valid") else 1.0)
        mean_fake = float(np.mean(fake_scores)) if fake_scores else 1.0
        mean_poor_fold = float(np.mean(poor_fold_fracs)) if poor_fold_fracs else 0.5
        if balanced_neg_scale:
            # 对齐合法阳性基线（将合法阴性 reward 对齐到 3.5，并引入假发夹与低折叠对称物理项）
            base_ver_reward = max(base_ver_reward, 3.5)
            rna_term = 1.35 * mean_fake + 0.35 * mean_poor_fold
            tpn_term = 0.0
            mfe_term = 0.0
            coord_bonus = 0.55 if not has_pfam else 0.20 * mean_fake
        else:
            rna_term = mean_fake
            tpn_term = 0.0
            mfe_term = 0.0
            coord_bonus = 0.35 if not has_pfam else 0.0
    else:
        p_side = parsed.get("ncr_side")
        p_s, p_e = parsed.get("rna_start"), parsed.get("rna_end")
        pool = list(item.get("le_candidates" if p_side == "LE" else "re_candidates") or [])
        ppo_c = (item.get("ppo_refined_by_side") or {}).get(p_side)
        if isinstance(ppo_c, dict):
            pool.append(ppo_c)
        matched = next((c for c in pool if c.get("rna_start") == p_s and c.get("rna_end") == p_e), None)
        if matched is None and pool:
            matched = pool[0]

        cnn2d_p = (matched or {}).get("cnn2d_probs") or {}
        subtype_fold_key = "IS110_FOLD" if pred_route == "IS110" else "IS1111_FOLD"
        rna_term = (1.0 - float(cnn2d_p.get("FAKE_HAIRPIN", 0.5))) + 0.35 * float(cnn2d_p.get(subtype_fold_key, 0.0))
        tpn_total = float(((matched or {}).get("tpn_metrics") or {}).get("tpn_total", 0.0) or 0.0)
        tpn_term = 0.15 * min(tpn_total / 16.0, 1.5)
        mfe_nt = abs(float(((matched or {}).get("bridge_fold_metrics") or {}).get("mfe_per_nt", 0.0) or 0.0))
        mfe_term = 0.20 * min(mfe_nt, 0.5)
        src = str((matched or {}).get("source", ""))
        coord_bonus = 0.25 if (
            matched is not None
            and matched.get("rna_start") == p_s
            and matched.get("rna_end") == p_e
            and (
                s2.get("confidence") in ("high", "medium", "subterminal_ir_high_conf", "subterminal_ir_cond_2mm")
                or "subterminal_ir" in src
                or "minimap2" in src
            )
        ) else 0.0
        # 经典亚型-极性一致先验（IS110->LE, IS1111->RE），除非空位实测显式反转侧翼长度
        le_l = s2.get("le_len")
        re_l = s2.get("re_len")
        empty_hits = int(s2.get("empty_site_hits", 0) or 0)
        if empty_hits > 0 and le_l is not None and re_l is not None:
            canonical_side = "LE" if int(le_l) >= int(re_l) else "RE"
        else:
            canonical_side = "LE" if pred_route == "IS110" else "RE"
        polarity_bonus = 0.35 if p_side == canonical_side else -0.15

    vote_term = 0.30 * float(vote_frac)
    if not parsed.get("is_valid_is") or pred_route == "NEGATIVE":
        polarity_bonus = 0.0
    pvs = base_ver_reward + bayes_term + rna_term + tpn_term + mfe_term + coord_bonus + polarity_bonus + vote_term
    return round(float(pvs), 6)


def select_best_of_k(
    item: dict[str, Any],
    samples: list[dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    """从前 k 条单角色采样中利用无标签连续 PVS + 投票自洽选出最优裁决。"""
    sub = samples[:k]
    votes: Counter = Counter()
    for s in sub:
        p = s["verification"].get("parsed")
        if s["verification"].get("passed") and isinstance(p, dict):
            votes[(p.get("assigned_route"), p.get("ncr_side"))] += 1
    total_valid = max(sum(votes.values()), 1)

    best_idx = 0
    best_pvs = -1e9
    scored = []
    for i, s in enumerate(sub):
        p = s["verification"].get("parsed")
        vf = (votes[(p.get("assigned_route"), p.get("ncr_side"))] / total_valid) if (s["verification"].get("passed") and isinstance(p, dict)) else 0.0
        pvs = compute_pvs(item, s["verification"], s["raw_output"], vote_frac=vf)
        scored.append({"idx": i, "pvs": pvs, "passed": bool(s["verification"].get("passed")), "vote_frac": round(vf, 4)})
        if pvs > best_pvs:
            best_pvs = pvs
            best_idx = i

    chosen = sub[best_idx]
    return {
        "chosen_idx": best_idx,
        "pvs": best_pvs,
        "candidates_pvs": scored,
        "raw_output": chosen["raw_output"],
        "verification": chosen["verification"],
        "step3_snapshot": chosen["step3_snapshot"],
    }


def load_val60_records_with_seq() -> list[dict[str, Any]]:
    """
    为 data/rlvr/val_internal_60.jsonl 还原真实 DNA 序列（从 Layer 2 FASTA 池匹配），
    专供 Phase 1/2 冒烟测试与 Dual-Brain 阈值校准，严格隔离 Layer 3 / Layer 3b。
    """
    seq_by_id: dict[str, str] = {}
    for fa in [
        Path("data/layer2/l2_rlvr_clean.fna"),
        Path("data/layer2/l2_is1111_supp.fa"),
        Path("data/layer2/l2_hard_negatives.fa"),
    ]:
        if fa.exists():
            for rec in SeqIO.parse(str(fa), "fasta"):
                seq_by_id[rec.id] = str(rec.seq).upper()

    cid_map: dict[str, str] = {}
    for tsv in [
        Path("data/layer2/l2_rlvr_clean.tsv"),
        Path("data/layer2/l2_is1111_supp.tsv"),
        Path("data/layer2/l2_hard_negatives.tsv"),
    ]:
        if tsv.exists():
            df = pd.read_csv(tsv, sep="\t")
            if "locus_id" in df.columns and "contig_id" in df.columns:
                for _, row in df.iterrows():
                    cid_map[str(row["locus_id"])] = str(row["contig_id"])

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line in Path("data/rlvr/val_internal_60.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        lid = str(obj["locus_id"])
        if lid in seen_ids:
            continue
        seq = seq_by_id.get(lid) or seq_by_id.get(cid_map.get(lid, ""))
        if not seq:
            continue
        seen_ids.add(lid)
        gt_raw = obj.get("ground_truth_states")
        gt = json.loads(gt_raw) if isinstance(gt_raw, str) else (gt_raw or {})
        cls = str(obj.get("class_label") or gt.get("assigned_route") or "NEGATIVE")
        records.append({
            "locus_id": lid,
            "contig_id": lid,
            "seq": seq,
            "gt_subtype": cls,
            "gt_side": gt.get("expected_fix_ncr_side") or ("LE" if cls == "IS110" else ("RE" if cls == "IS1111" else "NONE")),
            "gt_state": gt,
        })
    return records
