"""
IS-RNA-Scout v7.1 Phase B — 门控通过后的自动化扩量零泄露蒸馏 + 本地 7B 微调 + 双脑评测管线。

阶段流程：
  1) build_pool:   构建扩容零泄露候选池（放宽 IS1111 至 8-mer < 0.80, FAKE < 0.50，保留全部 29 条双域假基因），
                   强制 MMseqs2 蛋白 >=30% / 核酸 >=80% 双重零泄露审计（断言 0/0 重叠 Layer 3 & Layer 3b）；
  2) prep_profiles: 用 Layer 2 校准锁定的 build_v7_1_fusion + multi_orf_evidence + 确定性束搜索预计算全袋；
  3) distill:      用通过门控的 v7.1 全袋双侧反事实云端教师执行 K=2 拒绝采样（含 ESM-2 >= 0.85 护栏与严格 GT 对齐），
                   导出高质量 SFT (data/v7_1_distill_sft.jsonl) 与高对比 DPO (data/v7_1_distill_dpo.jsonl)；
  4) train:        分进程执行 3-epoch completion_only_loss=True SFT + max_length=3072 (eval=15%) DPO；
  5) eval_local:   在 Dev / Diagnostic Layer 3 (50) 与 Layer 3b (30) 上评测 v7.1-Local-7B 与 v7.1-Dual-Brain。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from Bio import SeqIO

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v5_datasets_and_layer3b import run_mmseqs_overlap
from scripts.run_v5_benchmark import compute_v5_metrics
from src.tools.verifier import extract_strict_json, verify_online
from src.v6_scaling.eval_v6_final import Local7BV6Runner, count_schema_errors
from src.v6_scaling.evidence_v6 import (
    get_or_build_v6_gold_evidence,
    load_v6_models,
    load_val60_records_with_seq,
    precompute_v6_evidence_from_records,
)
from src.v6_scaling.run_phase3_polish_and_stats import _kmer_jaccard
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl, load_done_ids
from src.v7_agent.counterfactual_judge import (
    V7_1_CF_SYSTEM_PROMPT,
    build_counterfactual_packet,
    build_counterfactual_user_msg,
    decide_escalation_v7_1,
    materialize_counterfactual_action,
    run_v7_1_locus,
)
from src.v7_agent.multi_orf_evidence import (
    DEFAULT_CALIBRATION_PATH,
    build_v7_1_fusion,
    build_v7_1_multi_orf_profiles,
    select_best_nollm_v7_1_locus,
)

OUT_DIR = ROOT / "results/v7_1_eval"
V71_POOL_JSONL = ROOT / "data/v7_1_distill_pool.jsonl"
V71_AUDIT_JSON = ROOT / "logs/v7_1_distill_pool_leakage_audit.json"
V71_PROFILES_CACHE = ROOT / "results/v6_cache/v7_1_pool_profiles.json"
V71_RAW_JSONL = OUT_DIR / "v7_1_distill_raw.jsonl"
V71_SFT_JSONL = ROOT / "data/v7_1_distill_sft.jsonl"
V71_SFT_BAL_JSONL = ROOT / "data/v7_1_distill_sft_balanced.jsonl"
V71_DPO_JSONL = ROOT / "data/v7_1_distill_dpo.jsonl"
V71_SFT_DIR = str(ROOT / "models/deepseek_r1_7b_v7_1_sft")
V71_DPO_DIR = str(ROOT / "models/deepseek_r1_7b_v7_1_dpo")


def _seq_hash(seq: str) -> str:
    return hashlib.sha1(seq.upper().encode("utf-8")).hexdigest()[:16]


def build_v7_1_expanded_pool(
    max_scale1k_pos: int = 420,
    max_scale1k_pseudogene: int = 220,
) -> list[dict[str, Any]]:
    """
    构建 v7.1 扩量零泄露池：
    - 对 IS1111 放宽至 8-mer < 0.80 且 FAKE_HAIRPIN < 0.50、TPN >= 6（显著补足少数类 IS1111 样本量）；
    - 对 IS110 保持 8-mer < 0.70 且 FAKE_HAIRPIN < 0.45、TPN >= 8；
    - 保留全部合格双域失活假基因（含全部 29+ 难阴性）。
    """
    val60_recs = load_val60_records_with_seq()
    seen_ids: set[str] = {r["locus_id"] for r in val60_recs}
    seen_hashes: set[str] = {_seq_hash(r["seq"]) for r in val60_recs}
    candidates: list[dict[str, Any]] = []

    # 1. 继承 v6_rft_pool_300（全部标记来源与精确边界）
    v6_pool_p = ROOT / "data/v6_rft_pool_300.jsonl"
    if v6_pool_p.exists():
        for ln in v6_pool_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            lid = str(r["locus_id"])
            h = _seq_hash(r["seq"])
            if lid in seen_ids or h in seen_hashes:
                continue
            r.setdefault("from_v6_pool300", True)
            seen_ids.add(lid)
            seen_hashes.add(h)
            candidates.append(r)

    # 2. Layer 2 剩余补充样本（l2_is1111_supp, l2_rlvr_clean, l2_hard_negatives）
    supp_fa = ROOT / "data/layer2/l2_is1111_supp.fa"
    if supp_fa.exists():
        s_seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(supp_fa), "fasta")}
        s_aa = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(ROOT / "data/layer2/l2_is1111_supp.faa"), "fasta")}
        df_s = pd.read_csv(ROOT / "data/layer2/l2_is1111_supp.tsv", sep="\t")
        for _, row in df_s.iterrows():
            lid = str(row["locus_id"])
            seq = s_seqs.get(lid) or s_seqs.get(str(row["contig_id"]))
            if not seq:
                continue
            h = _seq_hash(seq)
            if lid in seen_ids or h in seen_hashes:
                continue
            seen_ids.add(lid)
            seen_hashes.add(h)
            candidates.append({
                "locus_id": lid, "contig_id": lid, "seq": seq, "aa": s_aa.get(lid, ""),
                "gt_subtype": "IS1111", "gt_side": str(row.get("true_ncr_side", "RE")),
                "gt_strand": str(row.get("strand", "+")),
                "gt_rna_start": int(row["true_rna_start"]) if pd.notna(row.get("true_rna_start")) else None,
                "gt_rna_end": int(row["true_rna_end"]) if pd.notna(row.get("true_rna_end")) else None,
                "gt_rna_len": int(row["true_rna_len"]) if pd.notna(row.get("true_rna_len")) else None,
                "has_exact_boundary": pd.notna(row.get("true_rna_start")),
                "source": "l2_is1111_supp_extra",
            })

    clean_fa = ROOT / "data/layer2/l2_rlvr_clean.fna"
    if clean_fa.exists():
        c_seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(clean_fa), "fasta")}
        c_aa = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(ROOT / "data/layer2/l2_rlvr_clean.faa"), "fasta")}
        df_c = pd.read_csv(ROOT / "data/layer2/l2_rlvr_clean.tsv", sep="\t")
        for _, row in df_c.iterrows():
            lid = str(row["locus_id"])
            seq = c_seqs.get(lid) or c_seqs.get(str(row["contig_id"]))
            if not seq:
                continue
            h = _seq_hash(seq)
            if lid in seen_ids or h in seen_hashes:
                continue
            route = str(row.get("prelim_route", "IS110")).upper()
            if route not in ("IS110", "IS1111"):
                continue
            seen_ids.add(lid)
            seen_hashes.add(h)
            candidates.append({
                "locus_id": lid, "contig_id": lid, "seq": seq, "aa": c_aa.get(lid, ""),
                "gt_subtype": route, "gt_side": "LE" if route == "IS110" else "RE",
                "gt_strand": str(row.get("strand", "+")),
                "gt_rna_start": None, "gt_rna_end": None, "gt_rna_len": None,
                "has_exact_boundary": False, "source": "l2_rlvr_clean_extra",
            })

    neg_fa = ROOT / "data/layer2/l2_hard_negatives.fa"
    if neg_fa.exists():
        n_seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(neg_fa), "fasta")}
        df_n = pd.read_csv(ROOT / "data/layer2/l2_hard_negatives.tsv", sep="\t")
        for _, row in df_n.iterrows():
            lid = str(row["locus_id"])
            seq = n_seqs.get(lid) or n_seqs.get(str(row["contig_id"]))
            if not seq:
                continue
            h = _seq_hash(seq)
            if lid in seen_ids or h in seen_hashes:
                continue
            seen_ids.add(lid)
            seen_hashes.add(h)
            candidates.append({
                "locus_id": lid, "contig_id": lid, "seq": seq, "aa": "",
                "gt_subtype": "NEGATIVE", "gt_side": "NONE", "gt_strand": "+",
                "gt_rna_start": None, "gt_rna_end": None, "gt_rna_len": None,
                "has_exact_boundary": False,
                "neg_type": str(row.get("neg_type", "Non_IS110_Prokaryotic")),
                "source": "l2_hard_neg_extra",
            })

    # 3. 978 跨门库高置信阳性（IS1111 放宽阈值补充多样性）+ 双域假基因难阴性
    s1k_dir = ROOT / "results/v6_1_scale_1000"
    s1k_data = ROOT / "data/ncbi_scale_1000"
    if (s1k_dir / "scale1k_cloud_bon5_dual.jsonl").exists() and (s1k_data / "scale_dual_candidates.fna").exists():
        df_s1k = pd.read_csv(s1k_data / "scale_dual_candidates.tsv", sep="\t")
        row_by_id = {str(r["locus_id"]): r for r in df_s1k.to_dict(orient="records")}
        s1k_fna = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(s1k_data / "scale_dual_candidates.fna"), "fasta")}
        s1k_faa = {rec.id: str(rec.seq).upper().replace("*", "") for rec in SeqIO.parse(str(s1k_data / "scale_dual_candidates.faa"), "fasta")}
        loc_map = {str(o["locus_id"]): o for o in (json.loads(l) for l in (s1k_dir / "scale1k_local7b_dual.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
        cld_map = {str(o["locus_id"]): o for o in (json.loads(l) for l in (s1k_dir / "scale1k_cloud_bon5_dual.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

        s1k_110_pool: list[dict[str, Any]] = []
        s1k_1111_pool: list[dict[str, Any]] = []
        s1k_pseudo_pool: list[dict[str, Any]] = []

        for lid, rr in row_by_id.items():
            seq = s1k_fna.get(lid, "")
            aa = s1k_faa.get(lid, "")
            if not seq or len(aa) < 120:
                continue
            h = _seq_hash(seq)
            if lid in seen_ids or h in seen_hashes:
                continue
            fin = cld_map.get(lid) or loc_map.get(lid)
            if not fin:
                continue
            parsed = fin.get("parsed") or {}
            rt = str(parsed.get("assigned_route", "NEGATIVE")).upper()
            s3 = fin.get("s3_summary") or {}
            fake_p = float((s3.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0))
            fold_ok = bool(s3.get("bridge_fold_valid"))
            tpn_m = s3.get("tpn_metrics") or {}
            tpn_bp = int(tpn_m.get("tpn_total", 0) or 0)
            real_tgt = bool(tpn_m.get("real_empty_site_target_used"))
            loc_rt = str(((loc_map.get(lid) or {}).get("parsed") or {}).get("assigned_route", "")).upper()

            if bool(parsed.get("is_valid_is")) and rt == "IS1111" and bool(fin.get("passed")) and fold_ok and fake_p < 0.50 and tpn_bp >= 6:
                if real_tgt or (loc_rt == rt) or (fake_p < 0.35):
                    pri = (3 if real_tgt else 0) + (2 if rr.get("domain") == "archaea" else 0) + (1.0 - fake_p)
                    s1k_1111_pool.append({
                        "_pri": pri, "locus_id": lid, "contig_id": lid, "seq": seq, "aa": aa,
                        "gt_subtype": "IS1111", "gt_side": str(parsed.get("ncr_side", "RE")),
                        "gt_strand": str(parsed.get("strand", rr.get("strand", "+"))),
                        "gt_rna_start": int(parsed["rna_start"]) if isinstance(parsed.get("rna_start"), int) else None,
                        "gt_rna_end": int(parsed["rna_end"]) if isinstance(parsed.get("rna_end"), int) else None,
                        "gt_rna_len": int(parsed["rna_len"]) if isinstance(parsed.get("rna_len"), int) else None,
                        "has_exact_boundary": bool(real_tgt),
                        "source": "scale1k_is1111_relaxed" if not real_tgt else "scale1k_4gate_dualloop",
                    })
            elif bool(parsed.get("is_valid_is")) and rt == "IS110" and bool(fin.get("passed")) and fold_ok and fake_p < 0.45 and tpn_bp >= 8:
                if real_tgt or (loc_rt == rt) or (fake_p < 0.25):
                    pri = (3 if real_tgt else 0) + (2 if rr.get("domain") == "archaea" else 0) + (1.0 - fake_p)
                    s1k_110_pool.append({
                        "_pri": pri, "locus_id": lid, "contig_id": lid, "seq": seq, "aa": aa,
                        "gt_subtype": "IS110", "gt_side": str(parsed.get("ncr_side", "LE")),
                        "gt_strand": str(parsed.get("strand", rr.get("strand", "+"))),
                        "gt_rna_start": int(parsed["rna_start"]) if isinstance(parsed.get("rna_start"), int) else None,
                        "gt_rna_end": int(parsed["rna_end"]) if isinstance(parsed.get("rna_end"), int) else None,
                        "gt_rna_len": int(parsed["rna_len"]) if isinstance(parsed.get("rna_len"), int) else None,
                        "has_exact_boundary": bool(real_tgt),
                        "source": "scale1k_4gate_dualloop" if real_tgt else "scale1k_4gate_consensus",
                    })
            elif (not fold_ok or fake_p >= 0.72) and (not bool(fin.get("passed")) or fake_p >= 0.75):
                s1k_pseudo_pool.append({
                    "_pri": fake_p, "locus_id": lid, "contig_id": lid, "seq": seq, "aa": aa,
                    "gt_subtype": "NEGATIVE", "gt_side": "NONE", "gt_strand": str(rr.get("strand", "+")),
                    "gt_rna_start": None, "gt_rna_end": None, "gt_rna_len": None,
                    "has_exact_boundary": False,
                    "neg_type": "DualPfam_RNA_Dead_Pseudogene",
                    "source": "scale1k_dual_pfam_pseudogene",
                })

        # 优先放行 IS1111（8-mer < 0.80 放宽），再补 IS110（8-mer < 0.70）
        s1k_1111_pool.sort(key=lambda x: x["_pri"], reverse=True)
        kept_1111_aas: list[str] = []
        n_pos_added = 0
        for item in s1k_1111_pool:
            if n_pos_added >= max_scale1k_pos:
                break
            if any(_kmer_jaccard(item["aa"], prev, k=8) >= 0.80 for prev in kept_1111_aas):
                continue
            kept_1111_aas.append(item["aa"])
            item.pop("_pri", None)
            seen_ids.add(item["locus_id"])
            seen_hashes.add(_seq_hash(item["seq"]))
            candidates.append(item)
            n_pos_added += 1

        s1k_110_pool.sort(key=lambda x: x["_pri"], reverse=True)
        kept_110_aas: list[str] = []
        for item in s1k_110_pool:
            if n_pos_added >= max_scale1k_pos:
                break
            if any(_kmer_jaccard(item["aa"], prev, k=8) >= 0.70 for prev in kept_110_aas):
                continue
            kept_110_aas.append(item["aa"])
            item.pop("_pri", None)
            seen_ids.add(item["locus_id"])
            seen_hashes.add(_seq_hash(item["seq"]))
            candidates.append(item)
            n_pos_added += 1

        # 假基因保留（8-mer < 0.80，确保完整覆盖全部 29+ 难阴性双域假基因）
        s1k_pseudo_pool.sort(key=lambda x: x["_pri"], reverse=True)
        kept_neg_aas: list[str] = []
        n_neg_added = 0
        for item in s1k_pseudo_pool:
            if n_neg_added >= max_scale1k_pseudogene:
                break
            if any(_kmer_jaccard(item["aa"], prev, k=8) >= 0.80 for prev in kept_neg_aas):
                continue
            kept_neg_aas.append(item["aa"])
            item.pop("_pri", None)
            seen_ids.add(item["locus_id"])
            seen_hashes.add(_seq_hash(item["seq"]))
            candidates.append(item)
            n_neg_added += 1

    # 4. MMseqs2 双重零泄露硬隔离（Layer 3 50 & Layer 3b 30）
    tmp_dir = ROOT / "data/_tmp_v71_audit"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cand_nuc = tmp_dir / "v71_cands.fna"
    cand_prot = tmp_dir / "v71_cands.faa"
    with cand_nuc.open("w", encoding="utf-8") as fn, cand_prot.open("w", encoding="utf-8") as fp:
        for r in candidates:
            fn.write(f">{r['locus_id']}\n{r['seq']}\n")
            if len(r.get("aa", "")) >= 30:
                fp.write(f">{r['locus_id']}\n{r['aa']}\n")

    gold_targets = [
        ("l3_50", ROOT / "data/gold_standard/gold_standard_proteins.faa", ROOT / "data/gold_standard/gold_standard_elements.fna"),
        ("l3b_30", ROOT / "data/gold_standard/layer3b_prospective_30_proteins.faa", ROOT / "data/gold_standard/layer3b_prospective_30_elements.fna"),
    ]
    leaked_ids: set[str] = set()
    pre_audit: dict[str, int] = {}
    for tag, g_prot, g_nuc in gold_targets:
        lp = run_mmseqs_overlap(cand_prot, g_prot, f"v71cand_vs_{tag}_p", 0.3, is_nuc=False)
        ln = run_mmseqs_overlap(cand_nuc, g_nuc, f"v71cand_vs_{tag}_n", 0.8, is_nuc=True)
        pre_audit[f"dropped_{tag}_prot"] = len(lp)
        pre_audit[f"dropped_{tag}_nuc"] = len(ln)
        leaked_ids |= lp | ln

    clean_pool = [r for r in candidates if r["locus_id"] not in leaked_ids]
    final_nuc = tmp_dir / "v71_final.fna"
    final_prot = tmp_dir / "v71_final.faa"
    with final_nuc.open("w", encoding="utf-8") as fn, final_prot.open("w", encoding="utf-8") as fp:
        for r in clean_pool:
            fn.write(f">{r['locus_id']}\n{r['seq']}\n")
            if len(r.get("aa", "")) >= 30:
                fp.write(f">{r['locus_id']}\n{r['aa']}\n")

    audit: dict[str, Any] = {"n_raw_candidates": len(candidates), "n_final_clean": len(clean_pool), "pre_filter_dropped": pre_audit}
    for tag, g_prot, g_nuc in gold_targets:
        lp = run_mmseqs_overlap(final_prot, g_prot, f"v71final_vs_{tag}_p", 0.3, is_nuc=False)
        ln = run_mmseqs_overlap(final_nuc, g_nuc, f"v71final_vs_{tag}_n", 0.8, is_nuc=True)
        audit[f"final_vs_{tag}_prot_ge30"] = len(lp)
        audit[f"final_vs_{tag}_nuc_ge80"] = len(ln)
        assert len(lp) == 0 and len(ln) == 0, f"ZERO-LEAKAGE VIOLATION against {tag}: {lp} / {ln}"

    audit["class_counts"] = dict(Counter(r["gt_subtype"] for r in clean_pool))
    audit["source_counts"] = dict(Counter(r["source"] for r in clean_pool))
    audit["zero_leakage_passed"] = True

    V71_POOL_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with V71_POOL_JSONL.open("w", encoding="utf-8") as f:
        for r in clean_pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    V71_AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    V71_AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v7.1 Build Pool DONE] n_final_clean={len(clean_pool)} | classes={audit['class_counts']}", flush=True)
    return clean_pool


def prepare_v7_1_pool_profiles(calib_path: Path = DEFAULT_CALIBRATION_PATH) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, str]]:
    """为 v7.1 蒸馏池全量计算（或读取缓存）多拷贝 ORF + 确定性边界束搜索候选袋。"""
    pool = [json.loads(l) for l in V71_POOL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    seqs = {r["contig_id"]: r["seq"] for r in pool}
    models = load_v6_models()
    emp_tables = json.loads((ROOT / "models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    fusion = build_v7_1_fusion(emp_tables=emp_tables, calib_path=calib_path)

    ev: dict[str, Any] = {}
    r300_p = ROOT / "results/v6_cache/v6_evidence_rft_pool_300.json"
    if r300_p.exists():
        ev.update(json.loads(r300_p.read_text(encoding="utf-8")))
    s1k_p = ROOT / "results/v6_1_scale_1000/scale1k_evidence_dual.json"
    if s1k_p.exists():
        ev.update(json.loads(s1k_p.read_text(encoding="utf-8")))
    v7_pool_ev_p = ROOT / "results/v6_cache/v6_evidence_v7_pool.json"
    if v7_pool_ev_p.exists():
        ev.update(json.loads(v7_pool_ev_p.read_text(encoding="utf-8")))
    v71_extra_ev_p = ROOT / "results/v6_cache/v6_evidence_v7_1_pool_extra.json"
    if v71_extra_ev_p.exists():
        ev.update(json.loads(v71_extra_ev_p.read_text(encoding="utf-8")))

    missing_recs = [r for r in pool if r["locus_id"] not in ev]
    if missing_recs:
        print(f"[v7.1 Prep Profiles] Computing Step1/2 evidence for {len(missing_recs)} new pool entries...", flush=True)
        ev_extra, _ = precompute_v6_evidence_from_records("v7_1_pool_extra", missing_recs, models, run_minimap2=True)
        ev.update(ev_extra)

    profiles_map: dict[str, list[dict[str, Any]]] = {}
    if V71_PROFILES_CACHE.exists():
        profiles_map = json.loads(V71_PROFILES_CACHE.read_text(encoding="utf-8"))

    missing_p = [r for r in pool if r["locus_id"] not in profiles_map]
    if missing_p:
        print(f"[v7.1 Prep Profiles] Running Multi-ORF + Boundary Beam Search on {len(missing_p)} pool items...", flush=True)
        t0 = time.perf_counter()
        tmp_fa_dir = ROOT / "data/_tmp_v71_fa"
        tmp_fa_dir.mkdir(parents=True, exist_ok=True)
        for idx, r in enumerate(missing_p, 1):
            lid = str(r["locus_id"])
            it = dict(ev[lid])
            it["contig_id"] = str(r["contig_id"])
            if not it.get("input_fasta") or not Path(str(it["input_fasta"])).exists():
                fp = tmp_fa_dir / f"{lid}.fa"
                fp.write_text(f">{r['contig_id']}\n{r['seq']}\n", encoding="utf-8")
                it["input_fasta"] = str(fp)
            profiles_map[lid] = build_v7_1_multi_orf_profiles(
                item=it,
                seq=r["seq"],
                cnn1d=models["cnn1d"],
                cnn2d=models["cnn2d"],
                ppo=models["ppo"],
                fusion=fusion,
                device=models["device"],
                max_orfs=3,
            )
            if idx % 50 == 0 or idx == len(missing_p):
                print(f"  [Prep {idx}/{len(missing_p)}] elapsed={time.perf_counter() - t0:.1f}s", flush=True)
                V71_PROFILES_CACHE.parent.mkdir(parents=True, exist_ok=True)
                tmp_cache = V71_PROFILES_CACHE.with_suffix(".tmp")
                tmp_cache.write_text(json.dumps(profiles_map, ensure_ascii=False), encoding="utf-8")
                tmp_cache.replace(V71_PROFILES_CACHE)
        V71_PROFILES_CACHE.parent.mkdir(parents=True, exist_ok=True)
        V71_PROFILES_CACHE.write_text(json.dumps(profiles_map, ensure_ascii=False), encoding="utf-8")

    return pool, profiles_map, seqs


def _ensure_v7_1_think_wrap(raw_output: str, max_think_chars: int = 900) -> str:
    """规范化 DeepSeek 输出格式为 `<think>...</think>\\n```json...``` `，对齐 R1 聊天模板与 DPO 截断边界。"""
    s = raw_output.strip()
    if "<think>" in s and "</think>" in s:
        head, tail = s.split("</think>", 1)
        think_body = head.split("<think>", 1)[-1].strip()
        if len(think_body) > max_think_chars:
            think_body = think_body[:max_think_chars].rstrip() + "..."
        return f"<think>\n{think_body}\n</think>\n{tail.strip()}"
    if "```json" in s:
        pre, post = s.split("```json", 1)
        pre_c = pre.strip() or "综合全袋物理证据与反事实检验完成三假设评估。"
        if len(pre_c) > max_think_chars:
            pre_c = pre_c[:max_think_chars].rstrip() + "..."
        return f"<think>\n{pre_c}\n</think>\n```json\n{post.lstrip()}"
    parsed = extract_strict_json(s)
    if isinstance(parsed, dict):
        return "<think>\n完成 H1/H2/H0 反事实评估与校验。\n</think>\n```json\n" + json.dumps(parsed, ensure_ascii=False) + "\n```"
    return f"<think>\n完成反事实评估。\n</think>\n{s}"


def _calc_iou(ps: int, pe: int, ts: int, te: int) -> float:
    inter = max(0, min(pe, te) - max(ps, ts))
    union = max(1, max(pe, te) - min(ps, ts))
    return inter / union


def _judge_cf_teacher_sample(meta: dict[str, Any], ver: dict[str, Any]) -> dict[str, Any]:
    """判定教师轨迹是否同时满足物理校验、ESM-2 护栏、真值亚型/极性及精确边界 IoU (>=0.45)。"""
    if not ver.get("passed"):
        codes = ver.get("error_codes") or []
        return {"strict_passed": False, "reason": f"verifier_failed:{','.join(codes)}", "iou": 0.0}
    p = ver.get("parsed") or {}
    gt_rt = str(meta["gt_subtype"]).upper()
    pred_rt = str(p.get("assigned_route", "NEGATIVE")).upper() if p.get("is_valid_is") else "NEGATIVE"
    if pred_rt != gt_rt:
        return {"strict_passed": False, "reason": f"route_mismatch:{pred_rt}!={gt_rt}", "iou": 0.0}
    if gt_rt == "NEGATIVE":
        return {"strict_passed": True, "reason": "ok_neg", "iou": 1.0}
    gt_side = str(meta.get("gt_side") or ("LE" if gt_rt == "IS110" else "RE"))
    if str(p.get("ncr_side")) != gt_side:
        return {"strict_passed": False, "reason": f"side_mismatch:{p.get('ncr_side')}!={gt_side}", "iou": 0.0}
    iou = 1.0
    if meta.get("has_exact_boundary") and meta.get("gt_rna_start") is not None and meta.get("gt_rna_end") is not None:
        ps, pe = p.get("rna_start"), p.get("rna_end")
        if isinstance(ps, int) and isinstance(pe, int):
            iou = _calc_iou(ps, pe, int(meta["gt_rna_start"]), int(meta["gt_rna_end"]))
        else:
            iou = 0.0
        if iou < 0.45:
            return {"strict_passed": False, "reason": f"low_iou:{iou:.3f}", "iou": round(iou, 4)}
    return {"strict_passed": True, "reason": "ok_pos", "iou": round(iou, 4)}


def run_v7_1_cf_distillation(
    k: int = 2,
    min_interval: float = 0.45,
    calib_path: Path = DEFAULT_CALIBRATION_PATH,
) -> dict[str, Any]:
    """
    用 v7.1 全袋双侧反事实云端教师对零泄露扩量池运行 K-路拒绝采样，
    对齐 V7_1_CF_SYSTEM_PROMPT 格式生成高质量 SFT 与高对比 DPO 训练集。
    """
    pool, profiles_map, seqs = prepare_v7_1_pool_profiles(calib_path=calib_path)
    models = load_v6_models()
    client = SafeDeepSeekClient(min_interval=min_interval, timeout=90.0, max_retries=6)
    done_ids = load_done_ids(V71_RAW_JSONL)
    tmp_fa_dir = ROOT / "data/_tmp_v71_fa"
    tmp_fa_dir.mkdir(parents=True, exist_ok=True)

    print(f"[v7.1 Distill] Pool={len(pool)} | already_done={len(done_ids)} | k={k}", flush=True)
    for idx, meta in enumerate(pool, 1):
        lid = str(meta["locus_id"])
        if lid in done_ids:
            continue
        profiles = profiles_map[lid]
        cid = str((profiles[0].get("contig_id") if profiles else None) or meta["contig_id"])
        seq = seqs[str(meta["contig_id"])]
        fa_p = tmp_fa_dir / f"{lid}.fa"
        if not fa_p.exists() or not fa_p.read_text(encoding="utf-8").startswith(f">{cid}\n"):
            fa_p.write_text(f">{cid}\n{seq}\n", encoding="utf-8")
        packet, cand_lookup = build_counterfactual_packet(lid, cid, len(seq), profiles)
        user_msg = build_counterfactual_user_msg(packet)

        # 对无 Pfam 命中的明显阴性对照用 k=1 节省预算，其余阳性/多拷贝/假基因用 k_eff=k 生成 DPO 对比对
        has_any_pfam = any(bool(p["step1"].get("top_hmm_hits")) for p in profiles)
        k_eff = 1 if (meta["gt_subtype"] == "NEGATIVE" and not has_any_pfam) else k

        candidates: list[dict[str, Any]] = []
        for k_i in range(k_eff):
            msgs = [{"role": "system", "content": V7_1_CF_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
            res_c = client.chat_with_meta(msgs, temperature=0.20 + 0.35 * k_i, max_tokens=1300)
            raw_txt = res_c["text"]
            parsed = extract_strict_json(raw_txt)
            _, _, ver, _ = materialize_counterfactual_action(
                seq=seq, contig_id=cid, input_fasta=str(fa_p),
                profiles=profiles, cand_lookup=cand_lookup, parsed=parsed,
                raw_output=raw_txt, cnn2d=models["cnn2d"], device=models["device"],
            )
            jd = _judge_cf_teacher_sample(meta, ver)
            candidates.append({"k_idx": k_i, "raw_output": raw_txt, "verification": ver, "judge": jd})

        # 若首轮未过或存在未通过校验样本且正样本需要自修复示例，收集 1 条修复轮轨迹
        repair_msg_pair = None
        first_failed = next((c for c in candidates if not c["verification"].get("passed")), None)
        if first_failed is not None:
            ver_f = first_failed["verification"]
            rep_msgs = [
                {"role": "system", "content": V7_1_CF_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": first_failed["raw_output"]},
                {
                    "role": "user",
                    "content": (
                        f"[VERIFIER_OR_GUARDRAIL_FAILED] error_codes={ver_f.get('error_codes')} "
                        f"hints={ver_f.get('repair_hints')}。\n请严格遵守 ESM-2 护栏与候选袋边界范围，"
                        "重新输出包含 H1/H2/H0 评估与唯一合法 ```json``` 的修正裁决。"
                    ),
                },
            ]
            rep_res = client.chat_with_meta(rep_msgs, temperature=0.0, max_tokens=1300)
            rep_raw = rep_res["text"]
            rep_parsed = extract_strict_json(rep_raw)
            _, _, rep_ver, _ = materialize_counterfactual_action(
                seq=seq, contig_id=cid, input_fasta=str(fa_p),
                profiles=profiles, cand_lookup=cand_lookup, parsed=rep_parsed,
                raw_output=rep_raw, cnn2d=models["cnn2d"], device=models["device"],
            )
            rep_jd = _judge_cf_teacher_sample(meta, rep_ver)
            if rep_jd["strict_passed"]:
                repair_msg_pair = {
                    "locus_id": lid,
                    "gt_subtype": meta["gt_subtype"],
                    "gt_side": meta.get("gt_side", "NONE"),
                    "is_repair_turn": True,
                    "iou": rep_jd["iou"],
                    "messages": rep_msgs + [{"role": "assistant", "content": rep_raw}],
                }

        append_jsonl(V71_RAW_JSONL, {
            "locus_id": lid,
            "gt_subtype": meta["gt_subtype"],
            "gt_side": meta.get("gt_side", "NONE"),
            "source": meta.get("source", "v7_1"),
            "user_msg": user_msg,
            "candidates": candidates,
            "repair_sft": repair_msg_pair,
        })
        if idx % 50 == 0 or idx == len(pool):
            print(f"  [Distill {idx}/{len(pool)}] calls={client.total_calls} 429s={client.total_429}", flush=True)

    # 汇总导出 v7_1_distill_sft.jsonl 与 v7_1_distill_dpo.jsonl
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    cls_sft: Counter[str] = Counter()
    cls_dpo: Counter[str] = Counter()

    for ln in V71_RAW_JSONL.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        cands = rec["candidates"]
        passed = [c for c in cands if c["judge"]["strict_passed"]]
        failed = [c for c in cands if not c["judge"]["strict_passed"]]
        if passed:
            best = max(passed, key=lambda c: (float(c["judge"]["iou"]), -len(c["raw_output"])))
            chosen_fmt = _ensure_v7_1_think_wrap(best["raw_output"])
            sft_rows.append({
                "locus_id": rec["locus_id"],
                "gt_subtype": rec["gt_subtype"],
                "gt_side": rec["gt_side"],
                "is_repair_turn": False,
                "iou": best["judge"]["iou"],
                "messages": [
                    {"role": "system", "content": V7_1_CF_SYSTEM_PROMPT},
                    {"role": "user", "content": rec["user_msg"]},
                    {"role": "assistant", "content": chosen_fmt},
                ],
            })
            cls_sft[rec["gt_subtype"]] += 1
            if failed:
                rej = failed[0]
                dpo_rows.append({
                    "locus_id": rec["locus_id"],
                    "gt_subtype": rec["gt_subtype"],
                    "reject_reason": rej["judge"]["reason"],
                    "prompt": [
                        {"role": "system", "content": V7_1_CF_SYSTEM_PROMPT},
                        {"role": "user", "content": rec["user_msg"]},
                    ],
                    "chosen": [{"role": "assistant", "content": chosen_fmt}],
                    "rejected": [{"role": "assistant", "content": _ensure_v7_1_think_wrap(rej["raw_output"])}],
                })
                cls_dpo[rec["gt_subtype"]] += 1
        if isinstance(rec.get("repair_sft"), dict):
            rep_cp = dict(rec["repair_sft"])
            rep_msgs_cp = list(rep_cp["messages"])
            rep_msgs_cp[-1] = {"role": "assistant", "content": _ensure_v7_1_think_wrap(rep_msgs_cp[-1]["content"])}
            rep_cp["messages"] = rep_msgs_cp
            sft_rows.append(rep_cp)
            cls_sft[f"{rec['gt_subtype']}_REPAIR"] += 1

    V71_SFT_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n", encoding="utf-8")
    V71_DPO_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + "\n", encoding="utf-8")
    stats = {"n_sft": len(sft_rows), "sft_breakdown": dict(cls_sft), "n_dpo": len(dpo_rows), "dpo_breakdown": dict(cls_dpo), "client": client.stats()}
    print("[v7.1 Distill Summary]", json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    return stats


def _balance_v7_1_sft(raw_path: Path, out_path: Path, ratio_cap: float = 1.35) -> Path:
    rows = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_cls: dict[str, list[dict[str, Any]]] = {"IS110": [], "IS1111": [], "NEGATIVE": []}
    for r in rows:
        gt = str(r.get("gt_subtype", "NEGATIVE")).upper()
        if gt in by_cls:
            by_cls[gt].append(r)
    non_empty = [len(v) for v in by_cls.values() if v]
    min_cls = min(non_empty) if non_empty else 1
    cap = max(min_cls, int(round(min_cls * ratio_cap)))
    rng = random.Random(42)
    bal: list[dict[str, Any]] = []
    for k, lst in by_cls.items():
        # 优先保留精确边界及自修复轨迹
        lst.sort(key=lambda x: (1 if x.get("is_repair_turn") else 0, float(x.get("iou", 0.0))), reverse=True)
        head = lst[:cap]
        if len(lst) > cap:
            tail = lst[cap:]
            rng.shuffle(tail)
            bal.extend(head)
        else:
            bal.extend(lst)
    rng.shuffle(bal)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bal) + "\n", encoding="utf-8")
    print(f"[v7.1 SFT Balance] raw={len(rows)} -> balanced={len(bal)} (cap={cap}, per_cls={ {k: min(len(v), cap) for k, v in by_cls.items()} })", flush=True)
    return out_path


def _run_v7_1_sft_exec() -> None:
    """独立 CUDA 子进程入口：3-epoch completion_only_loss=True SFT（max_length=3072）。"""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    from src.v6_scaling.train_v6_1_hotfix import BASE_MODEL, _format_r1_completion

    rows = [json.loads(l) for l in V71_SFT_BAL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    recs, skipped = [], 0
    for r in rows:
        msgs = r["messages"]
        ptxt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        ctxt = _format_r1_completion(msgs[-1]["content"], ptxt.endswith("<think>\n"))
        if len(tok.encode(ptxt + ctxt, add_special_tokens=False)) > 3040:
            skipped += 1
            continue
        recs.append({"prompt": ptxt, "completion": ctxt})
    print(f"[v7.1 SFT] records={len(recs)} skipped_long={skipped}", flush=True)
    ds = Dataset.from_list(recs)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map={"": 0}, dtype=torch.bfloat16, local_files_only=True
    )
    base.config.use_cache = False
    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    cfg = SFTConfig(
        output_dir=V71_SFT_DIR, num_train_epochs=3, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=1.2e-4, warmup_steps=5,
        lr_scheduler_type="cosine", max_length=3072, packing=False, completion_only_loss=True,
        optim="adamw_8bit", bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=5,
        save_strategy="no", report_to="none", seed=42,
    )
    tr = SFTTrainer(model=base, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    tr.train()
    tr.save_model(V71_SFT_DIR)
    tok.save_pretrained(V71_SFT_DIR)
    (ROOT / "logs/v7_1_sft_metrics.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in tr.state.log_history if "loss" in x) + "\n",
        encoding="utf-8",
    )


def _run_v7_1_dpo_exec() -> None:
    """独立 CUDA 子进程入口：精确逐序列前向 SFT-Anchored DPO（max_length=3072, eval_ratio=0.15，峰值显存减半零 OOM）。"""
    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.v6_scaling.train_v6_1_hotfix import BASE_MODEL, _format_r1_completion

    dpo_max_len = 3072
    beta = 0.1
    grad_accum = 8
    lr = 2e-5

    rows = [json.loads(l) for l in V71_DPO_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(V71_SFT_DIR, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    recs, skipped = [], 0
    for r in rows:
        ptxt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        chosen = _format_r1_completion(r["chosen"][0]["content"], ptxt.endswith("<think>\n"))
        rejected = _format_r1_completion(r["rejected"][0]["content"], ptxt.endswith("<think>\n"))
        p_ids = tok.encode(ptxt, add_special_tokens=False)
        c_ids = tok.encode(chosen, add_special_tokens=False) + [tok.eos_token_id]
        r_ids = tok.encode(rejected, add_special_tokens=False) + [tok.eos_token_id]
        if max(len(p_ids) + len(c_ids), len(p_ids) + len(r_ids)) > dpo_max_len:
            skipped += 1
            continue
        recs.append({"p_ids": p_ids, "c_ids": c_ids, "r_ids": r_ids})

    rng = random.Random(42)
    rng.shuffle(recs)
    n_eval = max(2, int(round(len(recs) * 0.15))) if len(recs) >= 10 else 0
    eval_recs = recs[:n_eval]
    train_recs = recs[n_eval:]
    print(f"[v7.1 DPO] train={len(train_recs)} eval={len(eval_recs)} skipped_long={skipped} max_length={dpo_max_len}", flush=True)

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map={"": 0}, dtype=torch.bfloat16, local_files_only=True,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, V71_SFT_DIR, is_trainable=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _seq_completion_logp(m: Any, p_ids: list[int], comp_ids: list[int], requires_grad: bool) -> torch.Tensor:
        full = torch.tensor([p_ids + comp_ids], dtype=torch.long, device="cuda")
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        with ctx:
            logits = m(input_ids=full).logits[0, len(p_ids) - 1 : -1, :]
            target = full[0, len(p_ids) :]
            # 分块计算 log_softmax 避免整条长序列 fp32 logits 峰值占满显存
            chunk = 256
            total_lp = torch.zeros((), device="cuda", dtype=torch.float32)
            for st in range(0, len(comp_ids), chunk):
                ed = min(st + chunk, len(comp_ids))
                l_sub = logits[st:ed].float()
                lp = F.log_softmax(l_sub, dim=-1)
                total_lp = total_lp + lp.gather(-1, target[st:ed].unsqueeze(-1)).squeeze(-1).sum()
            return total_lp

    # 1) 预计算 SFT 参考模型 logp（零副本显存开销）
    model.eval()
    for rec in train_recs + eval_recs:
        rec["ref_c"] = float(_seq_completion_logp(model, rec["p_ids"], rec["c_ids"], requires_grad=False).item())
        rec["ref_r"] = float(_seq_completion_logp(model, rec["p_ids"], rec["r_ids"], requires_grad=False).item())
    torch.cuda.empty_cache()

    def _eval_split(split_recs: list[dict[str, Any]]) -> dict[str, float]:
        if not split_recs:
            return {}
        model.eval()
        losses, margins, accs = [], [], []
        for rec in split_recs:
            pi_c = _seq_completion_logp(model, rec["p_ids"], rec["c_ids"], requires_grad=False).item()
            pi_r = _seq_completion_logp(model, rec["p_ids"], rec["r_ids"], requires_grad=False).item()
            rc = beta * (pi_c - rec["ref_c"])
            rr = beta * (pi_r - rec["ref_r"])
            margin = rc - rr
            loss_v = -F.logsigmoid(torch.tensor(margin)).item()
            losses.append(loss_v)
            margins.append(margin)
            accs.append(1.0 if margin > 0 else 0.0)
        return {
            "eval_loss": round(float(sum(losses) / len(losses)), 4),
            "eval_reward_margin": round(float(sum(margins) / len(margins)), 4),
            "eval_reward_accuracy": round(float(sum(accs) / len(accs)), 4),
        }

    pre_eval = _eval_split(eval_recs)
    print("[v7.1 DPO Pre-Eval]", json.dumps(pre_eval, ensure_ascii=False), flush=True)

    # 2) 1-epoch 逐序列梯度累积 DPO（单次仅 1 条序列，零 OOM）
    opt = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    opt.zero_grad()
    log_hist: list[dict[str, Any]] = []
    running_loss, running_margin, running_acc, step_n = 0.0, 0.0, 0.0, 0

    for idx, rec in enumerate(train_recs, 1):
        pi_c = _seq_completion_logp(model, rec["p_ids"], rec["c_ids"], requires_grad=True)
        pi_r = _seq_completion_logp(model, rec["p_ids"], rec["r_ids"], requires_grad=True)
        margin = beta * ((pi_c - rec["ref_c"]) - (pi_r - rec["ref_r"]))
        loss = -F.logsigmoid(margin) / grad_accum
        loss.backward()
        running_loss += float((-F.logsigmoid(margin)).item())
        running_margin += float(margin.item())
        running_acc += 1.0 if float(margin.item()) > 0 else 0.0
        step_n += 1
        if idx % grad_accum == 0 or idx == len(train_recs):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            entry = {
                "step": len(log_hist) + 1,
                "loss": round(running_loss / step_n, 4),
                "margin": round(running_margin / step_n, 4),
                "acc": round(running_acc / step_n, 4),
            }
            log_hist.append(entry)
            print(f"  [DPO step {entry['step']}] {entry}", flush=True)
            running_loss, running_margin, running_acc, step_n = 0.0, 0.0, 0.0, 0

    post_eval = _eval_split(eval_recs)
    print("[v7.1 DPO Post-Eval]", json.dumps(post_eval, ensure_ascii=False), flush=True)

    Path(V71_DPO_DIR).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(V71_DPO_DIR)
    tok.save_pretrained(V71_DPO_DIR)
    rep = {
        "n_train": len(train_recs),
        "n_eval": len(eval_recs),
        "skipped_long": skipped,
        "max_length": dpo_max_len,
        "beta": beta,
        "pre_eval_metrics": pre_eval,
        "eval_metrics": post_eval,
        "log_history": log_hist,
    }
    (ROOT / "logs/v7_1_training_summary.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[v7.1 DPO DONE] saved ->", V71_DPO_DIR, flush=True)


def run_v7_1_train_isolated() -> None:
    """用独立 CUDA 子进程依次执行 3-epoch completion_only SFT 与 max_length=3072 DPO（防 16GB A40 显存碎片 OOM）。"""
    _balance_v7_1_sft(V71_SFT_JSONL, V71_SFT_BAL_JSONL)
    subprocess.run([sys.executable, __file__, "--stage", "_exec_sft"], cwd=str(ROOT), check=True)

    dpo_rows = [ln for ln in V71_DPO_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(dpo_rows) < 6:
        print(f"[v7.1 DPO] Pairs={len(dpo_rows)} too small, copying SFT adapter to DPO path cleanly.", flush=True)
        import shutil
        if Path(V71_DPO_DIR).exists():
            shutil.rmtree(V71_DPO_DIR)
        shutil.copytree(V71_SFT_DIR, V71_DPO_DIR)
        return
    subprocess.run([sys.executable, __file__, "--stage", "_exec_dpo"], cwd=str(ROOT), check=True)


def eval_v7_1_local_and_dual_brain(calib_path: Path = DEFAULT_CALIBRATION_PATH) -> dict[str, Any]:
    """在 Dev/Diagnostic Layer 3 (50) & Layer 3b (30) 上评测 v7.1-Local-7B 与 v7.1-Dual-Brain。"""
    models = load_v6_models()
    emp_tables = json.loads((ROOT / "models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    fusion = build_v7_1_fusion(emp_tables=emp_tables, calib_path=calib_path)
    runner = Local7BV6Runner(V71_DPO_DIR, default_max_new_tokens=900)
    fallback_client: SafeDeepSeekClient | None = None

    out_summary: dict[str, Any] = {
        "version": "v7.1_phase_b_local_and_dual_brain",
        "eval_split_status": "Dev / Diagnostic",
        "adapter": V71_DPO_DIR,
        "datasets": {},
    }

    for tag, tsv_p, fa_p in [
        ("layer3_50", ROOT / "data/gold_standard/gold_standard_50.tsv", ROOT / "data/gold_standard/gold_standard_50.fa"),
        ("layer3b_30", ROOT / "data/gold_standard/layer3b_prospective_30.tsv", ROOT / "data/gold_standard/layer3b_prospective_30.fa"),
    ]:
        df = pd.read_csv(tsv_p, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence(tag, tsv_p, fa_p, models)
        prof_p = OUT_DIR / f"v7_1_profiles_{tag}.json"
        if prof_p.exists():
            profiles_map = json.loads(prof_p.read_text(encoding="utf-8"))
        else:
            profiles_map = {
                str(r["locus_id"]): build_v7_1_multi_orf_profiles(
                    ev[str(r["locus_id"])], seqs[ev[str(r["locus_id"])]["contig_id"]],
                    models["cnn1d"], models["cnn2d"], models["ppo"], fusion, models["device"], max_orfs=3,
                )
                for _, r in df.iterrows()
            }

        # 读取 Phase A Selective Cloud 结果，用于无冗余算双脑融合（仅 Selective 触发位点上云）
        sel_p = OUT_DIR / f"v7_1_selective_cf_bon3_{tag}.jsonl"
        sel_map = {
            str(o["locus_id"]): o
            for o in (json.loads(l) for l in sel_p.read_text(encoding="utf-8").splitlines() if l.strip())
        } if sel_p.exists() else {}

        local_recs: list[dict[str, Any]] = []
        dual_recs: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            lid = str(row["locus_id"])
            it = ev[lid]
            cid = it["contig_id"]
            seq = seqs[cid]
            profiles = profiles_map[lid]
            packet, cand_lookup = build_counterfactual_packet(lid, cid, len(seq), profiles)
            user_msg = (
                "请对以下位点的全部候选 ORF（含 LE Top-3 与 RE Top-3 完整物理折叠袋，无长原始序列）"
                "分别评估 H1(IS110-LE)、H2(IS1111-RE) 与 H0(NEGATIVE) 假设并做出反事实裁决：\n"
                + json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
            )
            msgs = [{"role": "system", "content": V7_1_CF_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
            t0 = time.perf_counter()
            attempts = []
            last_o_idx = 0
            for att in range(2):
                raw_txt = runner.generate(msgs, max_new_tokens=900)
                parsed = extract_strict_json(raw_txt)
                o_idx, _, ver, _ = materialize_counterfactual_action(
                    seq=seq, contig_id=cid, input_fasta=it["input_fasta"],
                    profiles=profiles, cand_lookup=cand_lookup, parsed=parsed,
                    raw_output=raw_txt, cnn2d=models["cnn2d"], device=models["device"],
                )
                last_o_idx = o_idx
                attempts.append({"attempt": att, "raw_output": raw_txt, "verification": ver})
                if ver.get("passed"):
                    break
                msgs.append({"role": "assistant", "content": raw_txt})
                msgs.append({
                    "role": "user",
                    "content": (
                        f"[VERIFIER_OR_GUARDRAIL_FAILED] error_codes={ver.get('error_codes')} "
                        f"hints={ver.get('repair_hints')}。请修正后重新输出完整 JSON。"
                    ),
                })

            fin_ver = attempts[-1]["verification"]
            loc_rec = {
                "locus_id": lid,
                "dataset": tag,
                "brain_used": "local_7b",
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "n_attempts": len(attempts),
                "orf_idx_used": last_o_idx,
                "final_verification": fin_ver,
                "attempts": attempts,
            }
            local_recs.append(loc_rec)

            # Dual-Brain 级联判决：与 Selective 一致的升级条件（高熵/JS冲突/多拷贝/本地7B未过校验）才上云
            esc_flag, _ = decide_escalation_v7_1(profiles, fin_ver, cloud_mode="selective")
            if esc_flag:
                if lid in sel_map and sel_map[lid].get("cloud_escalated"):
                    d_rec = dict(sel_map[lid])
                    d_rec["brain_used"] = "cloud_escalated"
                else:
                    if fallback_client is None:
                        fallback_client = SafeDeepSeekClient(min_interval=0.5, timeout=90.0, max_retries=6)
                    d_rec = run_v7_1_locus(
                        locus_id=lid, contig_id=cid, seq=seq, input_fasta=it["input_fasta"],
                        profiles=profiles, cnn2d=models["cnn2d"], device=models["device"],
                        client=fallback_client, cloud_mode="all", n_bon=3,
                    )
                    d_rec["brain_used"] = "cloud_escalated"
                dual_recs.append(d_rec)
            else:
                dual_recs.append(loc_rec)

        (OUT_DIR / f"v7_1_local_7b_{tag}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in local_recs) + "\n", encoding="utf-8")
        (OUT_DIR / f"v7_1_dual_brain_{tag}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dual_recs) + "\n", encoding="utf-8")

        m_loc = compute_v5_metrics(df, local_recs)
        m_loc["schema_error_counts"] = count_schema_errors(local_recs)
        m_dual = compute_v5_metrics(df, dual_recs)
        out_summary["datasets"][tag] = {
            "v7_1_local_7b": {k: v for k, v in m_loc.items() if k != "per_locus_positive_boundary"},
            "v7_1_dual_brain": {k: v for k, v in m_dual.items() if k != "per_locus_positive_boundary"},
        }

    runner.close()
    out_p = OUT_DIR / "v7_1_phase_b_summary.json"
    out_p.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[v7.1 Phase B EVAL DONE] ->", out_p, flush=True)
    return out_summary


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v7.1 Phase B: Expanded Zero-Leak CF Distillation & Training")
    parser.add_argument(
        "--stage",
        choices=["build_pool", "prep_profiles", "distill", "train", "eval_local", "all", "_exec_sft", "_exec_dpo"],
        default="all",
    )
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--min_interval", type=float, default=0.45)
    parser.add_argument("--calib_json", type=Path, default=DEFAULT_CALIBRATION_PATH)
    args = parser.parse_args()

    pause_flag = OUT_DIR / "PAUSE_BEFORE_PHASE_B"
    if pause_flag.exists() and args.stage not in ("_exec_sft", "_exec_dpo"):
        print(f"[PAUSED BEFORE PHASE B] 检测到暂停标志 {pause_flag}，等待用户验收 Phase A 后再放行阶段 {args.stage}。", flush=True)
        return

    if args.stage == "_exec_sft":
        _run_v7_1_sft_exec()
        return
    if args.stage == "_exec_dpo":
        _run_v7_1_dpo_exec()
        return
    if args.stage in ("build_pool", "all"):
        build_v7_1_expanded_pool()
    if args.stage in ("prep_profiles",):
        prepare_v7_1_pool_profiles(calib_path=args.calib_json)
    if args.stage in ("distill", "all"):
        run_v7_1_cf_distillation(k=args.k, min_interval=args.min_interval, calib_path=args.calib_json)
    if args.stage in ("train", "all"):
        run_v7_1_train_isolated()
    if args.stage in ("eval_local", "all"):
        eval_v7_1_local_and_dual_brain(calib_path=args.calib_json)


if __name__ == "__main__":
    main()
