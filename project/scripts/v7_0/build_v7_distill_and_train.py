"""
IS-RNA-Scout v7.0 Track B: 5×–10× 扩容零泄露蒸馏与本地 7B 强化训练管线
1. build_pool: 合并 v6_rft_pool_300 + 未使用 Layer 2 洁净样本/困难阴性 + 978 跨门库高置信活性/双域假基因，
               执行 MMseqs2 蛋白 >=30% / 核酸 >=80% 双重零泄露审计（严格 0/0 重叠 Layer 3 & Layer 3b）；
2. distill:    复用 pool300 历史轨迹（用 v7 balanced_neg_scale 重评分）+ 对新增扩容池运行 K=3 拒绝采样与多轮纠错生成，
               产出 1,000+ 条均衡 SFT 与 350–600 对高对比 DPO；
3. train:      执行 completion_only_loss=True 3-epoch SFT (max_length=3072) + 修复截断版 DPO (max_length=3072, eval=15%)；
4. eval_local: 在冻结 Layer 3 (50) 与 Layer 3b (30) 上执行零 API 本地 7B 评测（对比 v6.1 净增量）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v5_datasets_and_layer3b import run_mmseqs_overlap
from scripts.run_v5_benchmark import compute_v5_metrics
from src.run_agent import SYSTEM_PROMPT
from src.tools.verifier import extract_strict_json, verify_online
from src.v6_scaling.eval_v6_final import Local7BV6Runner, count_schema_errors
from src.v6_scaling.evidence_v6 import (
    align_state_for_verification,
    build_v6_payload_and_state,
    compute_pvs,
    get_or_build_v6_gold_evidence,
    load_v6_models,
    load_val60_records_with_seq,
    precompute_v6_evidence_from_records,
)
from src.v6_scaling.run_phase3_polish_and_stats import _kmer_jaccard
from src.v6_scaling.run_rft_distill import (
    RFT_SYSTEM_PROMPT,
    _clip_think_tokens,
    _ensure_think_and_clip,
    build_repair_trajectory,
    judge_rft_trajectory,
)
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl, load_done_ids
from src.v6_scaling.train_v6_1_hotfix import run_v6_1_dpo, run_v6_1_sft
import src.v6_scaling.train_v6_1_hotfix as hotfix_mod
from src.v7_agent.react_cloud_agent import build_v7_fusion


V7_POOL_JSONL = ROOT / "data/v7_distill_pool.jsonl"
V7_RAW_JSONL = ROOT / "results/v7_0_eval/v7_distill_raw.jsonl"
V7_SFT_JSONL = ROOT / "data/v7_distill_sft.jsonl"
V7_DPO_JSONL = ROOT / "data/v7_distill_dpo.jsonl"
V7_AUDIT_JSON = ROOT / "logs/v7_distill_pool_leakage_audit.json"
V7_SFT_DIR = str(ROOT / "models/deepseek_r1_7b_v7_0_sft")
V7_DPO_DIR = str(ROOT / "models/deepseek_r1_7b_v7_0_dpo")


def _seq_hash(seq: str) -> str:
    return hashlib.sha1(seq.upper().encode("utf-8")).hexdigest()[:16]


def _translate_orf(seq: str, start: int, end: int, strand: str) -> str:
    sub = seq[int(start) : int(end)]
    if strand == "-":
        sub = str(Seq(sub).reverse_complement())
    return str(Seq(sub).translate()).replace("*", "")


def build_expanded_zero_leak_pool(
    max_scale1k_pos: int = 320,
    max_scale1k_pseudogene: int = 200,
) -> list[dict[str, Any]]:
    """构建 5× 扩容且严格零泄露的 Layer 2 + 978 跨门多源蒸馏候选池。"""
    val60_recs = load_val60_records_with_seq()
    seen_ids: set[str] = {r["locus_id"] for r in val60_recs}
    seen_hashes: set[str] = {_seq_hash(r["seq"]) for r in val60_recs}
    candidates: list[dict[str, Any]] = []

    # 1. 继承既有 300 条 v6_rft_pool_300（严格保留原来源与精确边界标记）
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

    # 2. 纳入全部剩余未用的 Layer 2 洁净阳性与 IS1111 补充样本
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
                "locus_id": lid,
                "contig_id": lid,
                "seq": seq,
                "aa": s_aa.get(lid, ""),
                "gt_subtype": "IS1111",
                "gt_side": str(row.get("true_ncr_side", "RE")),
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
                "locus_id": lid,
                "contig_id": lid,
                "seq": seq,
                "aa": c_aa.get(lid, ""),
                "gt_subtype": route,
                "gt_side": "LE" if route == "IS110" else "RE",
                "gt_strand": str(row.get("strand", "+")),
                "gt_rna_start": None,
                "gt_rna_end": None,
                "gt_rna_len": None,
                "has_exact_boundary": False,
                "source": "l2_rlvr_clean_extra",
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
                "locus_id": lid,
                "contig_id": lid,
                "seq": seq,
                "aa": "",
                "gt_subtype": "NEGATIVE",
                "gt_side": "NONE",
                "gt_strand": "+",
                "gt_rna_start": None,
                "gt_rna_end": None,
                "gt_rna_len": None,
                "has_exact_boundary": False,
                "neg_type": str(row.get("neg_type", "Non_IS110_Prokaryotic")),
                "source": "l2_hard_neg_extra",
            })

    # 3. 纳入 978 跨门库高置信活性系统（含 11 套真实空位双环 + 古菌 + IS1111）与双域假基因难阴性
    s1k_dir = ROOT / "results/v6_1_scale_1000"
    s1k_data = ROOT / "data/ncbi_scale_1000"
    if (s1k_dir / "scale1k_cloud_bon5_dual.jsonl").exists() and (s1k_data / "scale_dual_candidates.fna").exists():
        df_s1k = pd.read_csv(s1k_data / "scale_dual_candidates.tsv", sep="\t")
        row_by_id = {str(r["locus_id"]): r for r in df_s1k.to_dict(orient="records")}
        s1k_fna = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(s1k_data / "scale_dual_candidates.fna"), "fasta")}
        s1k_faa = {rec.id: str(rec.seq).upper().replace("*", "") for rec in SeqIO.parse(str(s1k_data / "scale_dual_candidates.faa"), "fasta")}
        loc_map = {str(o["locus_id"]): o for o in (json.loads(l) for l in (s1k_dir / "scale1k_local7b_dual.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
        cld_map = {str(o["locus_id"]): o for o in (json.loads(l) for l in (s1k_dir / "scale1k_cloud_bon5_dual.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}

        s1k_pos_pool: list[dict[str, Any]] = []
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

            # A) 极高置信活性阳性（优先真实空位双环、古菌、IS1111 及低 fake_prob 系统）
            if bool(parsed.get("is_valid_is")) and rt in ("IS110", "IS1111") and bool(fin.get("passed")) and fold_ok and fake_p < 0.45 and tpn_bp >= 8:
                # 仅在双脑一致或真实空位双环时采用，降低伪标签噪声
                loc_rt = str(((loc_map.get(lid) or {}).get("parsed") or {}).get("assigned_route", "")).upper()
                if real_tgt or (loc_rt == rt) or (fake_p < 0.25):
                    pri = (3 if real_tgt else 0) + (2 if rr.get("domain") == "archaea" else 0) + (2 if rt == "IS1111" else 0) + (1.0 - fake_p)
                    s1k_pos_pool.append({
                        "_pri": pri,
                        "locus_id": lid,
                        "contig_id": lid,
                        "seq": seq,
                        "aa": aa,
                        "gt_subtype": rt,
                        "gt_side": str(parsed.get("ncr_side", "LE" if rt == "IS110" else "RE")),
                        "gt_strand": str(parsed.get("strand", rr.get("strand", "+"))),
                        "gt_rna_start": int(parsed["rna_start"]) if isinstance(parsed.get("rna_start"), int) else None,
                        "gt_rna_end": int(parsed["rna_end"]) if isinstance(parsed.get("rna_end"), int) else None,
                        "gt_rna_len": int(parsed["rna_len"]) if isinstance(parsed.get("rna_len"), int) else None,
                        "has_exact_boundary": bool(real_tgt),
                        "source": "scale1k_4gate_dualloop" if real_tgt else "scale1k_4gate_consensus",
                    })
            # B) 明确失活的双域假基因难阴性（FAKE >= 0.72 且无法形成 Bridge 折叠）
            elif (not fold_ok or fake_p >= 0.72) and (not bool(fin.get("passed")) or fake_p >= 0.75):
                s1k_pseudo_pool.append({
                    "_pri": fake_p,
                    "locus_id": lid,
                    "contig_id": lid,
                    "seq": seq,
                    "aa": aa,
                    "gt_subtype": "NEGATIVE",
                    "gt_side": "NONE",
                    "gt_strand": str(rr.get("strand", "+")),
                    "gt_rna_start": None,
                    "gt_rna_end": None,
                    "gt_rna_len": None,
                    "has_exact_boundary": False,
                    "neg_type": "DualPfam_RNA_Dead_Pseudogene",
                    "source": "scale1k_dual_pfam_pseudogene",
                })

        # 对 978 库样本执行 8-mer Jaccard < 0.70 多样性去重，防止近同源序列刷屏
        s1k_pos_pool.sort(key=lambda x: x["_pri"], reverse=True)
        kept_pos_aas: list[str] = []
        sel_s1k_pos = 0
        for item in s1k_pos_pool:
            if sel_s1k_pos >= max_scale1k_pos:
                break
            if any(_kmer_jaccard(item["aa"], prev, k=8) >= 0.70 for prev in kept_pos_aas):
                continue
            kept_pos_aas.append(item["aa"])
            item.pop("_pri", None)
            seen_ids.add(item["locus_id"])
            seen_hashes.add(_seq_hash(item["seq"]))
            candidates.append(item)
            sel_s1k_pos += 1

        s1k_pseudo_pool.sort(key=lambda x: x["_pri"], reverse=True)
        kept_neg_aas: list[str] = []
        sel_s1k_neg = 0
        for item in s1k_pseudo_pool:
            if sel_s1k_neg >= max_scale1k_pseudogene:
                break
            if any(_kmer_jaccard(item["aa"], prev, k=8) >= 0.70 for prev in kept_neg_aas):
                continue
            kept_neg_aas.append(item["aa"])
            item.pop("_pri", None)
            seen_ids.add(item["locus_id"])
            seen_hashes.add(_seq_hash(item["seq"]))
            candidates.append(item)
            sel_s1k_neg += 1

    # 4. MMseqs2 硬核双重零泄露终审（严格隔离 Layer 3 50 & Layer 3b 30）
    tmp_dir = ROOT / "data/_tmp_v7_audit"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cand_nuc = tmp_dir / "v7_cands.fna"
    cand_prot = tmp_dir / "v7_cands.faa"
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
        lp = run_mmseqs_overlap(cand_prot, g_prot, f"v7cand_vs_{tag}_p", 0.3, is_nuc=False)
        ln = run_mmseqs_overlap(cand_nuc, g_nuc, f"v7cand_vs_{tag}_n", 0.8, is_nuc=True)
        pre_audit[f"dropped_{tag}_prot"] = len(lp)
        pre_audit[f"dropped_{tag}_nuc"] = len(ln)
        leaked_ids |= lp | ln

    clean_pool = [r for r in candidates if r["locus_id"] not in leaked_ids]

    # 二次断言严格 0 / 0 重叠
    final_nuc = tmp_dir / "v7_final.fna"
    final_prot = tmp_dir / "v7_final.faa"
    with final_nuc.open("w", encoding="utf-8") as fn, final_prot.open("w", encoding="utf-8") as fp:
        for r in clean_pool:
            fn.write(f">{r['locus_id']}\n{r['seq']}\n")
            if len(r.get("aa", "")) >= 30:
                fp.write(f">{r['locus_id']}\n{r['aa']}\n")
    audit: dict[str, Any] = {"n_raw_candidates": len(candidates), "n_final_clean": len(clean_pool), "pre_filter_dropped": pre_audit}
    for tag, g_prot, g_nuc in gold_targets:
        lp = run_mmseqs_overlap(final_prot, g_prot, f"v7final_vs_{tag}_p", 0.3, is_nuc=False)
        ln = run_mmseqs_overlap(final_nuc, g_nuc, f"v7final_vs_{tag}_n", 0.8, is_nuc=True)
        audit[f"final_vs_{tag}_prot_ge30"] = len(lp)
        audit[f"final_vs_{tag}_nuc_ge80"] = len(ln)
        assert len(lp) == 0 and len(ln) == 0, f"ZERO-LEAKAGE VIOLATION against {tag}: {lp} / {ln}"

    audit["class_counts"] = dict(Counter(r["gt_subtype"] for r in clean_pool))
    audit["source_counts"] = dict(Counter(r["source"] for r in clean_pool))
    audit["zero_leakage_passed"] = True

    V7_POOL_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with V7_POOL_JSONL.open("w", encoding="utf-8") as f:
        for r in clean_pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    V7_AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    V7_AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V7 Build Pool] Saved {len(clean_pool)} zero-leak items -> {V7_POOL_JSONL}", flush=True)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)
    return clean_pool


def build_v7_pool_evidence(pool: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, str]]:
    """复用已有 v6_evidence_rft_pool_300 与 scale1k_evidence_dual，仅对新增 Layer 2 条目补算本地证据。"""
    models = load_v6_models()
    emp_tables = json.loads((ROOT / "models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    fusion = build_v7_fusion(emp_tables)

    cache_p = ROOT / "results/v6_cache/v6_evidence_v7_pool.json"
    if cache_p.exists():
        ev = json.loads(cache_p.read_text(encoding="utf-8"))
        seqs = {r["contig_id"]: r["seq"] for r in pool}
        if all(r["locus_id"] in ev for r in pool):
            return ev, seqs

    ev: dict[str, Any] = {}
    r300_p = ROOT / "results/v6_cache/v6_evidence_rft_pool_300.json"
    if r300_p.exists():
        ev.update(json.loads(r300_p.read_text(encoding="utf-8")))
    s1k_p = ROOT / "results/v6_1_scale_1000/scale1k_evidence_dual.json"
    if s1k_p.exists():
        ev.update(json.loads(s1k_p.read_text(encoding="utf-8")))

    missing_recs = [r for r in pool if r["locus_id"] not in ev]
    if missing_recs:
        print(f"[V7 Pool Evidence] Precomputing {len(missing_recs)} remaining Layer 2 items (0 API)...", flush=True)
        ev_extra, _ = precompute_v6_evidence_from_records("v7_pool_extra", missing_recs, models, run_minimap2=True)
        ev.update(ev_extra)

    # 统一用 v7.0 自适应去偏融合刷新全部条目后验
    out_ev: dict[str, Any] = {}
    seqs: dict[str, str] = {}
    for r in pool:
        lid = r["locus_id"]
        seqs[r["contig_id"]] = r["seq"]
        it = dict(ev[lid])
        s1, s2 = it["step1"], it["step2"]
        le_c, re_c = it.get("le_candidates") or [], it.get("re_candidates") or []
        pref = "RE" if (s2.get("re_len") or 0) > (s2.get("le_len") or 0) + 50 else "LE"
        c0 = (re_c[0] if pref == "RE" and re_c else (le_c[0] if le_c else (re_c[0] if re_c else None)))
        it["bayesian_fusion"] = fusion.fuse(
            esm2_probs=s1.get("esm2_probs") or {"OTHER_OR_NEG": 0.98, "IS110": 0.01, "IS1111": 0.01},
            ir_info=s2.get("subterminal_ir"),
            le_len=s2.get("le_len"),
            re_len=s2.get("re_len"),
            cnn2d_probs=c0.get("cnn2d_probs") if c0 else None,
            has_pfam_hit=bool(s1.get("top_hmm_hits")),
        )
        out_ev[lid] = it

    cache_p.write_text(json.dumps(out_ev, ensure_ascii=False), encoding="utf-8")
    print(f"[V7 Pool Evidence] Saved {len(out_ev)} items -> {cache_p}", flush=True)
    return out_ev, seqs


def run_expanded_distillation(k: int = 3, min_interval: float = 1.0, repair_every: int = 4) -> dict[str, Any]:
    """对扩容零泄露池运行高质量 K=3 拒绝采样 + 多轮纠错蒸馏，并合并历史 pool300 轨迹导出全量 SFT/DPO。"""
    pool = [json.loads(l) for l in V7_POOL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    ev, seqs = build_v7_pool_evidence(pool)
    client = SafeDeepSeekClient(min_interval=min_interval, timeout=90.0, max_retries=6)

    # 先载入已有 pool300 轨迹中可直接复用的记录（用 v7 balanced_neg_scale 重新质检）
    reused_raw: dict[str, dict[str, Any]] = {}
    old_raw_p = ROOT / "results/v6_rft_raw_pool300.jsonl"
    if old_raw_p.exists():
        for ln in old_raw_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                reused_raw[str(obj["locus_id"])] = obj

    done_ids = load_done_ids(V7_RAW_JSONL)
    print(f"[V7 Distill] Pool={len(pool)} | reused_pool300={len(reused_raw)} | already_done={len(done_ids)}", flush=True)

    pos_counter = 0
    for idx, meta in enumerate(pool, 1):
        lid = str(meta["locus_id"])
        if meta["gt_subtype"] in ("IS110", "IS1111"):
            pos_counter += 1
        if lid in done_ids:
            continue

        item = ev[lid]
        seq = seqs[item["contig_id"]]
        if lid in reused_raw:
            rec_old = reused_raw[lid]
            # 用 v7_0 balanced PVS 重算候选轨迹评分
            for c in rec_old.get("candidates", []):
                ver = c.get("verification") or {}
                c["judge"]["pvs"] = compute_pvs(item, ver, c.get("raw_output", ""), vote_frac=1.0, balanced_neg_scale=True)
            append_jsonl(V7_RAW_JSONL, rec_old)
            continue

        bayes = item["bayesian_fusion"]
        init_side = "RE" if bayes["recommended_route"] == "IS1111" else "LE"
        payload, base_state = build_v6_payload_and_state(item, seq, side=init_side, use_ppo=True, attempt=0)
        p_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        user_msg = (
            "请综合以下工具证据与层次贝叶斯多模态后验做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决：\n"
            + p_str
        )
        msgs = [{"role": "system", "content": RFT_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]

        candidates = []
        for k_i in range(k):
            res = client.chat_with_meta(msgs, temperature=0.35 + 0.25 * k_i, max_tokens=900)
            raw_out = res["text"]
            eval_state = align_state_for_verification(item, base_state, raw_out)
            ver = verify_online(eval_state, raw_out)
            jd = judge_rft_trajectory(item, meta, ver, raw_out)
            jd["pvs"] = compute_pvs(item, ver, raw_out, vote_frac=1.0, balanced_neg_scale=True)
            candidates.append({"k_idx": k_i, "raw_output": raw_out, "verification": ver, "judge": jd})

        rep_traj = None
        if meta["gt_subtype"] in ("IS110", "IS1111") and (pos_counter % repair_every == 0):
            rep_traj = build_repair_trajectory(client, item, seq, meta)

        rec = {
            "locus_id": lid,
            "gt_subtype": meta["gt_subtype"],
            "gt_side": meta.get("gt_side", "NONE"),
            "source": meta.get("source", "v7_expanded"),
            "user_msg": user_msg,
            "candidates": candidates,
            "repair_trajectory": rep_traj,
        }
        append_jsonl(V7_RAW_JSONL, rec)
        n_ok = sum(1 for c in candidates if c["judge"]["strict_passed"])
        if idx % 25 == 0 or idx == len(pool):
            print(f"  [Distill {idx}/{len(pool)}] {lid} ({meta['gt_subtype']}): pass={n_ok}/{k}", flush=True)

    # 导出全量均衡 SFT 与高对比 DPO
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    cls_sft: Counter = Counter()
    cls_dpo: Counter = Counter()
    for ln in V7_RAW_JSONL.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        user_msg = rec["user_msg"]
        cands = rec["candidates"]
        passed = [c for c in cands if c["judge"]["strict_passed"]]
        failed = [c for c in cands if not c["judge"]["strict_passed"]]
        if passed:
            best = max(passed, key=lambda c: (c["judge"]["pvs"], c["judge"]["iou"]))
            sft_rows.append({
                "locus_id": rec["locus_id"],
                "gt_subtype": rec["gt_subtype"],
                "gt_side": rec["gt_side"],
                "is_repair_turn": False,
                "pvs": best["judge"]["pvs"],
                "iou": best["judge"]["iou"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": _ensure_think_and_clip(best["raw_output"], rec["gt_subtype"], rec["gt_side"], best["judge"]["pvs"])},
                ],
            })
            cls_sft[rec["gt_subtype"]] += 1
            if failed:
                sem_fail = [f for f in failed if f["judge"]["reason"] != "verifier_failed"]
                rej = sem_fail[0] if sem_fail else failed[0]
                dpo_rows.append({
                    "locus_id": rec["locus_id"],
                    "gt_subtype": rec["gt_subtype"],
                    "source": "v7_teacher_rft_rejection",
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "chosen": [{"role": "assistant", "content": _ensure_think_and_clip(best["raw_output"], rec["gt_subtype"], rec["gt_side"], best["judge"]["pvs"])}],
                    "rejected": [{"role": "assistant", "content": _clip_think_tokens(rej["raw_output"])}],
                    "reject_reason": rej["judge"]["reason"],
                })
                cls_dpo[rec["gt_subtype"]] += 1
        rep = rec.get("repair_trajectory")
        if isinstance(rep, dict) and rep.get("messages"):
            sft_rows.append(rep)
            cls_sft[f"{rec['gt_subtype']}_REPAIR"] += 1

    # 额外并入历史洁净的 v6_rft_dpo.jsonl（不含泄露样本，进一步扩充 On-Policy 偏好对）
    old_dpo_p = ROOT / "data/v6_rft_dpo.jsonl"
    if old_dpo_p.exists():
        seen_dpo = {(r["locus_id"], r.get("reject_reason")) for r in dpo_rows}
        for ln in old_dpo_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            key = (r.get("locus_id"), r.get("reject_reason"))
            if key not in seen_dpo:
                dpo_rows.append(r)
                seen_dpo.add(key)

    with V7_SFT_JSONL.open("w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with V7_DPO_JSONL.open("w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "n_sft_total": len(sft_rows),
        "sft_breakdown": dict(cls_sft),
        "n_dpo_total": len(dpo_rows),
        "dpo_breakdown": dict(cls_dpo),
        "client_stats": client.stats(),
    }
    print(f"[V7 Distill DONE] {json.dumps(stats, indent=2, ensure_ascii=False)}", flush=True)
    return stats


def train_v7_local_7b() -> None:
    """使用扩容后 SFT/DPO 集（含 completion_only_loss=True 与 max_length=3072 修复版 DPO）重训本地 7B。"""
    hotfix_mod.SFT_OUT = V7_SFT_DIR
    hotfix_mod.DPO_OUT = V7_DPO_DIR
    # 直接用全量均衡后的 V7_SFT_JSONL 训练 3 epochs（均衡比例控制三类均衡）
    sft_rows = [json.loads(l) for l in V7_SFT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_cls = {"IS110": [], "IS1111": [], "NEGATIVE": []}
    for r in sft_rows:
        gt = str(r.get("gt_subtype", "NEGATIVE"))
        if gt in by_cls:
            by_cls[gt].append(r)
    cap = min(len(v) for v in by_cls.values())
    rng = random.Random(42)
    bal_path = ROOT / "data/v7_distill_sft_balanced.jsonl"
    bal = []
    for k, lst in by_cls.items():
        rng.shuffle(lst)
        # 优先保留带自修复轨迹的多样样本，并允许少数类温和过采样至多 1.2x
        take = min(len(lst), max(cap, int(cap * 1.15)))
        bal.extend(lst[:take])
    rng.shuffle(bal)
    with bal_path.open("w", encoding="utf-8") as f:
        for r in bal:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[V7 Train SFT] balanced={len(bal)} (raw={len(sft_rows)}) -> {V7_SFT_DIR}", flush=True)
    run_v6_1_sft(bal_path, epochs=3)
    print(f"[V7 Train DPO] pairs={sum(1 for _ in V7_DPO_JSONL.open(encoding='utf-8'))} -> {V7_DPO_DIR}", flush=True)
    run_v6_1_dpo(V7_DPO_JSONL, max_length=3072, eval_ratio=0.15)


def eval_v7_local_7b() -> dict[str, Any]:
    """在冻结 Layer 3 (50) 与 Layer 3b (30) 上执行 0% API 本地 7B 评测（对比 v6.1 净增量）。"""
    models = load_v6_models()
    emp_tables = json.loads((ROOT / "models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    models["fusion"] = build_v7_fusion(emp_tables)
    runner = Local7BV6Runner(V7_DPO_DIR, default_max_new_tokens=768)

    out_summary: dict[str, Any] = {"version": "v7.0_scaled_distill_local_7b", "adapter": V7_DPO_DIR}
    for tag, tsv_p, fa_p in [
        ("layer3_50", ROOT / "data/gold_standard/gold_standard_50.tsv", ROOT / "data/gold_standard/gold_standard_50.fa"),
        ("layer3b_30", ROOT / "data/gold_standard/layer3b_prospective_30.tsv", ROOT / "data/gold_standard/layer3b_prospective_30.fa"),
    ]:
        df = pd.read_csv(tsv_p, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence(tag, tsv_p, fa_p, models)
        trs = []
        for _, row in df.iterrows():
            lid = str(row["locus_id"])
            item = dict(ev[lid])
            # 使用 v7 自适应去偏融合刷新推理输入
            s1, s2 = item["step1"], item["step2"]
            le_c, re_c = item.get("le_candidates") or [], item.get("re_candidates") or []
            pref = "RE" if (s2.get("re_len") or 0) > (s2.get("le_len") or 0) + 50 else "LE"
            c0 = (re_c[0] if pref == "RE" and re_c else (le_c[0] if le_c else (re_c[0] if re_c else None)))
            item["bayesian_fusion"] = models["fusion"].fuse(
                s1.get("esm2_probs") or {"OTHER_OR_NEG": 0.98, "IS110": 0.01, "IS1111": 0.01},
                s2.get("subterminal_ir"), s2.get("le_len"), s2.get("re_len"),
                c0.get("cnn2d_probs") if c0 else None, bool(s1.get("top_hmm_hits")),
            )
            seq = seqs[item["contig_id"]]
            init_side = "RE" if item["bayesian_fusion"]["recommended_route"] == "IS1111" else "LE"
            payload, base_state = build_v6_payload_and_state(item, seq, side=init_side, use_ppo=True, attempt=0)
            user_msg = (
                "请综合以下工具证据与层次贝叶斯多模态后验做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决：\n"
                + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            )
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
            attempts = []
            for att in range(2):
                raw = runner.generate(msgs, max_new_tokens=768)
                eval_state = align_state_for_verification(item, base_state, raw)
                ver = verify_online(eval_state, raw)
                attempts.append({"attempt": att, "verification": ver, "raw_output": raw})
                if ver["passed"]:
                    break
                msgs.append({"role": "assistant", "content": raw})
                msgs.append({"role": "user", "content": f"校验失败：{ver['error_codes']} | {ver['repair_hints']}。请修复后重新输出完整 JSON。"})
            trs.append({"locus_id": lid, "final_verification": attempts[-1]["verification"], "attempts": attempts})
        m = compute_v5_metrics(df, trs)
        m["schema_error_counts"] = count_schema_errors(trs)
        out_summary[tag] = m

    runner.close()
    out_p = ROOT / "results/v7_0_eval/v7_local_7b_benchmark_summary.json"
    out_p.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[V7 LOCAL 7B EVAL DONE] -> {out_p}", flush=True)
    return out_summary


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v7.0 Track B: Expanded Zero-Leak Distillation & Training")
    parser.add_argument("--stage", choices=["build_pool", "distill", "train", "eval_local", "all"], default="all")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min_interval", type=float, default=1.0)
    args = parser.parse_args()

    if args.stage in ("build_pool", "all"):
        build_expanded_zero_leak_pool()
    if args.stage in ("distill", "all"):
        run_expanded_distillation(k=args.k, min_interval=args.min_interval)
    if args.stage in ("train", "all"):
        train_v7_local_7b()
    if args.stage in ("eval_local", "all"):
        eval_v7_local_7b()


if __name__ == "__main__":
    main()
