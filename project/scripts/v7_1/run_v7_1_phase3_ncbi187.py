"""
IS-RNA-Scout v7.1 Phase 3 — 187 个真实 NCBI 基因组双口径零泄露盲筛与新系统发现管线（Plan A）。

封板与科学纪律：
1. 严格调用已封板冻结的 v7.1 代码、Layer 2 锁定校准参数（v7_1_calibration_provenance.json）与本地 7B 权重
   （models/deepseek_r1_7b_v7_1_dpo），严禁修改任何阈值、Prompt、打分规则或冻结产物；
2. 全量产物严格隔离写入 results/v7_1_phase3/，每一阶段均支持按位点断点续跑（增量 JSONL）与分进程显存隔离；
3. 双口径防泄露审计：阶段一完成全部 794 个预筛候选的 v7.1 NoLLM 初筛并显式标记 `is_strict_unseen`
   （剔除 v7_1_distill_pool / SFT / DPO / val60 / v6_rft_pool_300 / cnn2d 训练集的 342 条严格未见位点），
   阶段二 Local 7B 复核、Top 25 云端共识精修与阶段三本地 AF3 + 离线 Foldseek 均严格限定在零泄露未见池内执行。

子阶段（可通过 `--stage` 单步执行或 `--stage all` 自动分进程串行到底）：
  - stage1:                  全量 794 条 v7.1 NoLLM 极速初筛 + 候选袋增量缓存
  - stage2_novelty:          MMseqs2 蛋白新颖度审计（vs Layer3 / Layer3b / v5 / distill_pool / ISfinder）
  - stage2_local7b:          独立进程执行严格未见池重点阳性/高熵/多拷贝候选的冻结版 v7.1 Local 7B (0% API) 精判
  - stage2_top25_cloud:      严格未见 <30% & 30%-50% 桶精选 Top 25 跑冻结版 v7.1 Full CF-BoN3，计算三模型共识
  - stage3_structure_export: 独立进程调用本地 AlphaFold 3 + 离线 Foldseek 对 Top 5-8 超远源蛋白做 3D 结构验证并导出全部交付件
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.PDB import MMCIFParser
from Bio.Seq import Seq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v7_1.verify_offline_foldseek import (
    DEFAULT_BIN as FOLDSEEK_BIN,
    DEFAULT_DB as FOLDSEEK_DB,
    run_offline_foldseek_search,
)
from src.tools.verifier import extract_strict_json
from src.v6_scaling.eval_v6_final import Local7BV6Runner
from src.v6_scaling.evidence_v6 import load_v6_models
from src.v6_scaling.run_phase3_af3_validation import (
    AF3_DIR,
    AF3_PY,
    build_a3m_msa_for_query,
    build_local_msa_db,
)
from src.v6_scaling.run_phase3_polish_and_stats import fetch_assembly_organisms
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl, load_done_ids
from src.v7_agent.counterfactual_judge import (
    V7_1_CF_SYSTEM_PROMPT,
    build_counterfactual_packet,
    decide_escalation_v7_1,
    materialize_counterfactual_action,
    run_v7_1_locus,
)
from src.v7_agent.multi_orf_evidence import (
    DEFAULT_CALIBRATION_PATH,
    build_v7_1_fusion,
    build_v7_1_multi_orf_profiles,
    fold_rna_fast,
)

# ---------------------------------------------------------------------------
# 路径常量（严格隔离在 results/v7_1_phase3/，只读访问冻结数据源）
# ---------------------------------------------------------------------------
OUT_DIR = ROOT / "results/v7_1_phase3"
LOCUS_FA_DIR = OUT_DIR / "_locus_fastas"
AF3_OUT_ROOT = OUT_DIR / "af3"

STAGE1_JSONL = OUT_DIR / "phase3_stage1_nollm.jsonl"
PROFILES_CACHE_JSONL = OUT_DIR / "phase3_profiles_cache.jsonl"
STAGE1_SUMMARY_JSON = OUT_DIR / "phase3_stage1_summary.json"
NOVELTY_JSON = OUT_DIR / "phase3_stage2_novelty.json"
STAGE2_LOCAL_JSONL = OUT_DIR / "phase3_stage2_local7b.jsonl"
STAGE2_LOCAL_SUMMARY_JSON = OUT_DIR / "phase3_stage2_local7b_summary.json"
STAGE2_TOP25_CLOUD_JSONL = OUT_DIR / "phase3_stage2_top25_cloud.jsonl"
STAGE2_TOP25_IDS_JSON = OUT_DIR / "phase3_top25_selected_ids.json"
AF3_FASTA = OUT_DIR / "for_af3_top_candidates.fasta"
STAGE3_STRUCT_JSON = OUT_DIR / "phase3_stage3_structure_validation.json"

FINAL_SUMMARY_JSON = OUT_DIR / "phase3_summary.json"
FINAL_TOP25_CSV = OUT_DIR / "phase3_novel_candidates_top25.csv"
FINAL_CASE_STUDIES_MD = OUT_DIR / "case_studies_top3.md"

V71_DPO_DIR = str(ROOT / "models/deepseek_r1_7b_v7_1_dpo")
NCBI187_TSV = ROOT / "data/layer2/l2_candidates_raw.tsv"
NCBI187_FNA = ROOT / "data/layer2/l2_candidates_raw.fna"
NCBI187_FAA = ROOT / "data/layer2/l2_candidates_raw.faa"
NCBI187_V6_EV = ROOT / "results/v6_cache/v6_evidence_ncbi187_794.json"
NCBI187_ACC_TXT = ROOT / "data/ncbi_compact_db/accessions_dedup.txt"


# ---------------------------------------------------------------------------
# 通用工具函数
# ---------------------------------------------------------------------------
def _load_jsonl_map(path: Path, key: str = "locus_id") -> dict[str, dict[str, Any]]:
    """按 key 读取增量 JSONL（若同一 locus 重复写入，保留最后一条有效记录）。"""
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            k = str(obj.get(key, "")).strip()
            if k:
                out[k] = obj
    return out


def _load_seen_sets() -> dict[str, set[str]]:
    """收集全部曾参与 v7.1 / v6 训练、蒸馏或校准的位点 ID，用于严格零泄露划分。"""
    def _ids_from_jsonl(p: Path) -> set[str]:
        if not p.exists():
            return set()
        return {
            str(json.loads(ln).get("locus_id", "")).strip()
            for ln in p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }

    def _ids_from_json_keys(p: Path) -> set[str]:
        if not p.exists():
            return set()
        d = json.loads(p.read_text(encoding="utf-8"))
        return set(d.keys()) if isinstance(d, dict) else set()

    return {
        "v7_1_distill_pool": _ids_from_jsonl(ROOT / "data/v7_1_distill_pool.jsonl"),
        "v7_1_distill_sft": _ids_from_jsonl(ROOT / "data/v7_1_distill_sft.jsonl"),
        "v7_1_distill_sft_balanced": _ids_from_jsonl(ROOT / "data/v7_1_distill_sft_balanced.jsonl"),
        "v7_1_distill_dpo": _ids_from_jsonl(ROOT / "data/v7_1_distill_dpo.jsonl"),
        "val60_calibration": _ids_from_json_keys(ROOT / "results/v6_cache/v6_evidence_val60_full.json"),
        "v6_rft_pool_300": _ids_from_jsonl(ROOT / "data/v6_rft_pool_300.jsonl"),
        "cnn2d_bppm_train": _ids_from_jsonl(ROOT / "data/v5_train/cnn2d_bppm_dataset.jsonl"),
    }


def _get_seen_sources(lid: str, seen_sets: dict[str, set[str]]) -> list[str]:
    return [name for name, id_set in seen_sets.items() if lid in id_set]


def _extract_orf_protein(seq: str, orf: dict[str, Any], fallback_aa: str = "") -> str:
    """根据所选 ORF 坐标翻译氨基酸序列，用于精确的新颖度比对与 3D 结构预测。"""
    try:
        s = int(orf.get("start", 0))
        e = int(orf.get("end", 0))
        strand = str(orf.get("strand", "+"))
        if 0 <= s < e <= len(seq) and (e - s) >= 90:
            sub = seq[s:e]
            if strand == "-":
                sub = str(Seq(sub).reverse_complement())
            aa = str(Seq(sub).translate()).split("*")[0].strip().upper()
            if len(aa) >= 60:
                return aa
    except Exception:
        pass
    return fallback_aa.strip().upper().replace("*", "")


def _extract_candidate_summary(
    profiles: list[dict[str, Any]],
    orf_idx: int,
    parsed: dict[str, Any] | None,
    seq: str,
) -> dict[str, Any]:
    """从冻结版 v7.1 候选袋与最终预测坐标中提取统一物理与折叠摘要字段。"""
    p_idx = orf_idx if 0 <= orf_idx < len(profiles) else 0
    prof = profiles[p_idx]
    orf = prof.get("orf") or {}
    bayes = prof.get("bayesian_fusion") or {}
    s2 = prof.get("step2") or {}
    s2_conf = str(s2.get("confidence", "unknown"))
    s2_method = str(s2.get("method", "unknown"))

    route = str((parsed or {}).get("assigned_route", "NEGATIVE")).upper()
    is_valid = bool((parsed or {}).get("is_valid_is")) and route in ("IS110", "IS1111")
    side = str((parsed or {}).get("ncr_side") or ("RE" if route == "IS1111" else "LE"))
    rs = (parsed or {}).get("rna_start")
    re_ = (parsed or {}).get("rna_end")
    strand = str((parsed or {}).get("strand") or orf.get("strand") or "+")

    matched_cand: dict[str, Any] | None = None
    if is_valid and isinstance(rs, int) and isinstance(re_, int):
        bag = prof.get("re_candidates" if side == "RE" else "le_candidates") or []
        for c in bag:
            if int(c.get("rna_start", -1)) == rs and int(c.get("rna_end", -1)) == re_:
                matched_cand = c
                break
        if matched_cand is None and bag:
            # 若经过小幅微调未完全命中原坐标，取重叠最高的候选作物理参考
            def _ov(c: dict[str, Any]) -> int:
                return max(0, min(int(c.get("rna_end", 0)), re_) - max(int(c.get("rna_start", 0)), rs))
            matched_cand = max(bag, key=_ov)

    rna_seq = ""
    dot_bracket = ""
    mfe = None
    mfe_per_nt = None
    rna_len = int(re_ - rs) if (is_valid and isinstance(rs, int) and isinstance(re_, int) and re_ > rs) else None
    if is_valid and isinstance(rs, int) and isinstance(re_, int) and 0 <= rs < re_ <= len(seq):
        sub_dna = seq[rs:re_]
        if strand == "-":
            sub_dna = str(Seq(sub_dna).reverse_complement())
        rna_seq = sub_dna.upper().replace("T", "U")
        fold_info = fold_rna_fast(rna_seq)
        dot_bracket = str(fold_info.get("viennarna_dot_bracket") or fold_info.get("dot_bracket") or "")
        mfe_raw = fold_info.get("mfe_kcal_mol")
        if mfe_raw is None:
            mfe_raw = fold_info.get("mfe", 0.0)
        mfe = round(float(mfe_raw), 2)
        mfe_per_nt = round(mfe / max(1, len(rna_seq)), 4)

    c2d = (matched_cand or {}).get("cnn2d_probs") or {}
    tpn_m = (matched_cand or {}).get("tpn_metrics") or {}
    src = str((matched_cand or {}).get("source", ""))
    dna_anchor_type = _classify_dna_anchor_type(s2_conf, s2_method, src, side)
    dna_anc = int(bool((matched_cand or {}).get("dna_anc", dna_anchor_type != "none")))

    return {
        "orf_idx": p_idx,
        "orf_start": int(orf.get("start", 0)),
        "orf_end": int(orf.get("end", 0)),
        "orf_strand": str(orf.get("strand", "+")),
        "aa_len": int(orf.get("aa_len", 0)),
        "domain_status": str(prof.get("domain_status", "NONE")),
        "is_dual_domain": bool(prof.get("is_dual_domain")),
        "entropy": round(float(bayes.get("entropy_total", 0.0)), 4),
        "modal_js": round(float(bayes.get("modal_kl", 0.0)), 4),
        "posterior": bayes.get("posterior") or {},
        "s2_confidence": s2_conf,
        "s2_method": s2_method,
        "subterminal_ir": s2.get("subterminal_ir"),
        "empty_site_hits": int(s2.get("empty_site_hits", 0) or 0),
        "rna_start": int(rs) if isinstance(rs, int) else None,
        "rna_end": int(re_) if isinstance(re_, int) else None,
        "rna_len": rna_len,
        "ncr_side": side if is_valid else None,
        "strand": strand if is_valid else None,
        "mfe_kcal_mol": mfe,
        "mfe_per_nt": mfe_per_nt,
        "fake_hairpin_prob": round(float(c2d.get("FAKE_HAIRPIN", 1.0)), 4) if c2d else None,
        "subtype_fold_prob": round(
            float(c2d.get("IS1111_FOLD" if route == "IS1111" else "IS110_FOLD", 0.0)), 4
        ) if c2d else None,
        "bridge_fold_valid": bool((matched_cand or {}).get("bridge_fold_valid", False)),
        "tpn_total": int(tpn_m.get("tpn_total", 0) or 0) if tpn_m else 0,
        "tpn_tier": str(tpn_m.get("edit_potential_tier", "UNKNOWN")) if tpn_m else "UNKNOWN",
        "cand_source": src,
        "dna_anchor_type": dna_anchor_type,
        "dna_anc": dna_anc,
        "rna_seq": rna_seq,
        "dot_bracket": dot_bracket,
    }


def _classify_dna_anchor_type(s2_conf: str, s2_method: str, cand_source: str, side: str) -> str:
    """将 Step 2 与候选源映射为可读的 DNA 锚点类型标签。"""
    src_l = cand_source.lower()
    if s2_conf in ("high", "medium") or "minimap2" in src_l or "empty_site" in s2_method:
        return f"empty_site_{s2_conf}"
    if side == "RE" and (
        s2_conf in ("subterminal_ir_high_conf", "subterminal_ir_cond_2mm")
        or "subterminal_ir" in src_l
    ):
        if "mm0" in src_l:
            return "subterminal_ir_mm0"
        if "mm1" in src_l:
            return "subterminal_ir_mm1"
        if "mm2" in src_l or "cond_2mm" in s2_conf:
            return "subterminal_ir_mm2"
        return s2_conf
    return "none"


def _compute_interval_iou(p1: dict[str, Any] | None, p2: dict[str, Any] | None) -> float:
    """计算两个预测结果在 RNA 区间上的 IoU（均为阴性时按 1.0，否则严格按坐标交并比）。"""
    v1 = bool((p1 or {}).get("is_valid_is")) and str((p1 or {}).get("assigned_route", "")).upper() in ("IS110", "IS1111")
    v2 = bool((p2 or {}).get("is_valid_is")) and str((p2 or {}).get("assigned_route", "")).upper() in ("IS110", "IS1111")
    if not v1 and not v2:
        return 1.0
    if not v1 or not v2:
        return 0.0
    s1, e1 = p1.get("rna_start"), p1.get("rna_end")
    s2, e2 = p2.get("rna_start"), p2.get("rna_end")
    if not all(isinstance(x, int) for x in (s1, e1, s2, e2)):
        return 0.0
    inter = max(0, min(e1, e2) - max(s1, s2))
    union = max(1, max(e1, e2) - min(s1, s2))
    return round(inter / union, 4)


def _novelty_bucket(max_pident: float) -> str:
    if max_pident < 30.0:
        return "<30%"
    if max_pident < 50.0:
        return "30%-50%"
    if max_pident < 80.0:
        return "50%-80%"
    return ">=80%"


# ---------------------------------------------------------------------------
# 阶段一：全量 794 条 v7.1 NoLLM 极速初筛（0% API，断点续跑）
# ---------------------------------------------------------------------------
def run_stage1_nollm() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOCUS_FA_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(NCBI187_TSV, sep="\t")
    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(NCBI187_FNA), "fasta")}
    aas = {rec.id: str(rec.seq).upper().replace("*", "") for rec in SeqIO.parse(str(NCBI187_FAA), "fasta")}
    ev_all = json.loads(NCBI187_V6_EV.read_text(encoding="utf-8"))
    seen_sets = _load_seen_sets()

    done_ids = load_done_ids(STAGE1_JSONL)
    cached_prof_ids = load_done_ids(PROFILES_CACHE_JSONL)

    print(
        f"[Phase 3 Stage 1] Total loci={len(df)}, done={len(done_ids)}, "
        f"cached_profiles={len(cached_prof_ids)}",
        flush=True,
    )

    if len(done_ids) < len(df):
        models = load_v6_models()
        emp_tables = json.loads((ROOT / "models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
        fusion = build_v7_1_fusion(emp_tables=emp_tables, calib_path=DEFAULT_CALIBRATION_PATH)
        prof_cache_map = _load_jsonl_map(PROFILES_CACHE_JSONL)

        t0 = time.perf_counter()
        processed_now = 0
        for idx, row in enumerate(df.to_dict(orient="records"), 1):
            lid = str(row["locus_id"])
            if lid in done_ids:
                continue
            seq = seqs[lid]
            fa_p = LOCUS_FA_DIR / f"{lid}.fa"
            if not fa_p.exists():
                fa_p.write_text(f">{lid}\n{seq}\n", encoding="utf-8")

            if lid in prof_cache_map:
                profs = prof_cache_map[lid]["profiles"]
            else:
                it = json.loads(json.dumps(ev_all[lid]))
                it["contig_id"] = lid
                it["input_fasta"] = str(fa_p)
                if isinstance(it.get("step1", {}).get("best_orf"), dict):
                    it["step1"]["best_orf"]["contig_id"] = lid
                profs = build_v7_1_multi_orf_profiles(
                    item=it,
                    seq=seq,
                    cnn1d=models["cnn1d"],
                    cnn2d=models["cnn2d"],
                    ppo=models["ppo"],
                    fusion=fusion,
                    device=models["device"],
                    max_orfs=3,
                )
                if lid not in cached_prof_ids:
                    append_jsonl(PROFILES_CACHE_JSONL, {"locus_id": lid, "profiles": profs})
                    cached_prof_ids.add(lid)

            t_loc = time.perf_counter()
            res = run_v7_1_locus(
                locus_id=lid,
                contig_id=lid,
                seq=seq,
                input_fasta=str(fa_p),
                profiles=profs,
                cnn2d=models["cnn2d"],
                device=models["device"],
                client=None,
                cloud_mode="none",
                n_bon=1,
            )
            fin_ver = res["final_verification"]
            parsed = fin_ver.get("parsed") or {}
            orf_idx = int(res.get("orf_idx_used", 0))
            esc_flag, esc_reasons = decide_escalation_v7_1(profs, fin_ver, cloud_mode="selective")
            s3_sum = _extract_candidate_summary(profs, orf_idx, parsed, seq)
            chosen_prof = profs[orf_idx if 0 <= orf_idx < len(profs) else 0]
            aa_chosen = _extract_orf_protein(seq, chosen_prof.get("orf") or {}, fallback_aa=aas.get(lid, ""))

            seen_srcs = _get_seen_sources(lid, seen_sets)
            rec = {
                "locus_id": lid,
                "assembly": str(row.get("assembly", "")),
                "genome_contig_id": str(row.get("contig_id", "")),
                "win_start": int(row.get("win_start", 0)),
                "win_end": int(row.get("win_end", 0)),
                "is_strict_unseen": len(seen_srcs) == 0,
                "seen_sources": seen_srcs,
                "brain_used": "v7_1_nollm",
                "elapsed_sec": round(time.perf_counter() - t_loc, 3),
                "orf_idx_used": orf_idx,
                "n_orfs_in_bag": len(profs),
                "is_multi_orf": len(profs) > 1,
                "escalate_flag": bool(esc_flag),
                "escalation_reasons": esc_reasons,
                "assigned_route": str(parsed.get("assigned_route", "NEGATIVE")).upper(),
                "is_valid_is": bool(parsed.get("is_valid_is")),
                "verifier_passed": bool(fin_ver.get("passed")),
                "error_codes": list(fin_ver.get("error_codes") or []),
                "aa_seq": aa_chosen,
                "s3_summary": s3_sum,
                "final_verification": fin_ver,
            }
            append_jsonl(STAGE1_JSONL, rec)
            done_ids.add(lid)
            processed_now += 1

            if processed_now % 25 == 0 or idx == len(df):
                elapsed_all = time.perf_counter() - t0
                rate = elapsed_all / max(1, processed_now)
                rem = (len(df) - len(done_ids)) * rate
                print(
                    f"  [Stage 1 {len(done_ids)}/{len(df)}] last={lid} route={rec['assigned_route']} "
                    f"dual={s3_sum['is_dual_domain']} multi={rec['is_multi_orf']} "
                    f"unseen={rec['is_strict_unseen']} ({rate:.2f}s/locus, ETA {rem/60:.1f}m)",
                    flush=True,
                )

    # 汇总阶段一双口径统计
    recs = list(_load_jsonl_map(STAGE1_JSONL).values())
    n_genomes_total = len([
        ln.strip() for ln in NCBI187_ACC_TXT.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]) if NCBI187_ACC_TXT.exists() else 187

    def _summarize(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        route_c = Counter(str(r.get("assigned_route", "NEGATIVE")).upper() for r in sub)
        dom_c = Counter(str((r.get("s3_summary") or {}).get("domain_status", "NONE")) for r in sub)
        pos_sub = [r for r in sub if str(r.get("assigned_route", "")).upper() in ("IS110", "IS1111")]
        pos_dom_c = Counter(str((r.get("s3_summary") or {}).get("domain_status", "NONE")) for r in pos_sub)
        n_pass = sum(1 for r in sub if r.get("verifier_passed"))
        n_pos_pass = sum(1 for r in pos_sub if r.get("verifier_passed"))
        n_multi = sum(1 for r in sub if r.get("is_multi_orf"))
        n_esc = sum(1 for r in sub if r.get("escalate_flag"))
        genomes_hit = len({str(r.get("assembly", "")) for r in sub if r.get("assembly")})
        genomes_pos = len({str(r.get("assembly", "")) for r in pos_sub if r.get("assembly")})
        return {
            "n_loci": n,
            "n_genomes_represented": genomes_hit,
            "n_genomes_with_positive": genomes_pos,
            "class_distribution": {
                "IS110": route_c.get("IS110", 0),
                "IS1111": route_c.get("IS1111", 0),
                "NEGATIVE": route_c.get("NEGATIVE", 0),
            },
            "n_positive_total": len(pos_sub),
            "n_positive_verifier_passed": n_pos_pass,
            "verifier_pass_rate_all": round(n_pass / max(1, n), 4),
            "verifier_pass_rate_positive": round(n_pos_pass / max(1, len(pos_sub)), 4),
            "multi_orf_count": n_multi,
            "multi_orf_ratio": round(n_multi / max(1, n), 4),
            "escalation_flagged_count": n_esc,
            "domain_distribution_all": dict(dom_c),
            "domain_distribution_positive": dict(pos_dom_c),
        }

    unseen_recs = [r for r in recs if r.get("is_strict_unseen")]
    seen_recs = [r for r in recs if not r.get("is_strict_unseen")]
    summary = {
        "stage": "phase3_stage1_nollm",
        "n_genomes_total_scanned": n_genomes_total,
        "n_candidates_total": len(recs),
        "all_794": _summarize(recs),
        "strict_unseen_342": _summarize(unseen_recs),
        "seen_in_train_or_calib_452": _summarize(seen_recs),
    }
    STAGE1_SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Phase 3 Stage 1 DONE] ->", STAGE1_SUMMARY_JSON, flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


# ---------------------------------------------------------------------------
# 阶段二 A：MMseqs2 新颖度审计
# ---------------------------------------------------------------------------
def run_stage2_novelty() -> dict[str, Any]:
    s1_map = _load_jsonl_map(STAGE1_JSONL)
    if not s1_map:
        raise FileNotFoundError(f"Missing Stage 1 output: {STAGE1_JSONL}")

    ref_fa = OUT_DIR / "known_ref_proteins.faa"
    ref_counts: dict[str, int] = {}
    ref_lines: list[str] = []

    def _add_fasta(prefix: str, path: Path) -> int:
        if not path.exists():
            return 0
        cnt = 0
        for rec in SeqIO.parse(str(path), "fasta"):
            aa = str(rec.seq).strip().upper().replace("*", "")
            if len(aa) >= 60:
                ref_lines.append(f">{prefix}|{rec.id}\n{aa}\n")
                cnt += 1
        return cnt

    ref_counts["layer3_50"] = _add_fasta("L3", ROOT / "data/gold_standard/gold_standard_proteins.faa")
    ref_counts["layer3b_30"] = _add_fasta("L3B", ROOT / "data/gold_standard/layer3b_prospective_30_proteins.faa")
    ref_counts["isfinder_known"] = _add_fasta("ISFINDER", ROOT / "data/_tmp_phase3_discovery/isfinder_known_ref.faa")

    # v5 real_boundary_loci.jsonl
    v5_cnt = 0
    v5_p = ROOT / "data/v5_train/real_boundary_loci.jsonl"
    if v5_p.exists():
        for ln in v5_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            aa = str(obj.get("aa") or obj.get("orf_protein") or "").strip().upper().replace("*", "")
            if len(aa) < 60 and obj.get("seq"):
                # 若无 AA 字段则从元素内找最长 ORF 翻译
                import pyrodigal
                gf = pyrodigal.GeneFinder(meta=True)
                genes = list(gf.find_genes(str(obj["seq"]).upper()))
                if genes:
                    g = max(genes, key=lambda x: x.end - x.begin)
                    aa = g.translate().upper().replace("*", "")
            if len(aa) >= 60:
                lid = str(obj.get("locus_id", f"v5_{v5_cnt}"))
                ref_lines.append(f">V5|{lid}\n{aa}\n")
                v5_cnt += 1
    ref_counts["v5_real_boundary"] = v5_cnt

    # v7_1_distill_pool.jsonl (仅阳性 IS110/IS1111)
    pool_cnt = 0
    pool_p = ROOT / "data/v7_1_distill_pool.jsonl"
    if pool_p.exists():
        for ln in pool_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if str(obj.get("gt_subtype", "")).upper() not in ("IS110", "IS1111"):
                continue
            aa = str(obj.get("aa") or obj.get("orf_protein") or "").strip().upper().replace("*", "")
            if len(aa) >= 60:
                lid = str(obj.get("locus_id", f"pool_{pool_cnt}"))
                ref_lines.append(f">V71POOL|{lid}\n{aa}\n")
                pool_cnt += 1
    ref_counts["v7_1_distill_pool_pos"] = pool_cnt

    ref_fa.write_text("".join(ref_lines), encoding="utf-8")

    # 导出 Stage 1 全部阳性候选蛋白
    q_fa = OUT_DIR / "stage1_pos_proteins.faa"
    pos_ids: list[str] = []
    q_lines: list[str] = []
    for lid, rec in sorted(s1_map.items()):
        if str(rec.get("assigned_route", "")).upper() in ("IS110", "IS1111"):
            aa = str(rec.get("aa_seq", "")).strip().upper().replace("*", "")
            if len(aa) >= 50:
                pos_ids.append(lid)
                q_lines.append(f">{lid}\n{aa}\n")
    q_fa.write_text("".join(q_lines), encoding="utf-8")

    out_m8 = OUT_DIR / "stage1_pos_vs_known_ref.m8"
    tmp_dir = OUT_DIR / "_tmp_mmseqs_novelty"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "mmseqs", "easy-search",
        os.path.relpath(q_fa, ROOT),
        os.path.relpath(ref_fa, ROOT),
        os.path.relpath(out_m8, ROOT),
        os.path.relpath(tmp_dir, ROOT),
        "-s", "7.5", "-e", "1e-3", "--max-seqs", "100",
        "--format-output", "query,target,pident,alnlen,evalue,bits,qcov,tcov",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"mmseqs easy-search failed (rc={proc.returncode}):\n{proc.stderr[-1500:]}\n{proc.stdout[-800:]}")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    best_hit: dict[str, dict[str, Any]] = {}
    if out_m8.exists():
        for ln in out_m8.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            q, t, pid_s, aln_s, ev_s, bits_s, qcov_s, tcov_s = ln.split("\t")
            # 防止历史已见样本与自身在 V71POOL/V5 中自比对命中 100%（对严格未见样本永不触发）
            if t == f"V71POOL|{q}" or t == f"V5|{q}":
                continue
            pid = float(pid_s)
            if pid <= 1.0:
                pid *= 100.0
            cur = best_hit.get(q)
            if cur is None or pid > cur["max_pident"]:
                best_hit[q] = {
                    "max_pident": round(pid, 2),
                    "best_ref_target": t,
                    "alnlen": int(aln_s),
                    "evalue": float(ev_s),
                    "qcov": round(float(qcov_s), 4),
                    "tcov": round(float(tcov_s), 4),
                }

    per_locus: dict[str, dict[str, Any]] = {}
    all_buckets = Counter()
    unseen_buckets = Counter()
    unseen_by_subtype_bucket: dict[str, Counter] = {"IS110": Counter(), "IS1111": Counter()}
    for lid in pos_ids:
        rec = s1_map[lid]
        hit = best_hit.get(lid) or {
            "max_pident": 0.0,
            "best_ref_target": "NO_HIT",
            "alnlen": 0,
            "evalue": None,
            "qcov": 0.0,
            "tcov": 0.0,
        }
        bkt = _novelty_bucket(hit["max_pident"])
        hit["bucket"] = bkt
        hit["is_strict_unseen"] = bool(rec.get("is_strict_unseen"))
        hit["assigned_route"] = str(rec.get("assigned_route", "")).upper()
        per_locus[lid] = hit
        all_buckets[bkt] += 1
        if rec.get("is_strict_unseen"):
            unseen_buckets[bkt] += 1
            rt = hit["assigned_route"]
            if rt in unseen_by_subtype_bucket:
                unseen_by_subtype_bucket[rt][bkt] += 1

    bucket_order = ["<30%", "30%-50%", "50%-80%", ">=80%"]
    out = {
        "reference_db_counts": ref_counts,
        "reference_db_total": sum(ref_counts.values()),
        "n_stage1_positives_audited_all": len(pos_ids),
        "n_stage1_positives_audited_strict_unseen": sum(unseen_buckets.values()),
        "buckets_all_positives": {b: all_buckets.get(b, 0) for b in bucket_order},
        "buckets_strict_unseen_positives": {b: unseen_buckets.get(b, 0) for b in bucket_order},
        "buckets_strict_unseen_by_subtype": {
            rt: {b: unseen_by_subtype_bucket[rt].get(b, 0) for b in bucket_order}
            for rt in ("IS110", "IS1111")
        },
        "per_locus": per_locus,
    }
    NOVELTY_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Phase 3 Stage 2a Novelty Audit DONE] ->", NOVELTY_JSON, flush=True)
    print(
        json.dumps({k: v for k, v in out.items() if k != "per_locus"}, indent=2, ensure_ascii=False),
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# 阶段二 B：严格未见池冻结版 v7.1 Local 7B (0% API) 复核
# ---------------------------------------------------------------------------
def run_stage2_local7b() -> dict[str, Any]:
    s1_map = _load_jsonl_map(STAGE1_JSONL)
    prof_map = _load_jsonl_map(PROFILES_CACHE_JSONL)
    nov = json.loads(NOVELTY_JSON.read_text(encoding="utf-8"))
    nov_per = nov.get("per_locus") or {}
    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(NCBI187_FNA), "fasta")}

    # Plan A 严格零泄露筛选：仅在 is_strict_unseen == True 中选取
    # 涵盖：全部 Stage 1 校验通过的阳性候选 + 高熵/JS冲突/多拷贝/<50%远源重点候选
    targets: list[tuple[str, list[str]]] = []
    for lid in sorted(s1_map.keys()):
        r = s1_map[lid]
        if not r.get("is_strict_unseen"):
            continue
        reasons: list[str] = []
        is_pos = str(r.get("assigned_route", "")).upper() in ("IS110", "IS1111")
        if is_pos and r.get("verifier_passed"):
            reasons.append("stage1_pos_passed")
        if is_pos and float((nov_per.get(lid) or {}).get("max_pident", 100.0)) < 50.0:
            reasons.append("remote_lt50")
        if r.get("is_multi_orf"):
            reasons.append("multi_orf")
        if r.get("escalate_flag"):
            reasons.append("high_entropy_or_conflict")
        if reasons:
            targets.append((lid, reasons))

    done_ids = load_done_ids(STAGE2_LOCAL_JSONL)
    print(
        f"[Phase 3 Stage 2b Local 7B] Strict-Unseen targets={len(targets)}, done={len(done_ids)}, "
        f"remaining={len(targets) - len(done_ids)}",
        flush=True,
    )

    if len(done_ids) < len(targets):
        models = load_v6_models()
        runner = Local7BV6Runner(V71_DPO_DIR, default_max_new_tokens=900)
        t0 = time.perf_counter()
        processed_now = 0
        try:
            for idx, (lid, t_reasons) in enumerate(targets, 1):
                if lid in done_ids:
                    continue
                seq = seqs[lid]
                fa_p = LOCUS_FA_DIR / f"{lid}.fa"
                profiles = prof_map[lid]["profiles"]
                packet, cand_lookup = build_counterfactual_packet(lid, lid, len(seq), profiles)
                user_msg = (
                    "请对以下位点的全部候选 ORF（含 LE Top-3 与 RE Top-3 完整物理折叠袋，无长原始序列）"
                    "分别评估 H1(IS110-LE)、H2(IS1111-RE) 与 H0(NEGATIVE) 假设并做出反事实裁决：\n"
                    + json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
                )
                msgs = [
                    {"role": "system", "content": V7_1_CF_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ]

                t_loc = time.perf_counter()
                attempts: list[dict[str, Any]] = []
                last_o_idx = 0
                for att in range(2):
                    raw_txt = runner.generate(msgs, max_new_tokens=900)
                    parsed = extract_strict_json(raw_txt)
                    o_idx, _, ver, _ = materialize_counterfactual_action(
                        seq=seq,
                        contig_id=lid,
                        input_fasta=str(fa_p),
                        profiles=profiles,
                        cand_lookup=cand_lookup,
                        parsed=parsed,
                        raw_output=raw_txt,
                        cnn2d=models["cnn2d"],
                        device=models["device"],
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
                fin_parsed = fin_ver.get("parsed") or {}
                err_codes = set(fin_ver.get("error_codes") or [])
                is_valid_json = ("ERR_INVALID_JSON" not in err_codes) and ("ERR_MISSING_FIELDS" not in err_codes) and isinstance(fin_ver.get("parsed"), dict)
                has_num_halluc = "ERR_NUMERIC_HALLUCINATION" in err_codes
                s3_sum = _extract_candidate_summary(profiles, last_o_idx, fin_parsed, seq)

                rec = {
                    "locus_id": lid,
                    "is_strict_unseen": True,
                    "selection_reasons": t_reasons,
                    "brain_used": "v7_1_local_7b",
                    "elapsed_sec": round(time.perf_counter() - t_loc, 3),
                    "n_attempts": len(attempts),
                    "orf_idx_used": last_o_idx,
                    "assigned_route": str(fin_parsed.get("assigned_route", "NEGATIVE")).upper(),
                    "is_valid_is": bool(fin_parsed.get("is_valid_is")),
                    "verifier_passed": bool(fin_ver.get("passed")),
                    "valid_json": bool(is_valid_json),
                    "numeric_hallucination": bool(has_num_halluc),
                    "error_codes": list(fin_ver.get("error_codes") or []),
                    "s3_summary": s3_sum,
                    "final_verification": fin_ver,
                }
                append_jsonl(STAGE2_LOCAL_JSONL, rec)
                done_ids.add(lid)
                processed_now += 1

                if processed_now % 10 == 0 or idx == len(targets):
                    el = time.perf_counter() - t0
                    rate = el / max(1, processed_now)
                    rem = (len(targets) - len(done_ids)) * rate
                    print(
                        f"  [Local 7B {len(done_ids)}/{len(targets)}] last={lid} "
                        f"pred={rec['assigned_route']} pass={rec['verifier_passed']} "
                        f"valid_json={rec['valid_json']} ({rate:.1f}s/locus, ETA {rem/60:.1f}m)",
                        flush=True,
                    )
        finally:
            runner.close()

    loc_map = _load_jsonl_map(STAGE2_LOCAL_JSONL)
    loc_recs = [loc_map[lid] for lid, _ in targets if lid in loc_map]
    n_tot = len(loc_recs)
    n_valid_json = sum(1 for r in loc_recs if r.get("valid_json"))
    n_halluc = sum(1 for r in loc_recs if r.get("valid_json") and r.get("numeric_hallucination"))
    n_pass = sum(1 for r in loc_recs if r.get("verifier_passed"))
    cls_c = Counter(str(r.get("assigned_route", "NEGATIVE")).upper() for r in loc_recs)

    # 计算 NoLLM vs Local 7B 一致率
    agree_cls = 0
    both_pos_ious: list[float] = []
    for r in loc_recs:
        lid = r["locus_id"]
        s1_r = s1_map[lid]
        c1 = str(s1_r.get("assigned_route", "NEGATIVE")).upper()
        c2 = str(r.get("assigned_route", "NEGATIVE")).upper()
        if c1 == c2:
            agree_cls += 1
        if c1 in ("IS110", "IS1111") and c2 in ("IS110", "IS1111"):
            both_pos_ious.append(
                _compute_interval_iou(
                    (s1_r.get("final_verification") or {}).get("parsed"),
                    (r.get("final_verification") or {}).get("parsed"),
                )
            )

    summ = {
        "stage": "phase3_stage2_local7b_strict_unseen",
        "n_evaluated": n_tot,
        "class_distribution": {
            "IS110": cls_c.get("IS110", 0),
            "IS1111": cls_c.get("IS1111", 0),
            "NEGATIVE": cls_c.get("NEGATIVE", 0),
        },
        "verifier_pass_rate": round(n_pass / max(1, n_tot), 4),
        "valid_json_rate": round(n_valid_json / max(1, n_tot), 4),
        "conditional_numeric_hallucination_rate": round(n_halluc / max(1, n_valid_json), 4),
        "mean_latency_sec": round(float(np.mean([r["elapsed_sec"] for r in loc_recs])), 3) if loc_recs else 0.0,
        "nollm_vs_local7b_subtype_agreement": round(agree_cls / max(1, n_tot), 4),
        "nollm_vs_local7b_both_pos_count": len(both_pos_ious),
        "nollm_vs_local7b_both_pos_mean_iou": round(float(np.mean(both_pos_ious)), 4) if both_pos_ious else 0.0,
    }
    STAGE2_LOCAL_SUMMARY_JSON.write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Phase 3 Stage 2b Local 7B DONE] ->", STAGE2_LOCAL_SUMMARY_JSON, flush=True)
    print(json.dumps(summ, indent=2, ensure_ascii=False), flush=True)
    return summ


# ---------------------------------------------------------------------------
# 阶段二 C：精选 Top 25 高新颖度严格未见候选 -> 冻结版 v7.1 Full CF-BoN3 云端精修
# ---------------------------------------------------------------------------
def _select_top25_novel_unseen(
    s1_map: dict[str, dict[str, Any]],
    loc_map: dict[str, dict[str, Any]],
    nov_per: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    从严格未见池的 <30% 超远源与 30%-50% 远源桶精选 25 个 Top 候选（兼顾 IS110 与 IS1111 亚型，
    优先双域完整、低 FAKE_HAIRPIN、高 TPN、良好折叠及清晰 DNA 锚点/多拷贝特征）。
    """
    scored: list[dict[str, Any]] = []
    for lid, s1_r in s1_map.items():
        if not s1_r.get("is_strict_unseen"):
            continue
        rt_s1 = str(s1_r.get("assigned_route", "NEGATIVE")).upper()
        loc_r = loc_map.get(lid) or {}
        rt_loc = str(loc_r.get("assigned_route", "NEGATIVE")).upper()
        # 至少 NoLLM 或 Local 7B 为阳性，且主候选为阳性
        if rt_s1 not in ("IS110", "IS1111"):
            continue
        nv = nov_per.get(lid) or {"max_pident": 100.0, "bucket": ">=80%", "best_ref_target": "UNKNOWN"}
        pident = float(nv.get("max_pident", 100.0))
        bucket = str(nv.get("bucket", _novelty_bucket(pident)))
        if bucket not in ("<30%", "30%-50%"):
            continue

        s3 = s1_r.get("s3_summary") or {}
        fake_p = float(s3.get("fake_hairpin_prob") if s3.get("fake_hairpin_prob") is not None else 1.0)
        tpn = int(s3.get("tpn_total", 0) or 0)
        dual = bool(s3.get("is_dual_domain"))
        fold_ok = bool(s3.get("bridge_fold_valid"))
        mfe_nt = float(s3.get("mfe_per_nt") if s3.get("mfe_per_nt") is not None else 0.0)
        dna_anc = int(s3.get("dna_anc", 0) or 0)
        v_pass = bool(s1_r.get("verifier_passed"))
        agree_loc = (rt_loc == rt_s1)

        # 物理与新颖度综合优先级（不窥探云端结果，纯客观前置指标）
        priority = (
            (3.0 if bucket == "<30%" else 1.5)
            + (2.5 if dual else 0.0)
            + (1.5 if v_pass else 0.0)
            + (1.5 if fold_ok else 0.0)
            + (1.2 if agree_loc else 0.0)
            + 2.0 * max(0.0, 1.0 - fake_p)
            + min(2.0, tpn / 8.0)
            + min(1.0, max(0.0, -mfe_nt) * 2.0)
            + (0.8 if dna_anc else 0.0)
            + (0.5 if s1_r.get("is_multi_orf") else 0.0)
        )
        scored.append({
            "locus_id": lid,
            "subtype": rt_s1,
            "bucket": bucket,
            "max_pident": pident,
            "priority": round(priority, 4),
            "is_dual_domain": dual,
            "is_multi_orf": bool(s1_r.get("is_multi_orf")),
            "dna_anchor_type": s3.get("dna_anchor_type", "none"),
            "fake_hairpin_prob": fake_p,
            "tpn_total": tpn,
        })

    scored.sort(key=lambda x: x["priority"], reverse=True)

    # 兼顾 <30% 超远源、IS1111 亚型与多拷贝代表性，先锁各子桶高分再补齐至 25
    selected: list[dict[str, Any]] = []
    sel_ids: set[str] = set()

    def _take(pool: list[dict[str, Any]], k: int) -> None:
        taken = 0
        for item in pool:
            if taken >= k or len(selected) >= 25:
                break
            if item["locus_id"] in sel_ids:
                continue
            selected.append(item)
            sel_ids.add(item["locus_id"])
            taken += 1

    # 1) 优先纳入 <30% 超远源桶中双域高质量候选（最多 10 个，且确保 IS110/IS1111 均入选）
    _take([x for x in scored if x["bucket"] == "<30%" and x["subtype"] == "IS1111"], 4)
    _take([x for x in scored if x["bucket"] == "<30%" and x["subtype"] == "IS110"], 6)
    # 2) 确保 IS1111 亚型（尤其是含亚末端 IR 锚定的高质量 IS1111）在 25 例中至少占 ~8-10 例
    _take([x for x in scored if x["subtype"] == "IS1111" and "subterminal_ir" in str(x["dna_anchor_type"])], 5)
    _take([x for x in scored if x["subtype"] == "IS1111"], 4)
    # 3) 确保至少包含 3 例高优先级多拷贝位点（便于 Case 3 解析）
    _take([x for x in scored if x["is_multi_orf"]], 3)
    # 4) 按综合优先级补齐至 25 例
    _take(scored, 25)

    # 若 <50% 严格未见池不足 25 例，从 50%-80% 严格未见阳性按同等物理优先级补足并显式标注
    if len(selected) < 25:
        extra: list[dict[str, Any]] = []
        for lid, s1_r in s1_map.items():
            if not s1_r.get("is_strict_unseen") or lid in sel_ids:
                continue
            rt_s1 = str(s1_r.get("assigned_route", "NEGATIVE")).upper()
            if rt_s1 not in ("IS110", "IS1111"):
                continue
            nv = nov_per.get(lid) or {"max_pident": 100.0, "bucket": ">=80%"}
            if nv.get("bucket") != "50%-80%":
                continue
            s3 = s1_r.get("s3_summary") or {}
            fake_p = float(s3.get("fake_hairpin_prob") if s3.get("fake_hairpin_prob") is not None else 1.0)
            tpn = int(s3.get("tpn_total", 0) or 0)
            pri = (2.5 if s3.get("is_dual_domain") else 0.0) + 2.0 * max(0.0, 1.0 - fake_p) + min(2.0, tpn / 8.0)
            extra.append({
                "locus_id": lid,
                "subtype": rt_s1,
                "bucket": "50%-80%",
                "max_pident": float(nv.get("max_pident", 50.0)),
                "priority": round(pri, 4),
                "is_dual_domain": bool(s3.get("is_dual_domain")),
                "is_multi_orf": bool(s1_r.get("is_multi_orf")),
                "dna_anchor_type": s3.get("dna_anchor_type", "none"),
                "fake_hairpin_prob": fake_p,
                "tpn_total": tpn,
            })
        extra.sort(key=lambda x: x["priority"], reverse=True)
        _take(extra, 25 - len(selected))

    return selected


def run_stage2_top25_cloud() -> dict[str, Any]:
    s1_map = _load_jsonl_map(STAGE1_JSONL)
    loc_map = _load_jsonl_map(STAGE2_LOCAL_JSONL)
    prof_map = _load_jsonl_map(PROFILES_CACHE_JSONL)
    nov = json.loads(NOVELTY_JSON.read_text(encoding="utf-8"))
    nov_per = nov.get("per_locus") or {}
    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(NCBI187_FNA), "fasta")}

    if STAGE2_TOP25_IDS_JSON.exists():
        selected = json.loads(STAGE2_TOP25_IDS_JSON.read_text(encoding="utf-8"))
    else:
        selected = _select_top25_novel_unseen(s1_map, loc_map, nov_per)
        STAGE2_TOP25_IDS_JSON.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")

    done_ids = load_done_ids(STAGE2_TOP25_CLOUD_JSONL)
    print(
        f"[Phase 3 Stage 2c Top-25 Cloud] Selected={len(selected)}, done={len(done_ids)}",
        flush=True,
    )

    if len(done_ids) < len(selected):
        models = load_v6_models()
        client = SafeDeepSeekClient(min_interval=0.5, timeout=90.0, max_retries=6)
        for idx, item in enumerate(selected, 1):
            lid = item["locus_id"]
            if lid in done_ids:
                continue
            seq = seqs[lid]
            fa_p = LOCUS_FA_DIR / f"{lid}.fa"
            profiles = prof_map[lid]["profiles"]
            t0 = time.perf_counter()
            res = run_v7_1_locus(
                locus_id=lid,
                contig_id=lid,
                seq=seq,
                input_fasta=str(fa_p),
                profiles=profiles,
                cnn2d=models["cnn2d"],
                device=models["device"],
                client=client,
                cloud_mode="all",
                n_bon=3,
            )
            fin_ver = res["final_verification"]
            parsed = fin_ver.get("parsed") or {}
            orf_idx = int(res.get("orf_idx_used", 0))
            s3_sum = _extract_candidate_summary(profiles, orf_idx, parsed, seq)
            rec = {
                "locus_id": lid,
                "is_strict_unseen": True,
                "selection_meta": item,
                "brain_used": "v7_1_full_cf_bon3",
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "orf_idx_used": orf_idx,
                "assigned_route": str(parsed.get("assigned_route", "NEGATIVE")).upper(),
                "is_valid_is": bool(parsed.get("is_valid_is")),
                "verifier_passed": bool(fin_ver.get("passed")),
                "error_codes": list(fin_ver.get("error_codes") or []),
                "api_usage": res.get("api_usage") or {},
                "s3_summary": s3_sum,
                "final_verification": fin_ver,
            }
            append_jsonl(STAGE2_TOP25_CLOUD_JSONL, rec)
            done_ids.add(lid)
            print(
                f"  [Top-25 Cloud {idx}/{len(selected)}] {lid} ({item['bucket']}, pid={item['max_pident']}%): "
                f"cloud={rec['assigned_route']}({s3_sum['ncr_side']}) "
                f"[{s3_sum['rna_start']},{s3_sum['rna_end']}) pass={rec['verifier_passed']} "
                f"calls={rec['api_usage'].get('calls', 0)}",
                flush=True,
            )

    cld_map = _load_jsonl_map(STAGE2_TOP25_CLOUD_JSONL)
    consensus = _compute_top25_consensus(selected, s1_map, loc_map, cld_map)
    print("[Phase 3 Stage 2c Top-25 Consensus]", json.dumps(consensus, indent=2, ensure_ascii=False), flush=True)
    return consensus


def _compute_top25_consensus(
    selected: list[dict[str, Any]],
    s1_map: dict[str, dict[str, Any]],
    loc_map: dict[str, dict[str, Any]],
    cld_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    n = len(selected)
    agree_all3 = 0
    agree_nollm_loc = 0
    agree_nollm_cld = 0
    agree_loc_cld = 0

    iou_nl_all: list[float] = []
    iou_nc_all: list[float] = []
    iou_lc_all: list[float] = []
    iou_nl_pos: list[float] = []
    iou_nc_pos: list[float] = []
    iou_lc_pos: list[float] = []

    for item in selected:
        lid = item["locus_id"]
        p_n = ((s1_map.get(lid) or {}).get("final_verification") or {}).get("parsed") or {}
        p_l = ((loc_map.get(lid) or {}).get("final_verification") or {}).get("parsed") or {}
        p_c = ((cld_map.get(lid) or {}).get("final_verification") or {}).get("parsed") or {}

        r_n = str(p_n.get("assigned_route", "NEGATIVE")).upper()
        r_l = str(p_l.get("assigned_route", "NEGATIVE")).upper()
        r_c = str(p_c.get("assigned_route", "NEGATIVE")).upper()

        if r_n == r_l:
            agree_nollm_loc += 1
        if r_n == r_c:
            agree_nollm_cld += 1
        if r_l == r_c:
            agree_loc_cld += 1
        if r_n == r_l == r_c:
            agree_all3 += 1

        i_nl = _compute_interval_iou(p_n, p_l)
        i_nc = _compute_interval_iou(p_n, p_c)
        i_lc = _compute_interval_iou(p_l, p_c)
        iou_nl_all.append(i_nl)
        iou_nc_all.append(i_nc)
        iou_lc_all.append(i_lc)
        if r_n in ("IS110", "IS1111") and r_l in ("IS110", "IS1111"):
            iou_nl_pos.append(i_nl)
        if r_n in ("IS110", "IS1111") and r_c in ("IS110", "IS1111"):
            iou_nc_pos.append(i_nc)
        if r_l in ("IS110", "IS1111") and r_c in ("IS110", "IS1111"):
            iou_lc_pos.append(i_lc)

    mean_3way_all = float(np.mean([(a + b + c) / 3.0 for a, b, c in zip(iou_nl_all, iou_nc_all, iou_lc_all)])) if n else 0.0
    pos_triples = [
        (a + b + c) / 3.0
        for item, a, b, c in zip(selected, iou_nl_all, iou_nc_all, iou_lc_all)
        if str((((s1_map.get(item["locus_id"]) or {}).get("final_verification") or {}).get("parsed") or {}).get("assigned_route", "")).upper() in ("IS110", "IS1111")
        and str((((loc_map.get(item["locus_id"]) or {}).get("final_verification") or {}).get("parsed") or {}).get("assigned_route", "")).upper() in ("IS110", "IS1111")
        and str((((cld_map.get(item["locus_id"]) or {}).get("final_verification") or {}).get("parsed") or {}).get("assigned_route", "")).upper() in ("IS110", "IS1111")
    ]
    return {
        "n_top_candidates": n,
        "subtype_agreement_all3": round(agree_all3 / max(1, n), 4),
        "subtype_agreement_all3_count": f"{agree_all3}/{n}",
        "subtype_agreement_nollm_vs_local7b": round(agree_nollm_loc / max(1, n), 4),
        "subtype_agreement_nollm_vs_cloud": round(agree_nollm_cld / max(1, n), 4),
        "subtype_agreement_local7b_vs_cloud": round(agree_loc_cld / max(1, n), 4),
        "mean_pairwise_iou_all25": {
            "nollm_vs_local7b": round(float(np.mean(iou_nl_all)), 4) if iou_nl_all else 0.0,
            "nollm_vs_cloud": round(float(np.mean(iou_nc_all)), 4) if iou_nc_all else 0.0,
            "local7b_vs_cloud": round(float(np.mean(iou_lc_all)), 4) if iou_lc_all else 0.0,
            "three_way_average": round(mean_3way_all, 4),
        },
        "mean_pairwise_iou_when_both_positive": {
            "nollm_vs_local7b": round(float(np.mean(iou_nl_pos)), 4) if iou_nl_pos else 0.0,
            "nollm_vs_cloud": round(float(np.mean(iou_nc_pos)), 4) if iou_nc_pos else 0.0,
            "local7b_vs_cloud": round(float(np.mean(iou_lc_pos)), 4) if iou_lc_pos else 0.0,
            "three_way_all_positive_count": len(pos_triples),
            "three_way_all_positive_mean_iou": round(float(np.mean(pos_triples)), 4) if pos_triples else 0.0,
        },
        "cloud_total_http_calls": sum(
            int(((cld_map.get(it["locus_id"]) or {}).get("api_usage") or {}).get("calls", 0))
            for it in selected
        ),
    }


# ---------------------------------------------------------------------------
# 阶段三：本地 AlphaFold 3 + 离线 Foldseek 3D 结构验证与最终交付包导出
# ---------------------------------------------------------------------------
def _run_local_af3_isolated(job_name: str, seq: str, a3m_str: str) -> dict[str, Any]:
    """在 results/v7_1_phase3/af3/ 隔离目录下调用本地 AlphaFold 3（支持断点复用）。"""
    in_dir = AF3_OUT_ROOT / "inputs"
    out_dir = AF3_OUT_ROOT / "outputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    jname = job_name.lower()
    pred_dir = out_dir / jname
    model_cif = pred_dir / f"{jname}_model.cif"
    summary_json = pred_dir / f"{jname}_summary_confidences.json"
    conf_json = pred_dir / f"{jname}_confidences.json"
    json_path = in_dir / f"{jname}.json"

    af3_in = {
        "name": jname,
        "modelSeeds": [1],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "unpairedMsa": a3m_str,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
        "dialect": "alphafold3",
        "version": 3,
    }
    json_path.write_text(json.dumps(af3_in, indent=2), encoding="utf-8")

    elapsed = 0.0
    if not (model_cif.exists() and summary_json.exists() and conf_json.exists()):
        t0 = time.perf_counter()
        env = os.environ.copy()
        env["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["PATH"] = f"{AF3_DIR / 'hmmer/bin'}:{env.get('PATH', '')}"
        cmd = [
            AF3_PY,
            str(AF3_DIR / "run_alphafold.py"),
            f"--json_path={json_path.resolve()}",
            f"--model_dir={AF3_DIR / 'models'}",
            f"--db_dir={AF3_DIR / 'models'}",
            f"--output_dir={out_dir.resolve()}",
            "--max_template_date=9999-01-01",
            "--run_data_pipeline=False",
            "--force_output_dir=true",
        ]
        log_f = AF3_OUT_ROOT / f"af3_{jname}.log"
        print(f"  [Local AF3 START] {job_name} (len={len(seq)} aa)...", flush=True)
        with log_f.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=str(AF3_DIR), env=env, stdout=lf, stderr=subprocess.STDOUT)
        elapsed = round(time.perf_counter() - t0, 1)
        if proc.returncode != 0 or not model_cif.exists():
            tail = log_f.read_text(encoding="utf-8", errors="ignore")[-1200:]
            raise RuntimeError(f"AF3 failed on {job_name} (rc={proc.returncode}):\n{tail}")
        print(f"  [Local AF3 DONE] {job_name} in {elapsed}s -> {model_cif}", flush=True)
    else:
        print(f"  [Local AF3 CACHED] {job_name} -> {model_cif}", flush=True)

    summ = json.loads(summary_json.read_text(encoding="utf-8"))
    conf = json.loads(conf_json.read_text(encoding="utf-8"))
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure(job_name, str(model_cif))
    res_plddt = [float(res["CA"].get_bfactor()) for res in struct[0]["A"] if "CA" in res]
    plddt_arr = np.array(res_plddt, dtype=float)
    pae_mat = np.array(conf["pae"], dtype=float)

    return {
        "job_name": jname,
        "model_cif": str(model_cif),
        "elapsed_sec": elapsed,
        "ptm": round(float(summ.get("ptm", 0.0)), 4),
        "ranking_score": round(float(summ.get("ranking_score", 0.0)), 4),
        "mean_plddt": round(float(plddt_arr.mean()), 2),
        "median_plddt": round(float(np.median(plddt_arr)), 2),
        "frac_plddt_ge70": round(float(np.mean(plddt_arr >= 70.0)), 4),
        "mean_pae": round(float(pae_mat.mean()), 2),
    }


def _safe_fetch_organisms(assemblies: list[str]) -> dict[str, str]:
    """安全查询 NCBI 物种名，若离线或限流则平稳回退至 assembly ID，绝不阻塞导出。"""
    uniq = sorted({a for a in assemblies if a})
    cache_p = OUT_DIR / "assembly_organisms_cache.json"
    cached: dict[str, str] = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    missing = [a for a in uniq if a not in cached]
    if missing:
        try:
            fetched = fetch_assembly_organisms(missing)
            if isinstance(fetched, dict):
                cached.update(fetched)
        except Exception as e:
            print(f"[Warn] fetch_assembly_organisms fallback due to: {e}", flush=True)
        for a in missing:
            cached.setdefault(a, a)
        cache_p.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")
    return cached


def run_stage3_structure_and_export() -> dict[str, Any]:
    s1_summary = json.loads(STAGE1_SUMMARY_JSON.read_text(encoding="utf-8"))
    nov = json.loads(NOVELTY_JSON.read_text(encoding="utf-8"))
    nov_per = nov.get("per_locus") or {}
    loc_summary = json.loads(STAGE2_LOCAL_SUMMARY_JSON.read_text(encoding="utf-8"))
    selected = json.loads(STAGE2_TOP25_IDS_JSON.read_text(encoding="utf-8"))

    s1_map = _load_jsonl_map(STAGE1_JSONL)
    loc_map = _load_jsonl_map(STAGE2_LOCAL_JSONL)
    cld_map = _load_jsonl_map(STAGE2_TOP25_CLOUD_JSONL)
    consensus = _compute_top25_consensus(selected, s1_map, loc_map, cld_map)

    # 1. 挑选 Top 5-8（目标 7 个）跨不同基因组、双域完整且三模型共识的远源新候选做本地 AF3 + 离线 Foldseek
    #    优先 <30% 超远源，其次 30%-50% 桶内兼顾 IS1111（至多 2 个不同基因组）与最低 max_pident 的 IS110（补足至 7 个）
    af3_candidates: list[dict[str, Any]] = []
    seen_af3: set[str] = set()
    seen_assemblies: set[str] = set()
    max_af3_targets = 7

    def _is_3model_pos_consensus(lid: str) -> bool:
        r1 = str((s1_map.get(lid) or {}).get("assigned_route", "")).upper()
        rl = str((loc_map.get(lid) or {}).get("assigned_route", "")).upper()
        rc = str((cld_map.get(lid) or {}).get("assigned_route", "")).upper()
        return r1 == rl == rc and rc in ("IS110", "IS1111")

    def _pick_af3(candidates_iter, pred_fn, limit: int, dedup_assembly: bool = True) -> None:
        cnt = 0
        for it in candidates_iter:
            if cnt >= limit or len(af3_candidates) >= max_af3_targets:
                break
            lid = it["locus_id"]
            if lid in seen_af3:
                continue
            asm = str((s1_map.get(lid) or {}).get("assembly", ""))
            if dedup_assembly and asm and asm in seen_assemblies:
                continue
            aa = str((s1_map.get(lid) or {}).get("aa_seq", "")).strip()
            if len(aa) < 120:
                continue
            if pred_fn(it, lid):
                af3_candidates.append(it)
                seen_af3.add(lid)
                if asm:
                    seen_assemblies.add(asm)
                cnt += 1

    # (a) 若严格未见池存在 <30% 超远源，优先全收（按不同基因组去重）
    _pick_af3(
        sorted(selected, key=lambda x: (not x["is_dual_domain"], x["max_pident"])),
        lambda it, lid: it["bucket"] == "<30%" and _is_3model_pos_consensus(lid),
        max_af3_targets,
        dedup_assembly=True,
    )
    # (b) 优先纳入 30%-50% 桶内跨不同基因组的双域三模型共识 IS1111（至多 2 个，兼顾亚型多样性）
    _pick_af3(
        sorted(selected, key=lambda x: (not x["is_dual_domain"], x["max_pident"])),
        lambda it, lid: it["subtype"] == "IS1111" and it["is_dual_domain"] and _is_3model_pos_consensus(lid),
        2,
        dedup_assembly=True,
    )
    # (c) 按 max_pident 由低到高纳入不同基因组的双域三模型共识 IS110，补足至 7 个
    _pick_af3(
        sorted(selected, key=lambda x: (not x["is_dual_domain"], x["max_pident"])),
        lambda it, lid: it["is_dual_domain"] and _is_3model_pos_consensus(lid),
        max_af3_targets - len(af3_candidates),
        dedup_assembly=True,
    )
    # (d) 兜底：若仍不足 6 个则放宽基因组去重
    if len(af3_candidates) < 6:
        _pick_af3(
            sorted(selected, key=lambda x: (not x["is_dual_domain"], x["max_pident"])),
            lambda it, lid: str((cld_map.get(lid) or {}).get("assigned_route", "")).upper() in ("IS110", "IS1111"),
            6 - len(af3_candidates),
            dedup_assembly=False,
        )

    # 始终导出 FASTA 存档
    fa_lines = []
    for it in af3_candidates:
        lid = it["locus_id"]
        s1_r = s1_map[lid]
        aa = str(s1_r.get("aa_seq", "")).strip()
        fa_lines.append(
            f">{lid}|subtype={it['subtype']}|bucket={it['bucket']}|max_pident={it['max_pident']}|"
            f"dual={it['is_dual_domain']}|assembly={s1_r.get('assembly','')}\n{aa}\n"
        )
    AF3_FASTA.write_text("".join(fa_lines), encoding="utf-8")

    # 2. 本地 AF3 预测 + 离线 Foldseek 检索 PDB
    af3_ready = Path(AF3_PY).exists() and (AF3_DIR / "run_alphafold.py").exists() and FOLDSEEK_BIN.exists()
    struct_results: dict[str, Any] = {
        "local_af3_available": af3_ready,
        "foldseek_db": str(FOLDSEEK_DB),
        "candidates": {},
    }

    if af3_ready:
        msa_tmp = AF3_OUT_ROOT / "tmp_msa"
        msa_tmp.mkdir(parents=True, exist_ok=True)
        existing_msa_db = ROOT / "results/v6_1_af3/tmp_msa/local_is110_msa_db.faa"
        if existing_msa_db.exists() and existing_msa_db.stat().st_size > 10000:
            msa_db = existing_msa_db
        else:
            msa_db = msa_tmp / "local_is110_msa_db.faa"
            if not msa_db.exists():
                build_local_msa_db(msa_db)

        for it in af3_candidates:
            lid = it["locus_id"]
            aa = str(s1_map[lid].get("aa_seq", "")).strip()
            a3m_str, msa_depth = build_a3m_msa_for_query(
                lid,
                aa,
                Path(os.path.relpath(msa_db, ROOT)),
                Path(os.path.relpath(msa_tmp, ROOT)),
                max_hits=256,
            )
            af3_info = _run_local_af3_isolated(f"p3_{lid}", aa, a3m_str)
            fs_hits = run_offline_foldseek_search(
                foldseek_bin=FOLDSEEK_BIN,
                db_prefix=FOLDSEEK_DB,
                query_struct=Path(af3_info["model_cif"]),
                top_k=3,
            )
            struct_results["candidates"][lid] = {
                "locus_id": lid,
                "subtype": it["subtype"],
                "novelty_bucket": it["bucket"],
                "max_pident": it["max_pident"],
                "aa_len": len(aa),
                "msa_depth": msa_depth,
                "af3": af3_info,
                "foldseek_top3": fs_hits,
            }
            top1 = fs_hits[0] if fs_hits else {}
            print(
                f"  [Foldseek DONE] {lid}: pTM={af3_info['ptm']}, pLDDT={af3_info['mean_plddt']}, "
                f"Top1={top1.get('target', 'NONE')} (fident={top1.get('fident')}, "
                f"E={top1.get('evalue')}, prob={top1.get('prob')}, tTM={top1.get('ttmscore')})",
                flush=True,
            )

    STAGE3_STRUCT_JSON.write_text(json.dumps(struct_results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. 物种名映射 & 导出 phase3_novel_candidates_top25.csv
    assemblies = [str((s1_map.get(it["locus_id"]) or {}).get("assembly", "")) for it in selected]
    org_map = _safe_fetch_organisms(assemblies)

    csv_fields = [
        "rank", "locus_id", "assembly", "organism", "genome_contig_id",
        "is_strict_unseen", "novelty_bucket", "max_pident", "best_ref_target",
        "nollm_subtype", "local7b_subtype", "cloud_subtype", "three_model_subtype_consensus",
        "iou_nollm_local7b", "iou_nollm_cloud", "iou_local7b_cloud", "mean_3model_iou",
        "domain_status", "is_multi_orf", "n_orfs_in_bag", "orf_idx_used_cloud",
        "orf_start", "orf_end", "strand", "aa_len",
        "ncr_side", "rna_start", "rna_end", "rna_len",
        "mfe_kcal_mol", "mfe_per_nt", "fake_hairpin_prob", "subtype_fold_prob",
        "tpn_total", "tpn_tier", "dna_anchor_type",
        "af3_ptm", "af3_mean_plddt", "foldseek_top1_target", "foldseek_top1_fident",
        "foldseek_top1_evalue", "foldseek_top1_prob", "foldseek_top1_ttm",
    ]
    csv_rows: list[dict[str, Any]] = []
    for rank, it in enumerate(selected, 1):
        lid = it["locus_id"]
        s1_r = s1_map[lid]
        loc_r = loc_map.get(lid) or {}
        cld_r = cld_map.get(lid) or {}
        nv = nov_per.get(lid) or {}

        # 主展示坐标优先使用云端 Full CF-BoN3（若校验通过），否则回退 Stage 1
        primary = cld_r if cld_r.get("verifier_passed") else s1_r
        s3 = dict(primary.get("s3_summary") or s1_r.get("s3_summary") or {})
        # 若历史落盘摘要中 dot_bracket/mfe 因键名未填充，基于预测 rna_seq 实时补算真实 ViennaRNA MFE 与点括号串
        rna_seq_cur = str(s3.get("rna_seq") or "").strip()
        if rna_seq_cur and (not s3.get("dot_bracket") or abs(float(s3.get("mfe_kcal_mol") or 0.0)) < 1e-6):
            fi = fold_rna_fast(rna_seq_cur)
            db_str = str(fi.get("viennarna_dot_bracket") or fi.get("dot_bracket") or "")
            mfe_v = fi.get("mfe_kcal_mol")
            if mfe_v is not None:
                s3["dot_bracket"] = db_str
                s3["mfe_kcal_mol"] = round(float(mfe_v), 2)
                s3["mfe_per_nt"] = round(float(mfe_v) / max(1, len(rna_seq_cur)), 4)
            # 同步回写内存中的 primary，供后续 case_studies_top3.md 直接读取
            primary["s3_summary"] = s3

        p_n = (s1_r.get("final_verification") or {}).get("parsed") or {}
        p_l = (loc_r.get("final_verification") or {}).get("parsed") or {}
        p_c = (cld_r.get("final_verification") or {}).get("parsed") or {}
        r_n = str(p_n.get("assigned_route", "NEGATIVE")).upper()
        r_l = str(p_l.get("assigned_route", "NEGATIVE")).upper()
        r_c = str(p_c.get("assigned_route", "NEGATIVE")).upper()

        i_nl = _compute_interval_iou(p_n, p_l)
        i_nc = _compute_interval_iou(p_n, p_c)
        i_lc = _compute_interval_iou(p_l, p_c)

        st = struct_results["candidates"].get(lid) or {}
        af3_i = st.get("af3") or {}
        fs1 = (st.get("foldseek_top3") or [{}])[0]

        asm = str(s1_r.get("assembly", ""))
        csv_rows.append({
            "rank": rank,
            "locus_id": lid,
            "assembly": asm,
            "organism": org_map.get(asm, asm),
            "genome_contig_id": str(s1_r.get("genome_contig_id", "")),
            "is_strict_unseen": True,
            "novelty_bucket": str(nv.get("bucket", it["bucket"])),
            "max_pident": float(nv.get("max_pident", it["max_pident"])),
            "best_ref_target": str(nv.get("best_ref_target", "NO_HIT")),
            "nollm_subtype": r_n,
            "local7b_subtype": r_l,
            "cloud_subtype": r_c,
            "three_model_subtype_consensus": (r_n == r_l == r_c),
            "iou_nollm_local7b": i_nl,
            "iou_nollm_cloud": i_nc,
            "iou_local7b_cloud": i_lc,
            "mean_3model_iou": round((i_nl + i_nc + i_lc) / 3.0, 4),
            "domain_status": str(s3.get("domain_status", "NONE")),
            "is_multi_orf": bool(s1_r.get("is_multi_orf")),
            "n_orfs_in_bag": int(s1_r.get("n_orfs_in_bag", 1)),
            "orf_idx_used_cloud": int(cld_r.get("orf_idx_used", 0)),
            "orf_start": s3.get("orf_start"),
            "orf_end": s3.get("orf_end"),
            "strand": s3.get("strand") or s3.get("orf_strand"),
            "aa_len": s3.get("aa_len"),
            "ncr_side": s3.get("ncr_side"),
            "rna_start": s3.get("rna_start"),
            "rna_end": s3.get("rna_end"),
            "rna_len": s3.get("rna_len"),
            "mfe_kcal_mol": s3.get("mfe_kcal_mol"),
            "mfe_per_nt": s3.get("mfe_per_nt"),
            "fake_hairpin_prob": s3.get("fake_hairpin_prob"),
            "subtype_fold_prob": s3.get("subtype_fold_prob"),
            "tpn_total": s3.get("tpn_total"),
            "tpn_tier": s3.get("tpn_tier"),
            "dna_anchor_type": s3.get("dna_anchor_type"),
            "af3_ptm": af3_i.get("ptm", ""),
            "af3_mean_plddt": af3_i.get("mean_plddt", ""),
            "foldseek_top1_target": fs1.get("target", ""),
            "foldseek_top1_fident": fs1.get("fident", ""),
            "foldseek_top1_evalue": fs1.get("evalue", ""),
            "foldseek_top1_prob": fs1.get("prob", ""),
            "foldseek_top1_ttm": fs1.get("ttmscore", ""),
        })

    with FINAL_TOP25_CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(csv_rows)

    # 4. 生成精选 Top 3 案例研究报告（case_studies_top3.md）
    _write_case_studies_md(csv_rows, s1_map, loc_map, cld_map, struct_results)

    # 5. 写入最终总表 phase3_summary.json
    final_summary = {
        "version": "v7.1_phase3_ncbi187_plan_a_strict_unseen",
        "frozen_policy": {
            "calibration_file": str(DEFAULT_CALIBRATION_PATH),
            "local_7b_adapter": V71_DPO_DIR,
            "zero_leakage_protocol": "Stage 1 screens all 794 loci and tags is_strict_unseen (342 loci strictly excluded from v7.1 distill/SFT/DPO, val60, v6 pool300, cnn2d). Stage 2 Local 7B, Top-25 Cloud CF-BoN3, and Stage 3 AF3+Foldseek operate strictly within the 342 unseen loci.",
        },
        "stage1_nollm": s1_summary,
        "stage2_novelty_audit": {k: v for k, v in nov.items() if k != "per_locus"},
        "stage2_local7b_strict_unseen": loc_summary,
        "stage2_top25_cloud_consensus": consensus,
        "stage3_structure_validation": {
            "local_af3_available": struct_results["local_af3_available"],
            "n_structures_validated": len(struct_results["candidates"]),
            "candidates": {
                lid: {
                    "subtype": v["subtype"],
                    "novelty_bucket": v["novelty_bucket"],
                    "max_pident": v["max_pident"],
                    "aa_len": v["aa_len"],
                    "af3_ptm": v["af3"]["ptm"],
                    "af3_mean_plddt": v["af3"]["mean_plddt"],
                    "foldseek_top3": v["foldseek_top3"],
                }
                for lid, v in struct_results["candidates"].items()
            },
        },
        "deliverables": {
            "stage1_jsonl": str(STAGE1_JSONL),
            "stage2_local7b_jsonl": str(STAGE2_LOCAL_JSONL),
            "stage2_top25_cloud_jsonl": str(STAGE2_TOP25_CLOUD_JSONL),
            "top25_csv": str(FINAL_TOP25_CSV),
            "af3_fasta": str(AF3_FASTA),
            "case_studies_md": str(FINAL_CASE_STUDIES_MD),
        },
    }
    FINAL_SUMMARY_JSON.write_text(json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Phase 3 ALL DELIVERABLES DONE] ->", FINAL_SUMMARY_JSON, flush=True)
    return final_summary


def _write_case_studies_md(
    csv_rows: list[dict[str, Any]],
    s1_map: dict[str, dict[str, Any]],
    loc_map: dict[str, dict[str, Any]],
    cld_map: dict[str, dict[str, Any]],
    struct_results: dict[str, Any],
) -> None:
    """精选 3 个严格未见代表性新系统案例写入 case_studies_top3.md。"""
    picked_ids: set[str] = set()

    def _choose(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        for r in candidates:
            if r["locus_id"] not in picked_ids:
                picked_ids.add(r["locus_id"])
                return r
        return None

    # 案例 1：<30% 超远源 IS110（优先已完成 AF3+Foldseek 且三模型共识）
    c1 = _choose(
        sorted(
            [r for r in csv_rows if r["cloud_subtype"] == "IS110" and r["novelty_bucket"] == "<30%"],
            key=lambda x: (
                bool(x["foldseek_top1_target"]),
                bool(x["three_model_subtype_consensus"]),
                "DUAL_DOMAIN" in str(x["domain_status"]),
                x["mean_3model_iou"],
                -float(x["fake_hairpin_prob"] if x["fake_hairpin_prob"] is not None else 1.0),
            ),
            reverse=True,
        )
    ) or _choose(
        sorted(
            [r for r in csv_rows if r["cloud_subtype"] == "IS110"],
            key=lambda x: (bool(x["foldseek_top1_target"]), -float(x["max_pident"]), x["mean_3model_iou"]),
            reverse=True,
        )
    )

    # 案例 2：高质量 IS1111（优先含亚末端 IR 锚定特征 + 三模型共识）
    c2 = _choose(
        sorted(
            [r for r in csv_rows if r["cloud_subtype"] == "IS1111" and "subterminal_ir" in str(r["dna_anchor_type"])],
            key=lambda x: (
                bool(x["three_model_subtype_consensus"]),
                "DUAL_DOMAIN" in str(x["domain_status"]),
                x["mean_3model_iou"],
                -float(x["fake_hairpin_prob"] if x["fake_hairpin_prob"] is not None else 1.0),
            ),
            reverse=True,
        )
    ) or _choose(
        sorted(
            [r for r in csv_rows if r["cloud_subtype"] == "IS1111"],
            key=lambda x: (bool(x["three_model_subtype_consensus"]), x["mean_3model_iou"]),
            reverse=True,
        )
    )

    # 案例 3：多拷贝位点精准解析案例（优先 is_multi_orf == True 且三模型一致）
    c3 = _choose(
        sorted(
            [r for r in csv_rows if r["is_multi_orf"]],
            key=lambda x: (
                bool(x["three_model_subtype_consensus"]),
                x["n_orfs_in_bag"],
                x["mean_3model_iou"],
                "DUAL_DOMAIN" in str(x["domain_status"]),
            ),
            reverse=True,
        )
    ) or _choose(csv_rows)

    c1_title = (
        "案例一：超远源（`<30%`）IS110 新系统发现与 3D 结构验证"
        if (c1 and c1.get("novelty_bucket") == "<30%")
        else f"案例一：远源（`{c1['novelty_bucket']}`, `max_pident={c1['max_pident']}%`，严格未见池最低序列一致度）IS110 新系统发现与 3D 结构验证"
        if c1
        else "案例一：远源 IS110 新系统发现与 3D 结构验证"
    )
    cases = [
        (c1_title, c1),
        ("案例二：高质量 IS1111 新系统（含亚末端倒置重复 IR 锚定特征与 3D 结构验证）", c2),
        ("案例三：多拷贝转座酶位点（Multi-ORF）精准解析案例", c3),
    ]

    lines = [
        "# IS-RNA-Scout v7.1 Phase 3 — 187 真实 NCBI 基因组代表性新系统案例包（严格未见池）\n",
        "> **零泄露与新颖度边界声明**：以下 3 个案例均来自 187 基因组中严格未参与 `v7.1` 蒸馏/SFT/DPO、`val60` 校准及 2D-CNN 训练的 `342` 条严格未见位点（`is_strict_unseen = True`），且全部经冻结版 `v7.1 NoLLM`、`v7.1 Local 7B (0% API)` 与 `v7.1 Full CF-BoN3` 三模型独立复核。全量 187 基因组中仅有的 3 例 `<30%` 超远源阳性均位于历史训练/校准子集中（`is_strict_unseen = False`），因此严格零泄露未见池中的最远源发现均位于 `30%–50%` 区间（最低 `max_pident = 37.1%`）。\n",
    ]

    for title, row in cases:
        if row is None:
            continue
        lid = row["locus_id"]
        s1_r = s1_map[lid]
        loc_r = loc_map.get(lid) or {}
        cld_r = cld_map.get(lid) or {}
        primary = cld_r if cld_r.get("verifier_passed") else s1_r
        s3 = primary.get("s3_summary") or {}
        st = struct_results["candidates"].get(lid)

        lines.append(f"\n## {title}\n")
        lines.append(f"- **位点 ID**：`{lid}` | **物种 / 基因组**：`{row['organism']}` (`{row['assembly']}`, `{row['genome_contig_id']}`)")
        lines.append(f"- **新颖度（MMseqs2 vs 全部已知参考库）**：`max_pident = {row['max_pident']}%`（分桶：`{row['novelty_bucket']}`，最近参考：`{row['best_ref_target']}`）")
        lines.append(
            f"- **三模型共识**：NoLLM=`{row['nollm_subtype']}` / Local 7B=`{row['local7b_subtype']}` / Full CF-BoN3=`{row['cloud_subtype']}` "
            f"（亚型完全一致=`{row['three_model_subtype_consensus']}`，三模型平均区间 IoU=`{row['mean_3model_iou']}`）"
        )
        lines.append(
            f"- **ORF 与多拷贝信息**：位点内合格 ORF 数=`{row['n_orfs_in_bag']}`，最终裁决 `orf_idx={row['orf_idx_used_cloud']}`，"
            f"窗内坐标 `[{row['orf_start']}, {row['orf_end']})`（链 `{row['strand']}`，长度 `{row['aa_len']} aa`，域完整度 `{row['domain_status']}`）"
        )
        lines.append(
            f"- **预测 Bridge RNA 坐标与物理证据**：侧翼 `{row['ncr_side']}`，窗内坐标 `[{row['rna_start']}, {row['rna_end']})`（长度 `{row['rna_len']} nt`）；"
            f"`MFE = {row['mfe_kcal_mol']} kcal/mol`（`{row['mfe_per_nt']} kcal/mol/nt`）；"
            f"`FAKE_HAIRPIN = {row['fake_hairpin_prob']}`，亚型折叠概率=`{row['subtype_fold_prob']}`；"
            f"`TPN = {row['tpn_total']} bp`（`{row['tpn_tier']}`）；DNA 锚点=`{row['dna_anchor_type']}`。"
        )
        if s3.get("subterminal_ir"):
            ir = s3["subterminal_ir"]
            lines.append(
                f"- **亚末端倒置重复（Subterminal IR）详情**：`found={ir.get('found')}`, `ir_len={ir.get('ir_len')}`, "
                f"`mismatches={ir.get('mismatches')}`, `confidence={ir.get('ir_confidence')}`, "
                f"`left_ir={ir.get('left_ir_seq')}`, `right_ir={ir.get('right_ir_seq')}`"
            )
        if st:
            af3 = st["af3"]
            lines.append(
                f"- **本地 AlphaFold 3 3D 预测质量**：`pTM = {af3['ptm']}`, `mean pLDDT = {af3['mean_plddt']}`, "
                f"`ranking_score = {af3['ranking_score']}`, `MSA depth = {st['msa_depth']}`"
            )
            lines.append("- **离线 Foldseek Top-3 实验 PDB 命中**：")
            for h in st.get("foldseek_top3") or []:
                lines.append(
                    f"  - `{h['target']}`：`fident={h['fident']}`, `E-value={h['evalue']}`, "
                    f"`prob={h['prob']}`, `alnTM={h['alntmscore']}`, `qTM={h['qtmscore']}`, `tTM={h['ttmscore']}`"
                )
        lines.append("\n**预测 Bridge RNA 序列与 ViennaRNA 二级结构（dot-bracket）**：\n")
        lines.append("```text")
        lines.append(f"RNA ({len(s3.get('rna_seq', ''))} nt): {s3.get('rna_seq', '')}")
        lines.append(f"MFE ({s3.get('mfe_kcal_mol')} kcal/mol): {s3.get('dot_bracket', '')}")
        lines.append("```\n")

    FINAL_CASE_STUDIES_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI 入口（--stage all 自动分进程执行，彻底隔离 GPU 显存）
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v7.1 Phase 3 (187 NCBI Genomes, Plan A Strict Unseen)")
    parser.add_argument(
        "--stage",
        choices=["stage1", "stage2_novelty", "stage2_local7b", "stage2_top25_cloud", "stage3_structure_export", "all"],
        default="all",
    )
    args = parser.parse_args()

    if args.stage == "all":
        for sub in ["stage1", "stage2_novelty", "stage2_local7b", "stage2_top25_cloud", "stage3_structure_export"]:
            print(f"\n================ [Phase 3 Orchestrator] Launching subprocess: --stage {sub} ================\n", flush=True)
            subprocess.run([sys.executable, "-u", __file__, "--stage", sub], cwd=str(ROOT), check=True)
        print("\n================ [Phase 3 Orchestrator] ALL STAGES COMPLETED SUCCESSFULLY ================\n", flush=True)
        return

    if args.stage == "stage1":
        run_stage1_nollm()
    elif args.stage == "stage2_novelty":
        run_stage2_novelty()
    elif args.stage == "stage2_local7b":
        run_stage2_local7b()
    elif args.stage == "stage2_top25_cloud":
        run_stage2_top25_cloud()
    elif args.stage == "stage3_structure_export":
        run_stage3_structure_and_export()


if __name__ == "__main__":
    main()
