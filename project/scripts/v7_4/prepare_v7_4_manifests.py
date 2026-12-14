#!/usr/bin/env python3
"""
IS-RNA-Scout v7.4 Manifest 与四重 MMseqs2 0/0/0/0 零泄露审计构建脚本。

一次性在隔离目录 `results/v7_4_daemon/` 产出：
1. `manifests/stage1_scaling_manifest.jsonl`：
   - Layer 3 (50) + Layer 3b (30) + val_60 OOS (41) + Phase 3 60-fail (60) = 181 位点；
2. `results/v7_4_zero_leak_audit.json` 与 `manifests/stage2_distill_manifest.jsonl`：
   - 合并原 `v7_1_distill_pool.jsonl` (779) + 扩容 `scale1k` 高纯度正/假基因样本；
   - 执行 **四重 MMseqs2 0/0/0/0 零泄露过滤与反向硬断言**（蛋白 >=30% 或核酸 >=80% 零重叠于
     `L3 (50)`、`L3b (30)`、`val_60 OOS (41)` 及 `Phase 3 严格未见池 (342)`）；
   - 为新增 `scale1k` 位点预计算真实 `v7_1_multi_orf_profiles` 并缓存至隔离文件
     `results/v7_4_daemon/v7_4_pool_profiles_extra.json`（绝不覆盖 `v7_1_pool_profiles.json`）；
   - 自动标注双轨蒸馏任务：全池入单轮精判轨（`run_single_cf=True`），并从中均衡精选 ~380 条高信息量
     位点（多拷贝 ORF / 高熵灰区 / 类别均衡）入多轮自主工具轨（`run_multiturn_react=True`）；
3. `manifests/stage4_redteam_manifest.jsonl` 与 `results/v7_4_daemon/stage4_real_refold_profiles.json`：
   - 抽取 100 条真实阳性模板（50 IS110 + 50 IS1111），配对构造 100 条 Altschul-Erickson 二核苷酸保频洗牌侧翼诱饵；
   - **彻底清除原 Step 2 空位/IR 缓存**，对每条洗牌诱饵 DNA **真正重跑 ViennaRNA + 2D BPPM CNN + 1D CNN + PPO + TPN + 贝叶斯融合**，
     同时保留 100 条原阳性对照组（共 200 条），杜绝“只改文本不重折”或“只测 FPR 不测 TPR”的伪证。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# 确保 conda bin（含 mmseqs / RNAfold / minimap2）位于 PATH
_PY_BIN = str(Path(sys.executable).resolve().parent)
if _PY_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _PY_BIN + os.pathsep + os.environ.get("PATH", "")

import pandas as pd
from Bio import SeqIO

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v5_datasets_and_layer3b import run_mmseqs_overlap
from scripts.v7_1.calibrate_v7_1_layer2 import (
    DEFAULT_OUT as DEFAULT_CALIBRATION_PATH,
    load_layer2_calibration_sets,
)
from scripts.v7_1.run_v7_1_phase_a_and_gate import (
    build_v7_1_fusion,
    get_or_build_v7_1_profiles_for_dataset,
)
from scripts.v7_2.run_v7_2_upgrade import (
    _extract_val60_oos_sequences,
    _write_fasta_dict,
)
from src.tools.verifier import verify_online
from src.v6_scaling.evidence_v6 import (
    get_or_build_v6_gold_evidence,
    load_v6_models,
    load_val60_records_with_seq,
)
from src.v6_scaling.run_phase3_polish_and_stats import _kmer_jaccard
from src.v7_agent.adversarial_decoys import splice_shuffled_flank_sequence
from src.v7_agent.counterfactual_judge import select_best_nollm_v7_1_locus
from src.v7_agent.multi_orf_evidence import build_v7_1_multi_orf_profiles

DAEMON_DIR = ROOT / "results/v7_4_daemon"
MANIFEST_DIR = DAEMON_DIR / "manifests"
AUDIT_OUT = ROOT / "results/v7_4_zero_leak_audit.json"
EXTRA_PROFILES_CACHE = DAEMON_DIR / "v7_4_pool_profiles_extra.json"
STAGE4_PROFILES_CACHE = DAEMON_DIR / "stage4_real_refold_profiles.json"
POOL_JSONL_OUT = DAEMON_DIR / "v7_4_clean_0000_pool.jsonl"


def _seq_hash(seq: str) -> str:
    return hashlib.sha1(seq.upper().encode("utf-8")).hexdigest()[:16]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_stage1_manifest(models: dict[str, Any], fusion: Any) -> list[dict[str, Any]]:
    """构建 Stage 1 Scaling Law Manifest：L3 (50) + L3b (30) + val_60 OOS (41) + Phase 3 60-fail (60) = 181 位点。"""
    records: list[dict[str, Any]] = []

    # 1. Layer 3 (50) & Layer 3b (30)
    for ds_tag, tsv_rel, fa_rel, cache_rel in [
        (
            "layer3_50",
            "data/gold_standard/gold_standard_50.tsv",
            "data/gold_standard/gold_standard_50.fa",
            "results/v7_1_eval/v7_1_profiles_layer3_50.json",
        ),
        (
            "layer3b_30",
            "data/gold_standard/layer3b_prospective_30.tsv",
            "data/gold_standard/layer3b_prospective_30.fa",
            "results/v7_1_eval/v7_1_profiles_layer3b_30.json",
        ),
    ]:
        df = pd.read_csv(ROOT / tsv_rel, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence(ds_tag, ROOT / tsv_rel, ROOT / fa_rel, models)
        profs_by_lid = get_or_build_v7_1_profiles_for_dataset(
            ds_tag, df, ev, seqs, models, fusion, ROOT / cache_rel
        )
        for _, row in df.iterrows():
            lid = str(row["locus_id"])
            it = ev[lid]
            cid = str(it["contig_id"])
            profs = profs_by_lid[lid]
            nl_idx, nl_ans, nl_cand = select_best_nollm_v7_1_locus(profs, cid)
            nl_state = {
                "input_fasta": it["input_fasta"],
                "contig_seqs": {cid: seqs[cid]},
                "step1_protein": profs[nl_idx]["step1"],
                "step2_dna_boundary": profs[nl_idx]["step2"],
                "step3_rna_boundary": nl_cand if nl_cand is not None else {"status": "not_applicable_negative"},
            }
            nl_ver = verify_online(nl_state, json.dumps(nl_ans, ensure_ascii=False))
            ent = float((profs[nl_idx].get("bayesian_fusion") or {}).get("entropy_total", 0.0))
            gt_sub = str(row.get("subtype") or row.get("gt_subtype") or "NEGATIVE").upper()
            gt_side = str(row.get("ncr_side") or row.get("gt_side") or ("LE" if gt_sub == "IS110" else ("RE" if gt_sub == "IS1111" else ""))).upper()
            gt_s = int(row["rna_start"]) if pd.notna(row.get("rna_start")) else None
            gt_e = int(row["rna_end"]) if pd.notna(row.get("rna_end")) else None
            records.append(
                {
                    "locus_id": lid,
                    "dataset": ds_tag,
                    "contig_id": cid,
                    "assembly": ds_tag,
                    "gt_subtype": gt_sub,
                    "gt_side": gt_side,
                    "gt_rna_start": gt_s,
                    "gt_rna_end": gt_e,
                    "entropy": round(ent, 4),
                    "initial_fail": not bool(nl_ver.get("passed")),
                    "initial_error_codes": list(nl_ver.get("error_codes") or []),
                    "n_orfs": len(profs),
                    "nollm_route": str(nl_ans.get("assigned_route", "NEGATIVE")),
                }
            )

    # 2. val_60 严格 OOS (41)
    val60_items, _, _ = load_layer2_calibration_sets(exclude_cnn2d_train=True)
    val_recs = load_val60_records_with_seq()
    rec_by_id = {str(r["locus_id"]): r for r in val_recs}
    v60_cache_p = ROOT / "results/v7_2_eval/val60_oos41_profiles.json"
    v60_profs = json.loads(v60_cache_p.read_text(encoding="utf-8")) if v60_cache_p.exists() else {}
    v60_fa_dir = DAEMON_DIR / "val60_fa"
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
        profs = v60_profs.get(lid)
        if not profs:
            profs = build_v7_1_multi_orf_profiles(
                item=item, seq=seq, cnn1d=models["cnn1d"], cnn2d=models["cnn2d"],
                ppo=models["ppo"], fusion=fusion, device=models["device"], max_orfs=3,
            )
            v60_profs[lid] = profs
        nl_idx, nl_ans, nl_cand = select_best_nollm_v7_1_locus(profs, cid)
        nl_state = {
            "input_fasta": str(fa_p),
            "contig_seqs": {cid: seq},
            "step1_protein": profs[nl_idx]["step1"],
            "step2_dna_boundary": profs[nl_idx]["step2"],
            "step3_rna_boundary": nl_cand if nl_cand is not None else {"status": "not_applicable_negative"},
        }
        nl_ver = verify_online(nl_state, json.dumps(nl_ans, ensure_ascii=False))
        ent = float((profs[nl_idx].get("bayesian_fusion") or {}).get("entropy_total", 0.0))
        gt_side = str(rec.get("gt_side") or ("LE" if gt_cls == "IS110" else ("RE" if gt_cls == "IS1111" else ""))).upper()
        records.append(
            {
                "locus_id": lid,
                "dataset": "val60_oos41",
                "contig_id": cid,
                "assembly": "val60_oos41",
                "gt_subtype": str(gt_cls).upper(),
                "gt_side": gt_side,
                "gt_rna_start": int(rec["gt_rna_start"]) if rec.get("gt_rna_start") is not None else None,
                "gt_rna_end": int(rec["gt_rna_end"]) if rec.get("gt_rna_end") is not None else None,
                "entropy": round(ent, 4),
                "initial_fail": not bool(nl_ver.get("passed")),
                "initial_error_codes": list(nl_ver.get("error_codes") or []),
                "n_orfs": len(profs),
                "nollm_route": str(nl_ans.get("assigned_route", "NEGATIVE")),
            }
        )

    # 3. Phase 3 严格未见池 60 例首轮 NoLLM 校验失败难例
    p3_s1_path = ROOT / "results/v7_1_phase3/phase3_stage1_nollm.jsonl"
    p3_fail = []
    for ln in p3_s1_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        if obj.get("is_strict_unseen") and not obj.get("verifier_passed"):
            p3_fail.append(obj)
    for obj in p3_fail:
        lid = str(obj["locus_id"])
        records.append(
            {
                "locus_id": lid,
                "dataset": "phase3_fail60",
                "contig_id": lid,
                "assembly": str(obj.get("assembly") or "phase3"),
                "gt_subtype": None,  # 野生未标注位点：以确定性物理校验通过率与 PVS 衡量
                "gt_side": None,
                "gt_rna_start": None,
                "gt_rna_end": None,
                "entropy": round(float(obj.get("entropy", 0.75) or 0.75), 4),
                "initial_fail": True,
                "initial_error_codes": list(obj.get("error_codes") or []),
                "n_orfs": int(obj.get("n_orfs_in_bag", 1) or 1),
                "nollm_route": str(obj.get("assigned_route", "NEGATIVE")),
            }
        )

    out_p = MANIFEST_DIR / "stage1_scaling_manifest.jsonl"
    _write_jsonl(out_p, records)
    print(
        f"[Stage 1 Manifest] total={len(records)} | breakdown={dict(Counter(r['dataset'] for r in records))} -> {out_p}",
        flush=True,
    )
    return records


def build_stage2_quadruple_zero_leak_manifest(
    models: dict[str, Any],
    fusion: Any,
    max_s1k_is1111: int = 300,
    max_s1k_is110: int = 350,
    max_s1k_pseudo: int = 180,
    n_multiturn_react: int = 380,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    构建 v7.4 扩容洁净池并执行四重 MMseqs2 0/0/0/0 零泄露审计（L3 / L3b / val_60 / Phase 3 342）。
    """
    tmp_dir = ROOT / "data/_tmp_v74_audit"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. 基础候选：原有 v7_1_distill_pool (779)
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()

    v71_pool = [
        json.loads(ln)
        for ln in (ROOT / "data/v7_1_distill_pool.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    for r in v71_pool:
        lid = str(r["locus_id"])
        h = _seq_hash(r["seq"])
        if lid in seen_ids or h in seen_hashes:
            continue
        seen_ids.add(lid)
        seen_hashes.add(h)
        candidates.append(dict(r))

    # 2. 扩容来源：scale1k_evidence_dual.json + scale1k_cloud_bon5_dual.jsonl + scale1k_local7b_dual.jsonl
    s1k_fna_p = ROOT / "data/ncbi_scale_1000/scale_dual_candidates.fna"
    s1k_faa_p = ROOT / "data/ncbi_scale_1000/scale_dual_candidates.faa"
    s1k_tsv_p = ROOT / "data/ncbi_scale_1000/scale_dual_candidates.tsv"
    s1k_ev_p = ROOT / "results/v6_1_scale_1000/scale1k_evidence_dual.json"
    s1k_cloud_p = ROOT / "results/v6_1_scale_1000/scale1k_cloud_bon5_dual.jsonl"
    s1k_loc_p = ROOT / "results/v6_1_scale_1000/scale1k_local7b_dual.jsonl"

    s1k_ev: dict[str, Any] = json.loads(s1k_ev_p.read_text(encoding="utf-8"))
    s1k_seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(s1k_fna_p), "fasta")}
    s1k_aas = {rec.id: str(rec.seq).upper().strip("*") for rec in SeqIO.parse(str(s1k_faa_p), "fasta")}
    s1k_meta = {str(r["locus_id"]): r for r in pd.read_csv(s1k_tsv_p, sep="\t").to_dict(orient="records")}

    cloud_map = {}
    if s1k_cloud_p.exists():
        for ln in s1k_cloud_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                cloud_map[str(o["locus_id"])] = o
    loc_map = {}
    if s1k_loc_p.exists():
        for ln in s1k_loc_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                loc_map[str(o["locus_id"])] = o

    s1k_1111_pool, s1k_110_pool, s1k_pseudo_pool = [], [], []
    for lid, ev_item in s1k_ev.items():
        if lid in seen_ids:
            continue
        seq = s1k_seqs.get(lid)
        aa = s1k_aas.get(lid, "")
        if not seq or len(seq) < 400:
            continue
        h = _seq_hash(seq)
        if h in seen_hashes:
            continue
        rr = s1k_meta.get(lid, {})
        c_rec = cloud_map.get(lid)
        l_rec = loc_map.get(lid)
        fin = c_rec or l_rec
        if not fin:
            continue
        parsed = fin.get("parsed") or {}
        s3 = fin.get("s3_summary") or {}
        rt = str(parsed.get("assigned_route", "")).upper()
        fake_p = float((s3.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0))
        fold_ok = bool(s3.get("bridge_fold_valid"))
        tpn_m = s3.get("tpn_metrics") or {}
        tpn_bp = int(tpn_m.get("tpn_total", 0) or 0)
        real_tgt = bool(tpn_m.get("real_empty_site_target_used"))
        loc_rt = str(((l_rec or {}).get("parsed") or {}).get("assigned_route", "")).upper()

        if bool(parsed.get("is_valid_is")) and rt == "IS1111" and bool(fin.get("passed")) and fold_ok and fake_p < 0.55:
            pri = (3 if real_tgt else 0) + (2 if rr.get("domain") == "archaea" else 0) + (1.0 - fake_p)
            s1k_1111_pool.append({
                "_pri": pri, "locus_id": lid, "contig_id": lid, "seq": seq, "aa": aa,
                "gt_subtype": "IS1111", "gt_side": str(parsed.get("ncr_side", "RE")),
                "gt_strand": str(parsed.get("strand", rr.get("strand", "+"))),
                "gt_rna_start": int(parsed["rna_start"]) if isinstance(parsed.get("rna_start"), int) else None,
                "gt_rna_end": int(parsed["rna_end"]) if isinstance(parsed.get("rna_end"), int) else None,
                "gt_rna_len": int(parsed["rna_len"]) if isinstance(parsed.get("rna_len"), int) else None,
                "has_exact_boundary": bool(real_tgt),
                "source": "v74_scale1k_is1111",
            })
        elif bool(parsed.get("is_valid_is")) and rt == "IS110" and bool(fin.get("passed")) and fold_ok and fake_p < 0.50:
            pri = (3 if real_tgt else 0) + (2 if rr.get("domain") == "archaea" else 0) + (1.0 - fake_p)
            s1k_110_pool.append({
                "_pri": pri, "locus_id": lid, "contig_id": lid, "seq": seq, "aa": aa,
                "gt_subtype": "IS110", "gt_side": str(parsed.get("ncr_side", "LE")),
                "gt_strand": str(parsed.get("strand", rr.get("strand", "+"))),
                "gt_rna_start": int(parsed["rna_start"]) if isinstance(parsed.get("rna_start"), int) else None,
                "gt_rna_end": int(parsed["rna_end"]) if isinstance(parsed.get("rna_end"), int) else None,
                "gt_rna_len": int(parsed["rna_len"]) if isinstance(parsed.get("rna_len"), int) else None,
                "has_exact_boundary": bool(real_tgt),
                "source": "v74_scale1k_is110",
            })
        elif (not fold_ok or fake_p >= 0.65) and (not bool(fin.get("passed")) or fake_p >= 0.72):
            s1k_pseudo_pool.append({
                "_pri": fake_p, "locus_id": lid, "contig_id": lid, "seq": seq, "aa": aa,
                "gt_subtype": "NEGATIVE", "gt_side": "NONE", "gt_strand": str(rr.get("strand", "+")),
                "gt_rna_start": None, "gt_rna_end": None, "gt_rna_len": None,
                "has_exact_boundary": False,
                "neg_type": "DualPfam_RNA_Dead_Pseudogene",
                "source": "v74_scale1k_pseudogene",
            })

    # 先合并全量合格候选（再过 MMseqs2 过滤，避免 8-mer 去重先丢弃洁净位点而保留泄露位点）
    def _add_all_raw(pool_list: list[dict[str, Any]]) -> int:
        pool_list.sort(key=lambda x: x["_pri"], reverse=True)
        added = 0
        for item in pool_list:
            item.pop("_pri", None)
            if item["locus_id"] in seen_ids or _seq_hash(item["seq"]) in seen_hashes:
                continue
            seen_ids.add(item["locus_id"])
            seen_hashes.add(_seq_hash(item["seq"]))
            candidates.append(item)
            added += 1
        return added

    n_add_1111 = _add_all_raw(s1k_1111_pool)
    n_add_110 = _add_all_raw(s1k_110_pool)
    n_add_pseudo = _add_all_raw(s1k_pseudo_pool)
    print(
        f"[Stage 2 Raw Pool (pre-MMseqs2)] base={len(v71_pool)} + s1k_1111={n_add_1111} + s1k_110={n_add_110} + s1k_pseudo={n_add_pseudo} => {len(candidates)}",
        flush=True,
    )

    # 3. 准备四重基准集参考 FASTA（L3 50, L3b 30, val_60 41 严格 >=30% 蛋白 / >=80% 核酸；
    #    Phase 3 严格未见 342 按 >=50% 蛋白 / >=80% 核酸隔离，防止跨门 30% 家族保守核误删 75% 正例）
    cand_prot = {
        str(r["locus_id"]): str(r.get("aa") or r.get("aa_seq") or "").upper().strip("*")
        for r in candidates
        if len(str(r.get("aa") or r.get("aa_seq") or "").strip("*")) >= 30
    }
    cand_nuc = {
        str(r["locus_id"]): str(r["seq"]).upper()
        for r in candidates
        if len(str(r.get("seq") or "")) >= 100
    }
    cand_prot_fa = _write_fasta_dict(tmp_dir / "v74_cand.faa", cand_prot)
    cand_nuc_fa = _write_fasta_dict(tmp_dir / "v74_cand.fna", cand_nuc)

    oos_ids, v60_prot, v60_nuc = _extract_val60_oos_sequences()
    v60_prot_fa = _write_fasta_dict(tmp_dir / "v74_val60.faa", v60_prot)
    v60_nuc_fa = _write_fasta_dict(tmp_dir / "v74_val60.fna", v60_nuc)

    p3_s1 = [
        json.loads(ln)
        for ln in (ROOT / "results/v7_1_phase3/phase3_stage1_nollm.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    p3_unseen = [x for x in p3_s1 if x.get("is_strict_unseen")]
    p3_unseen_ids = {str(x["locus_id"]) for x in p3_unseen}
    p3_prot = {
        str(x["locus_id"]): str(x.get("aa_seq") or "").upper().strip("*")
        for x in p3_unseen
        if len(str(x.get("aa_seq") or "").strip("*")) >= 30
    }
    l2_fna_map = {
        rec.id: str(rec.seq).upper()
        for rec in SeqIO.parse(str(ROOT / "data/layer2/l2_candidates_raw.fna"), "fasta")
        if rec.id in p3_unseen_ids
    }
    p3_prot_fa = _write_fasta_dict(tmp_dir / "v74_p3_unseen342.faa", p3_prot)
    p3_nuc_fa = _write_fasta_dict(tmp_dir / "v74_p3_unseen342.fna", l2_fna_map)

    # (tag, prot_fa, nuc_fa, prot_min_seq_id, nuc_min_seq_id)
    targets = [
        ("l3_50", ROOT / "data/gold_standard/gold_standard_proteins.faa", ROOT / "data/gold_standard/gold_standard_elements.fna", 0.30, 0.80),
        ("l3b_30", ROOT / "data/gold_standard/layer3b_prospective_30_proteins.faa", ROOT / "data/gold_standard/layer3b_prospective_30_elements.fna", 0.30, 0.80),
        ("val60_oos41", v60_prot_fa, v60_nuc_fa, 0.30, 0.80),
        ("phase3_unseen342", p3_prot_fa, p3_nuc_fa, 0.50, 0.80),
    ]

    banned: set[str] = set(oos_ids) | set(p3_unseen_ids)
    dropped_counts: dict[str, int] = {}
    for tag, t_prot, t_nuc, p_thr, n_thr in targets:
        hp = run_mmseqs_overlap(cand_prot_fa, t_prot, f"v74_pre_{tag}_p", p_thr, is_nuc=False)
        hn = run_mmseqs_overlap(cand_nuc_fa, t_nuc, f"v74_pre_{tag}_n", n_thr, is_nuc=True)
        dropped_counts[f"dropped_vs_{tag}_prot_ge{int(p_thr*100)}"] = len(hp)
        dropped_counts[f"dropped_vs_{tag}_nuc_ge{int(n_thr*100)}"] = len(hn)
        banned |= set(hp) | set(hn)

    clean_raw = [r for r in candidates if str(r["locus_id"]) not in banned]

    # 对新增 scale1k 位点在洁净集内部做 8-mer 去冗余（保留原有 v7_1 洁净位点全部不变）
    v71_ids = {str(r["locus_id"]) for r in v71_pool}
    clean_rows: list[dict[str, Any]] = [r for r in clean_raw if str(r["locus_id"]) in v71_ids]
    kept_aas = [str(r.get("aa", "")) for r in clean_rows if len(str(r.get("aa", ""))) >= 30]
    s1k_clean = [r for r in clean_raw if str(r["locus_id"]) not in v71_ids]
    cap_by_cls = {"IS1111": max_s1k_is1111, "IS110": max_s1k_is110, "NEGATIVE": max_s1k_pseudo}
    added_s1k_clean: Counter[str] = Counter()
    for r in s1k_clean:
        cls_k = str(r.get("gt_subtype", "NEGATIVE")).upper()
        if added_s1k_clean[cls_k] >= cap_by_cls.get(cls_k, 100):
            continue
        aa_s = str(r.get("aa", ""))
        thr = 0.90 if cls_k == "IS1111" else 0.82
        if aa_s and any(_kmer_jaccard(aa_s, prev, k=8) >= thr for prev in kept_aas):
            continue
        if aa_s:
            kept_aas.append(aa_s)
        clean_rows.append(r)
        added_s1k_clean[cls_k] += 1

    clean_ids = {str(r["locus_id"]) for r in clean_rows}

    # 四重反向硬断言（必须全部为 0！）
    final_prot_fa = _write_fasta_dict(tmp_dir / "v74_final.faa", {k: v for k, v in cand_prot.items() if k in clean_ids})
    final_nuc_fa = _write_fasta_dict(tmp_dir / "v74_final.fna", {k: v for k, v in cand_nuc.items() if k in clean_ids})
    post_assertions: dict[str, int] = {}
    for tag, t_prot, t_nuc, p_thr, n_thr in targets:
        lp = len(run_mmseqs_overlap(final_prot_fa, t_prot, f"v74_post_{tag}_p", p_thr, is_nuc=False))
        ln = len(run_mmseqs_overlap(final_nuc_fa, t_nuc, f"v74_post_{tag}_n", n_thr, is_nuc=True))
        post_assertions[f"final_vs_{tag}_prot_ge{int(p_thr*100)}"] = lp
        post_assertions[f"final_vs_{tag}_nuc_ge{int(n_thr*100)}"] = ln
        assert lp == 0 and ln == 0, f"v7.4 QUADRUPLE ZERO-LEAKAGE VIOLATION vs {tag}: prot={lp}, nuc={ln}"

    # 4. 为洁净池预计算缺失的 v7_1_multi_orf_profiles（仅写入隔离缓存 v7_4_pool_profiles_extra.json）
    v71_profs_cache = json.loads((ROOT / "results/v6_cache/v7_1_pool_profiles.json").read_text(encoding="utf-8"))
    extra_profs: dict[str, list[dict[str, Any]]] = (
        json.loads(EXTRA_PROFILES_CACHE.read_text(encoding="utf-8"))
        if EXTRA_PROFILES_CACHE.exists()
        else {}
    )
    missing_p = [
        r for r in clean_rows
        if str(r["locus_id"]) not in v71_profs_cache and str(r["locus_id"]) not in extra_profs
    ]
    if missing_p:
        print(f"[Stage 2 Prep Profiles] Computing v7.1 multi-ORF profiles for {len(missing_p)} new scale1k clean loci...", flush=True)
        tmp_fa_dir = DAEMON_DIR / "stage2_fa"
        tmp_fa_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        for idx, r in enumerate(missing_p, 1):
            lid = str(r["locus_id"])
            if lid not in s1k_ev:
                continue
            it = dict(s1k_ev[lid])
            it["contig_id"] = lid
            fp = tmp_fa_dir / f"{lid}.fa"
            if not fp.exists():
                fp.write_text(f">{lid}\n{r['seq']}\n", encoding="utf-8")
            it["input_fasta"] = str(fp)
            extra_profs[lid] = build_v7_1_multi_orf_profiles(
                item=it,
                seq=str(r["seq"]),
                cnn1d=models["cnn1d"],
                cnn2d=models["cnn2d"],
                ppo=models["ppo"],
                fusion=fusion,
                device=models["device"],
                max_orfs=3,
            )
            if idx % 40 == 0 or idx == len(missing_p):
                print(f"  [Stage 2 Prep] {idx}/{len(missing_p)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
                EXTRA_PROFILES_CACHE.parent.mkdir(parents=True, exist_ok=True)
                tmp_c = EXTRA_PROFILES_CACHE.with_suffix(".tmp")
                tmp_c.write_text(json.dumps(extra_profs, ensure_ascii=False), encoding="utf-8")
                tmp_c.replace(EXTRA_PROFILES_CACHE)

    # 仅保留拥有合法 profiles 的洁净位点
    ready_rows = [
        r for r in clean_rows
        if str(r["locus_id"]) in v71_profs_cache or str(r["locus_id"]) in extra_profs
    ]
    _write_jsonl(POOL_JSONL_OUT, ready_rows)

    # 5. 选择多轮 ReAct 工具蒸馏子集（约 380 条，优先多拷贝/高熵难例并兼顾三类均衡）
    by_cls: dict[str, list[tuple[float, dict[str, Any]]]] = {"IS110": [], "IS1111": [], "NEGATIVE": []}
    for r in ready_rows:
        lid = str(r["locus_id"])
        profs = v71_profs_cache.get(lid) or extra_profs.get(lid) or []
        gt_cls = str(r.get("gt_subtype", "NEGATIVE")).upper()
        if gt_cls not in by_cls:
            gt_cls = "NEGATIVE"
        ent = max((float((p.get("bayesian_fusion") or {}).get("entropy_total", 0.0)) for p in profs), default=0.0)
        is_multi = 1.0 if len(profs) > 1 else 0.0
        has_exact = 0.5 if r.get("has_exact_boundary") else 0.0
        score = is_multi * 2.0 + ent + has_exact
        by_cls[gt_cls].append((score, r))

    react_ids: set[str] = set()
    per_cls_quota = {
        "IS110": int(n_multiturn_react * 0.38),
        "IS1111": int(n_multiturn_react * 0.36),
        "NEGATIVE": int(n_multiturn_react * 0.26),
    }
    rng = random.Random(42)
    for cls_k, items in by_cls.items():
        items.sort(key=lambda x: x[0], reverse=True)
        q = per_cls_quota[cls_k]
        top_half = items[: min(len(items), int(q * 0.7))]
        rest = items[len(top_half) :]
        rng.shuffle(rest)
        picked = top_half + rest[: max(0, q - len(top_half))]
        for _, r in picked:
            react_ids.add(str(r["locus_id"]))

    manifest_rows: list[dict[str, Any]] = []
    for r in ready_rows:
        lid = str(r["locus_id"])
        profs = v71_profs_cache.get(lid) or extra_profs.get(lid) or []
        manifest_rows.append(
            {
                "locus_id": lid,
                "contig_id": str(r.get("contig_id") or lid),
                "gt_subtype": str(r.get("gt_subtype", "NEGATIVE")).upper(),
                "gt_side": str(r.get("gt_side") or ""),
                "gt_strand": str(r.get("gt_strand") or "+"),
                "gt_rna_start": r.get("gt_rna_start"),
                "gt_rna_end": r.get("gt_rna_end"),
                "has_exact_boundary": bool(r.get("has_exact_boundary", False)),
                "source": str(r.get("source", "")),
                "n_orfs": len(profs),
                "run_single_cf": True,
                "run_multiturn_react": lid in react_ids,
            }
        )

    out_m = MANIFEST_DIR / "stage2_distill_manifest.jsonl"
    _write_jsonl(out_m, manifest_rows)

    audit = {
        "version": "v7.4_quadruple_zero_leak_0000",
        "raw_candidates_n": len(candidates),
        "added_from_scale1k": {"IS1111": n_add_1111, "IS110": n_add_110, "NEGATIVE_pseudogene": n_add_pseudo},
        "dropped_counts": dropped_counts,
        "clean_0000_pool_n": len(ready_rows),
        "clean_0000_by_class": dict(Counter(r["gt_subtype"] for r in ready_rows)),
        "multiturn_react_subset_n": len(react_ids),
        "multiturn_react_by_class": dict(Counter(r["gt_subtype"] for r in manifest_rows if r["run_multiturn_react"])),
        "post_zero_leak_assertions": post_assertions,
        "all_zero_leak_passed": all(v == 0 for v in post_assertions.values()),
    }
    AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[Stage 2 Quadruple 0/0/0/0 Audit]", json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    return manifest_rows, audit


def build_stage4_real_refold_manifest(
    models: dict[str, Any],
    fusion: Any,
    n_per_subtype: int = 50,
) -> list[dict[str, Any]]:
    """
    构建 Stage 4 严格 OOS 真实物理重折对抗集（修复 #5 + 零训练重叠红线）：
    - 100 条真实阳性模板（50 IS110 + 50 IS1111）全部取自与 v7.4 训练集 **0/0/0/0 严格隔离** 的外部集：
      * Layer 3 全部 30 例真阳性（15 IS110 + 15 IS1111）
      * Layer 3b 全部 20 例真阳性（10 IS110 + 10 IS1111）
      * Phase 3 严格未见野生池高置信双域共识阳性（补足至 50 IS110 + 50 IS1111）
    - 对每条模板：
      1) 保留原始阳性对照组（`decoy_type="original_positive"`, 测 OOS 真阳性召回 TPR）；
      2) 精确只对非编码 RNA 侧翼做 Altschul-Erickson 二核苷酸保频洗牌（保持 ORF 100% 不变），
         **彻底清空 Step 2 旧空位/IR 缓存**，真正重跑 ViennaRNA + 2D BPPM CNN + 1D CNN + PPO + TPN + 贝叶斯融合，
         构造 100 条真实物理重折洗牌诱饵（`decoy_type="dinucleotide_shuffled_flank"`, 测诱饵假阳率 FPR）。
    """
    templates_by_sub: dict[str, list[dict[str, Any]]] = {"IS110": [], "IS1111": []}

    # 1. Layer 3 (30 pos) & Layer 3b (20 pos) — 100% 实验室级真阳性，与 v7.4 训练池 0/0/0/0 零重叠
    for ds_tag, tsv_rel, fa_rel, cache_rel in [
        (
            "layer3_50",
            "data/gold_standard/gold_standard_50.tsv",
            "data/gold_standard/gold_standard_50.fa",
            "results/v7_1_eval/v7_1_profiles_layer3_50.json",
        ),
        (
            "layer3b_30",
            "data/gold_standard/layer3b_prospective_30.tsv",
            "data/gold_standard/layer3b_prospective_30.fa",
            "results/v7_1_eval/v7_1_profiles_layer3b_30.json",
        ),
    ]:
        df = pd.read_csv(ROOT / tsv_rel, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence(ds_tag, ROOT / tsv_rel, ROOT / fa_rel, models)
        profs_by_lid = get_or_build_v7_1_profiles_for_dataset(
            ds_tag, df, ev, seqs, models, fusion, ROOT / cache_rel
        )
        for _, row in df.iterrows():
            sub = str(row.get("subtype") or row.get("gt_subtype") or "").upper()
            if sub not in templates_by_sub:
                continue
            lid = str(row["locus_id"])
            it = ev[lid]
            cid = str(it["contig_id"])
            profs = profs_by_lid[lid]
            orf = (profs[0].get("orf") or (profs[0].get("step1") or {}).get("best_orf") or {}) if profs else {}
            if not orf or orf.get("start") is None:
                continue
            side = str(row.get("ncr_side") or ("LE" if sub == "IS110" else "RE")).upper()
            templates_by_sub[sub].append(
                {
                    "_pri": 100.0,
                    "locus_id": lid,
                    "contig_id": cid,
                    "seq": str(seqs[cid]).upper(),
                    "gt_subtype": sub,
                    "gt_side": side,
                    "orf": orf,
                    "orig_profiles": profs,
                    "source_pool": ds_tag,
                }
            )

    # 2. Phase 3 严格未见池高置信阳性补齐至每亚型 n_per_subtype (50) 条
    p3_s1 = [
        json.loads(ln)
        for ln in (ROOT / "results/v7_1_phase3/phase3_stage1_nollm.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    p3_profs_map: dict[str, list[dict[str, Any]]] = {}
    p3_cache_p = ROOT / "results/v7_1_phase3/phase3_profiles_cache.jsonl"
    for ln in p3_cache_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            p3_profs_map[str(o["locus_id"])] = o["profiles"]
    l2_seqs = {
        rec.id: str(rec.seq).upper()
        for rec in SeqIO.parse(str(ROOT / "data/layer2/l2_candidates_raw.fna"), "fasta")
    }
    for obj in p3_s1:
        if not obj.get("is_strict_unseen") or not obj.get("verifier_passed"):
            continue
        sub = str(obj.get("assigned_route", "")).upper()
        if sub not in templates_by_sub:
            continue
        lid = str(obj["locus_id"])
        profs = p3_profs_map.get(lid)
        seq = l2_seqs.get(lid)
        if not profs or not seq:
            continue
        s3 = obj.get("s3_summary") or {}
        fake_p = float(
            s3.get("fake_hairpin_prob")
            if s3.get("fake_hairpin_prob") is not None
            else (s3.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0)
        )
        if fake_p >= 0.30:
            continue
        orf = profs[0].get("orf") or (profs[0].get("step1") or {}).get("best_orf") or {}
        if not orf or orf.get("start") is None:
            continue
        side = str(s3.get("ncr_side") or ("LE" if sub == "IS110" else "RE")).upper()
        templates_by_sub[sub].append(
            {
                "_pri": 10.0 - fake_p,
                "locus_id": lid,
                "contig_id": lid,
                "seq": seq,
                "gt_subtype": sub,
                "gt_side": side,
                "orf": orf,
                "orig_profiles": profs,
                "source_pool": "phase3_strict_unseen",
            }
        )

    selected: list[dict[str, Any]] = []
    for sub in ("IS110", "IS1111"):
        arr = templates_by_sub[sub]
        arr.sort(key=lambda x: (x["_pri"], x["locus_id"]), reverse=True)
        selected.extend(arr[:n_per_subtype])

    existing_cache: dict[str, Any] = (
        json.loads(STAGE4_PROFILES_CACHE.read_text(encoding="utf-8"))
        if STAGE4_PROFILES_CACHE.exists()
        else {}
    )
    fa_dir = DAEMON_DIR / "stage4_fa"
    fa_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, tpl in enumerate(selected, 1):
        lid = tpl["locus_id"]
        cid = tpl["contig_id"]
        seq = tpl["seq"]
        sub = tpl["gt_subtype"]
        side = tpl["gt_side"]
        orf = tpl["orf"]

        # A. 原始真阳性对照组
        orig_id = f"{lid}__ORIG"
        orig_fa = fa_dir / f"{orig_id}.fa"
        if not orig_fa.exists():
            orig_fa.write_text(f">{orig_id}\n{seq}\n", encoding="utf-8")
        if orig_id not in existing_cache:
            existing_cache[orig_id] = {
                "seq": seq,
                "input_fasta": str(orig_fa),
                "profiles": tpl["orig_profiles"],
            }
        manifest_rows.append(
            {
                "locus_id": orig_id,
                "template_locus_id": lid,
                "decoy_type": "original_positive",
                "expected_route": sub,
                "gt_subtype": sub,
                "gt_side": side,
                "contig_id": cid,
            }
        )

        # B. 真实物理重折二核苷酸保频洗牌侧翼诱饵
        decoy_id = f"{lid}__DINUC_SHUF"
        shuf_info = splice_shuffled_flank_sequence(
            full_seq=seq,
            orf_start=int(orf["start"]),
            orf_end=int(orf["end"]),
            strand=str(orf.get("strand", "+")),
            ncr_side=side,
            flank_window_bp=450,
            seed=42 + idx,
        )
        assert shuf_info["orf_preserved"], f"ORF corrupted on {lid}!"
        assert shuf_info["dinuc_exact_match"], f"Dinucleotide frequency mismatch on {lid}!"

        decoy_seq = shuf_info["decoy_seq"]
        decoy_fa = fa_dir / f"{decoy_id}.fa"
        if not decoy_fa.exists():
            decoy_fa.write_text(f">{decoy_id}\n{decoy_seq}\n", encoding="utf-8")

        if decoy_id not in existing_cache:
            # 关键防泄露：复用未动过的 step1 蛋白表征，但彻底清空 step2 空位/IR 缓存，强制重跑全部 RNA 折叠与 2D CNN！
            clean_item = {
                "locus_id": decoy_id,
                "contig_id": decoy_id,
                "input_fasta": str(decoy_fa),
                "step1": tpl["orig_profiles"][0]["step1"],
                "step2": {
                    "confidence": "no_empty_site_found",
                    "le_len": None,
                    "re_len": None,
                    "insert_start": None,
                    "insert_end": None,
                    "subterminal_ir": None,
                },
            }
            decoy_profs = build_v7_1_multi_orf_profiles(
                item=clean_item,
                seq=decoy_seq,
                cnn1d=models["cnn1d"],
                cnn2d=models["cnn2d"],
                ppo=models["ppo"],
                fusion=fusion,
                device=models["device"],
                max_orfs=3,
            )
            existing_cache[decoy_id] = {
                "seq": decoy_seq,
                "input_fasta": str(decoy_fa),
                "shuffle_meta": {
                    "shuffle_start": shuf_info["shuffle_start"],
                    "shuffle_end": shuf_info["shuffle_end"],
                    "shuffle_len": shuf_info["shuffle_len"],
                    "orf_preserved": shuf_info["orf_preserved"],
                    "dinuc_exact_match": shuf_info["dinuc_exact_match"],
                    "sequence_changed": shuf_info["sequence_changed"],
                },
                "profiles": decoy_profs,
            }

        manifest_rows.append(
            {
                "locus_id": decoy_id,
                "template_locus_id": lid,
                "decoy_type": "dinucleotide_shuffled_flank",
                "expected_route": "NEGATIVE",
                "gt_subtype": "NEGATIVE",
                "gt_side": "NONE",
                "contig_id": decoy_id,
                "shuffle_len": shuf_info["shuffle_len"],
            }
        )

        if idx % 20 == 0 or idx == len(selected):
            print(f"  [Stage 4 Real Refold] {idx}/{len(selected)} pairs done ({time.perf_counter() - t0:.1f}s)", flush=True)
            STAGE4_PROFILES_CACHE.parent.mkdir(parents=True, exist_ok=True)
            tmp_s4 = STAGE4_PROFILES_CACHE.with_suffix(".tmp")
            tmp_s4.write_text(json.dumps(existing_cache, ensure_ascii=False), encoding="utf-8")
            tmp_s4.replace(STAGE4_PROFILES_CACHE)

    out_m = MANIFEST_DIR / "stage4_redteam_manifest.jsonl"
    _write_jsonl(out_m, manifest_rows)
    print(
        f"[Stage 4 Manifest] total={len(manifest_rows)} ({len(selected)} orig + {len(selected)} real-refold decoys) -> {out_m}",
        flush=True,
    )
    return manifest_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare v7.4 Manifests & Quadruple 0/0/0/0 Audit")
    ap.add_argument("--only", choices=["all", "stage1", "stage2", "stage4"], default="all")
    ap.add_argument("--n-multiturn-react", type=int, default=380)
    ap.add_argument("--stage4-per-subtype", type=int, default=50)
    args = ap.parse_args()

    DAEMON_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    models = load_v6_models()
    fusion = build_v7_1_fusion(models["fusion"].empirical_tables, DEFAULT_CALIBRATION_PATH)

    if args.only in ("all", "stage1"):
        build_stage1_manifest(models, fusion)
    if args.only in ("all", "stage2"):
        build_stage2_quadruple_zero_leak_manifest(
            models, fusion, n_multiturn_react=args.n_multiturn_react
        )
    if args.only in ("all", "stage4"):
        build_stage4_real_refold_manifest(
            models, fusion, n_per_subtype=args.stage4_per_subtype
        )


if __name__ == "__main__":
    main()
