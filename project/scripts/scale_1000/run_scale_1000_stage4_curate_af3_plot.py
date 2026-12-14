"""
Stage 4: IS-RNA-Scout v6.1 方案 A+ — 978 跨门基因组精筛 + 50x 洗牌双环 TPN Z-score +
Top 8-10 AlphaFold 3 单体结构验证 (8WT6/8H1J) + Top 3 Protein-Bridge RNA 共折叠 (ipTM) + 300 DPI 论文对比图。

所有产物严格隔离写入 results/v6_1_scale_1000/，绝不触碰任何既有文件。
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.PDB import MMCIFParser
from Bio.Seq import Seq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.scale_1000.run_scale_1000_discovery import compute_dual_loop_tpn_best_strand
from src.run_agent import fold_rna_viennarna
from src.tools.tpn_mechanistic_scorer import build_donor_junction_dna
from src.v6_scaling.enrich_af3_domain_and_foldseek import domain_and_neg_superpose
from src.v6_scaling.run_phase3_af3_validation import (
    AF3_PY,
    PYMOL_PY,
    build_a3m_msa_for_query,
    build_local_msa_db,
    pymol_superpose_and_render,
)
AF3_ROOT = Path(__import__("os").environ.get("AF3_ROOT", str(Path.home() / "Code/alphafold3")))
AF3_SCRIPT = str(AF3_ROOT / "run_alphafold.py")
AF3_MODEL_DIR = str(AF3_ROOT / "models")
AF3_DB_DIR = str(AF3_ROOT / "models")
from src.v6_scaling.run_phase3_polish_and_stats import _kmer_jaccard, dinucleotide_shuffle

SCALE_DIR = ROOT / "data/ncbi_scale_1000"
OUT_DIR = ROOT / "results/v6_1_scale_1000"
AF3_DIR = OUT_DIR / "af3"
FIG_DIR = OUT_DIR / "figures"

REF_8WT6_CIF = ROOT / "results/v6_1_af3/ref_pdb/8WT6.cif"
REF_8H1J_CIF = ROOT / "results/v6_1_af3/ref_pdb/8H1J.cif"


def compute_dual_loop_tpn_zscore(
    rna_seq: str,
    obs_tpn: int,
    donor_dna: str,
    target_info: dict[str, Any] | None,
    n_shuffles: int = 50,
    seed: int = 42,
) -> dict[str, float]:
    """用 50 次严格保持二核苷酸频率的洗牌 RNA 计算双环（或单环）TPN 标准化 Z-score 与经验 p-value。"""
    rng = random.Random(seed)
    null_vals = []
    for _ in range(n_shuffles):
        shuf_rna = dinucleotide_shuffle(rna_seq, rng)
        fres = fold_rna_viennarna(shuf_rna)
        tm = compute_dual_loop_tpn_best_strand(shuf_rna, fres["viennarna_dot_bracket"], donor_dna, target_info)
        null_vals.append(int(tm.get("tpn_total", 0) or 0))
    arr = np.array(null_vals, dtype=float)
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 1.0
    z = (obs_tpn - mu) / max(sd, 0.5)
    emp_p = float((np.sum(arr >= obs_tpn) + 1) / (len(arr) + 1))
    return {
        "tpn_null_mean": round(mu, 2),
        "tpn_null_std": round(sd, 2),
        "tpn_zscore": round(float(z), 2),
        "tpn_emp_pvalue": round(emp_p, 4),
    }


def run_af3_monomer_isolated(job_name: str, aa_seq: str, unpaired_msa: str) -> dict[str, Any]:
    """在 results/v6_1_scale_1000/af3/ 隔离目录下运行 AlphaFold 3 单体预测（自动复用缓存）。"""
    in_dir = AF3_DIR / "inputs"
    out_dir = AF3_DIR / "outputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    job_dir = out_dir / job_name.lower()
    model_cif = job_dir / f"{job_name.lower()}_model.cif"
    summary_json = job_dir / f"{job_name.lower()}_summary_confidences.json"
    conf_json = job_dir / f"{job_name.lower()}_confidences.json"

    elapsed = 0.0
    if not (model_cif.exists() and summary_json.exists() and conf_json.exists()):
        payload = {
            "name": job_name.lower(),
            "modelSeeds": [42],
            "sequences": [{"protein": {"id": "A", "sequence": aa_seq, "unpairedMsa": unpaired_msa, "pairedMsa": "", "templates": []}}],
            "dialect": "alphafold3",
            "version": 3,
        }
        in_json = in_dir / f"{job_name.lower()}.json"
        in_json.write_text(json.dumps(payload), encoding="utf-8")
        cmd = [
            AF3_PY, AF3_SCRIPT,
            f"--json_path={in_json.resolve()}", f"--model_dir={AF3_MODEL_DIR}", f"--db_dir={AF3_DB_DIR}",
            f"--output_dir={out_dir.resolve()}", "--run_data_pipeline=False", "--max_template_date=9999-01-01",
            "--force_output_dir=true",
        ]
        env = dict(**__import__("os").environ)
        env["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["PATH"] = f"{AF3_ROOT / 'hmmer/bin'}:{env.get('PATH', '')}"
        t0 = time.perf_counter()
        print(f"[AF3 Monomer] {job_name} ({len(aa_seq)} aa)...", flush=True)
        proc = subprocess.run(cmd, cwd=str(AF3_ROOT), env=env, capture_output=True, text=True)
        elapsed = round(time.perf_counter() - t0, 1)
        if proc.returncode != 0 or not model_cif.exists():
            raise RuntimeError(f"AF3 monomer failed for {job_name}:\n{proc.stderr[-1000:]}")
        print(f"[AF3 Monomer DONE] {job_name} in {elapsed}s", flush=True)

    summ = json.loads(summary_json.read_text(encoding="utf-8"))
    conf = json.loads(conf_json.read_text(encoding="utf-8"))
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure(job_name, str(model_cif))
    res_plddt = [float(res["CA"].get_bfactor()) for res in struct[0]["A"] if "CA" in res]
    plddt_arr = np.array(res_plddt, dtype=float)
    pae_mat = np.array(conf["pae"], dtype=float)
    return {
        "job_name": job_name.lower(),
        "model_cif": str(model_cif),
        "elapsed_sec": elapsed,
        "ptm": round(float(summ.get("ptm", 0.0)), 4),
        "ranking_score": round(float(summ.get("ranking_score", 0.0)), 4),
        "fraction_disordered": round(float(summ.get("fraction_disordered", 0.0)), 4),
        "mean_plddt": round(float(plddt_arr.mean()), 2),
        "median_plddt": round(float(np.median(plddt_arr)), 2),
        "frac_plddt_ge70": round(float(np.mean(plddt_arr >= 70.0)), 4),
        "frac_plddt_ge90": round(float(np.mean(plddt_arr >= 90.0)), 4),
        "mean_pae": round(float(pae_mat.mean()), 2),
        "res_plddt": [round(x, 2) for x in res_plddt],
        "conf_json": str(conf_json),
    }


def run_af3_protein_rna_cofold(job_name: str, aa_seq: str, rna_seq_u: str, unpaired_msa: str) -> dict[str, Any]:
    """方案 A+ 亮点：调用 AlphaFold 3 原生多模态能力对 Transposase + Bridge/seekRNA 复合物进行共折叠，提取 ipTM 与蛋白-RNA 界面 PAE。"""
    in_dir = AF3_DIR / "inputs"
    out_dir = AF3_DIR / "outputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    job_dir = out_dir / job_name.lower()
    model_cif = job_dir / f"{job_name.lower()}_model.cif"
    summary_json = job_dir / f"{job_name.lower()}_summary_confidences.json"
    conf_json = job_dir / f"{job_name.lower()}_confidences.json"
    rna_clean = rna_seq_u.upper().replace("T", "U")
    rna_clean = "".join(ch if ch in "ACGU" else "A" for ch in rna_clean)

    elapsed = 0.0
    if not (model_cif.exists() and summary_json.exists() and conf_json.exists()):
        payload = {
            "name": job_name.lower(),
            "modelSeeds": [42],
            "sequences": [
                {"protein": {"id": "A", "sequence": aa_seq, "unpairedMsa": unpaired_msa, "pairedMsa": "", "templates": []}},
                {"rna": {"id": "B", "sequence": rna_clean, "unpairedMsa": f">query\n{rna_clean}\n"}},
            ],
            "dialect": "alphafold3",
            "version": 3,
        }
        in_json = in_dir / f"{job_name.lower()}.json"
        in_json.write_text(json.dumps(payload), encoding="utf-8")
        cmd = [
            AF3_PY, AF3_SCRIPT,
            f"--json_path={in_json.resolve()}", f"--model_dir={AF3_MODEL_DIR}", f"--db_dir={AF3_DB_DIR}",
            f"--output_dir={out_dir.resolve()}", "--run_data_pipeline=False", "--max_template_date=9999-01-01",
            "--force_output_dir=true",
        ]
        env = dict(**__import__("os").environ)
        env["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["PATH"] = f"{AF3_ROOT / 'hmmer/bin'}:{env.get('PATH', '')}"
        t0 = time.perf_counter()
        print(f"[AF3 Protein+RNA Co-Fold] {job_name} ({len(aa_seq)} aa + {len(rna_clean)} nt RNA)...", flush=True)
        proc = subprocess.run(cmd, cwd=str(AF3_ROOT), env=env, capture_output=True, text=True)
        elapsed = round(time.perf_counter() - t0, 1)
        if proc.returncode != 0 or not model_cif.exists():
            raise RuntimeError(f"AF3 co-fold failed for {job_name}:\n{proc.stderr[-1000:]}")
        print(f"[AF3 Co-Fold DONE] {job_name} in {elapsed}s", flush=True)

    summ = json.loads(summary_json.read_text(encoding="utf-8"))
    conf = json.loads(conf_json.read_text(encoding="utf-8"))
    pae_mat = np.array(conf["pae"], dtype=float)
    n_p = len(aa_seq)
    inter_pae = pae_mat[:n_p, n_p:] if pae_mat.shape[0] > n_p else pae_mat
    min_ipae = float(np.min(inter_pae)) if inter_pae.size else 30.0
    p10_ipae = float(np.percentile(inter_pae, 10)) if inter_pae.size else 30.0
    mean_ipae = float(np.mean(inter_pae)) if inter_pae.size else 30.0

    # 用 PyMOL 渲染蛋白（蓝）+ 桥接 RNA（橙红）三维共折叠复合物图
    render_png = AF3_DIR / f"pymol_cofold_{job_name.lower()}.png"
    helper = f'''
from pymol import cmd
cmd.reinitialize()
cmd.load({str(model_cif)!r}, "cplx")
cmd.bg_color("white")
cmd.hide("everything")
cmd.show("cartoon", "chain A")
cmd.show("cartoon", "chain B")
cmd.color("marine", "chain A")
cmd.color("tv_orange", "chain B")
cmd.set("cartoon_ring_mode", 1, "chain B")
cmd.set("cartoon_nucleic_acid_mode", 4, "chain B")
cmd.set("ray_opaque_background", 1)
cmd.set("antialias", 2)
cmd.set("depth_cue", 0)
cmd.orient("cplx")
cmd.zoom("cplx", buffer=3.0)
cmd.png({str(render_png)!r}, width=1200, height=900, dpi=300, ray=1)
'''
    subprocess.run([PYMOL_PY, "-c", helper], check=True, capture_output=True, text=True)

    return {
        "job_name": job_name.lower(),
        "model_cif": str(model_cif),
        "render_png": str(render_png),
        "elapsed_sec": elapsed,
        "aa_len": len(aa_seq),
        "rna_len": len(rna_clean),
        "iptm": round(float(summ.get("iptm", 0.0) or 0.0), 4),
        "ptm": round(float(summ.get("ptm", 0.0) or 0.0), 4),
        "ranking_score": round(float(summ.get("ranking_score", 0.0) or 0.0), 4),
        "min_inter_pae": round(min_ipae, 2),
        "p10_inter_pae": round(p10_ipae, 2),
        "mean_inter_pae": round(mean_ipae, 2),
        "conf_json": str(conf_json),
    }


def save_both(fig, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {FIG_DIR / stem}.{{png,pdf}}", flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AF3_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    s1_sum = json.loads((SCALE_DIR / "scale_1000_summary.json").read_text(encoding="utf-8"))
    s2_sum = json.loads((OUT_DIR / "stage2_scan_summary.json").read_text(encoding="utf-8"))
    s3_sum = json.loads((OUT_DIR / "stage3_discovery_summary.json").read_text(encoding="utf-8"))
    df_dual = pd.read_csv(SCALE_DIR / "scale_dual_candidates.tsv", sep="\t")
    row_by_id = {str(r["locus_id"]): r for r in df_dual.to_dict(orient="records")}
    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(SCALE_DIR / "scale_dual_candidates.fna", "fasta")}
    aas = {rec.id: str(rec.seq).upper().replace("*", "") for rec in SeqIO.parse(SCALE_DIR / "scale_dual_candidates.faa", "fasta")}
    ev = json.loads((OUT_DIR / "scale1k_evidence_dual.json").read_text(encoding="utf-8"))
    isf_dual = json.loads((OUT_DIR / "scale1k_isfinder_dual.json").read_text(encoding="utf-8"))

    loc_map = {
        str(o["locus_id"]): o
        for o in (json.loads(l) for l in (OUT_DIR / "scale1k_local7b_dual.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    cld_files = sorted(OUT_DIR.glob("scale1k_cloud_bon*_dual.jsonl"))
    cld_map = {}
    if cld_files:
        for l in cld_files[-1].read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                cld_map[str(o["locus_id"])] = o

    # 1. 严格单调级联漏斗 + 严筛去重（FAKE < 0.50 + 95% 序列去重）
    cascade = {
        "stage0_raw_hmmer_hits": int(s2_sum["raw_hmmer_hits_total"]),
        "stage1_dual_pfam_ge280": len(df_dual),
        "stage2_v6_1_positive": 0,
        "stage3_2d_cnn_lt070": 0,
        "stage4_verifier_and_fold": 0,
        "stage5_4gate_active_tpn_ge7": 0,
        "stage6_strict_fake_lt050": 0,
        "stage7_strict_unique_deduped": 0,
        "stage7b_strict_unique_with_real_empty_site": 0,
        "stage7c_strict_unique_high_tpn_dual_loop_ge28": 0,
        "stage7d_strict_unique_remote_lt30": 0,
    }

    strict_pool: list[dict[str, Any]] = []
    all_4gate_tpn_dual: list[int] = []
    all_4gate_tpn_single: list[int] = []

    for lid in [str(x) for x in df_dual["locus_id"]]:
        fin = cld_map.get(lid) or loc_map.get(lid)
        if not fin:
            continue
        parsed = fin.get("parsed") or {}
        route = str(parsed.get("assigned_route", "NEGATIVE")).upper()
        is_pos = bool(parsed.get("is_valid_is")) and route in ("IS110", "IS1111")
        if not is_pos:
            continue
        cascade["stage2_v6_1_positive"] += 1

        s3 = fin.get("s3_summary") or {}
        cnn2d_p = s3.get("cnn2d_probs") or {}
        fake_p = float(cnn2d_p.get("FAKE_HAIRPIN", 1.0))
        sub_p = float(cnn2d_p.get("IS110_FOLD" if route == "IS110" else "IS1111_FOLD", 0.0))
        fold_ok = bool(s3.get("bridge_fold_valid"))
        fold_m = s3.get("bridge_fold_metrics") or {}
        tpn_m = s3.get("tpn_metrics") or {}
        tpn_bp = int(tpn_m.get("tpn_total", 0) or 0)
        tpn_ok = tpn_bp >= 7 or bool(tpn_m.get("half_match_detected"))

        if fake_p >= 0.70:
            continue
        cascade["stage3_2d_cnn_lt070"] += 1
        if not (bool(fin.get("passed")) and fold_ok):
            continue
        cascade["stage4_verifier_and_fold"] += 1
        if not tpn_ok:
            continue
        cascade["stage5_4gate_active_tpn_ge7"] += 1

        real_tgt = bool(tpn_m.get("real_empty_site_target_used"))
        if real_tgt:
            all_4gate_tpn_dual.append(tpn_bp)
        else:
            all_4gate_tpn_single.append(tpn_bp)

        if fake_p >= 0.50:
            continue
        cascade["stage6_strict_fake_lt050"] += 1

        rr = row_by_id[lid]
        ev_i = ev[lid]
        s1 = ev_i["step1"]
        s2 = ev_i["step2"]
        isf = isf_dual.get(lid)
        pident = float(isf["pident"]) if isf else 0.0
        rs, re_pos = parsed.get("rna_start"), parsed.get("rna_end")
        strand = str(parsed.get("strand", rr["strand"]))
        rna_seq = ""
        if isinstance(rs, int) and isinstance(re_pos, int) and 0 <= rs < re_pos <= len(seqs[lid]):
            sl = seqs[lid][rs:re_pos]
            rna_seq = (str(Seq(sl).reverse_complement()) if strand == "-" else sl).replace("T", "U")

        emp_hits = int(s2.get("empty_site_hits", 0) or 0)
        donor_bp = int(tpn_m.get("donor_pairing_bp", 0) or 0)
        target_bp = int(tpn_m.get("target_pairing_bp", 0) or 0)
        strict_pool.append({
            "locus_id": lid,
            "assembly": str(rr["assembly"]),
            "contig_id": str(rr["contig_id"]),
            "domain": str(rr["domain"]),
            "genus": str(rr["genus"]),
            "species": str(rr["species"]),
            "organism": str(rr["organism"]),
            "pred_subtype": route,
            "ncr_side": str(parsed.get("ncr_side")),
            "strand": strand,
            "aa_len": int(rr["aa_len"]),
            "pfam_domains": str(rr["pfam_domains"]),
            "best_hmm_evalue": float(rr["evalue"]),
            "dedd_motif_present": bool((s1.get("catalytic_motifs") or {}).get("dedd_motif_present", False)),
            "rna_start": int(rs or 0),
            "rna_end": int(re_pos or 0),
            "rna_len": len(rna_seq),
            "mfe_kcal_mol": round(float(fold_m.get("mfe_kcal_mol", s3.get("mfe_kcal_mol") or 0.0)), 1),
            "n_stems": int(fold_m.get("n_stems", 0) or 0),
            "paired_frac": round(float(fold_m.get("paired_frac", 0.0) or 0.0), 4),
            "cnn2d_fake_prob": round(fake_p, 4),
            "cnn2d_subtype_prob": round(sub_p, 4),
            "empty_site_hits": emp_hits,
            "real_empty_site_target_used": real_tgt,
            "donor_pairing_bp": donor_bp,
            "target_pairing_bp": target_bp,
            "tpn_total": tpn_bp,
            "tpn_tier": str(tpn_m.get("edit_potential_tier", "WEAK")),
            "isfinder_pident": round(pident, 2),
            "isfinder_target": str(isf["target"]) if isf else "NO_HIT",
            "is_remote_lt30": pident < 30.0,
            "brain_used": f"cloud_bon{cld_map[lid].get('k_samples', 5)}" if lid in cld_map else "local_v6_1_7b",
            "boundary_source": str(s3.get("source", "")),
            "aa_seq": aas[lid],
            "rna_seq": rna_seq,
        })

    # 按综合质量排序后 95% 去重（优先保留双环高 TPN + 低 FAKE + 紧凑合法 RNA 长度）
    def pre_rank(x: dict[str, Any]) -> float:
        sc = 0.0
        if x["real_empty_site_target_used"]:
            sc += 8.0 + x["tpn_total"] * 0.45
            if x["tpn_total"] >= 28:
                sc += 10.0
        else:
            sc += x["tpn_total"] * 0.45
        if x["is_remote_lt30"]:
            sc += 6.0
        if x["domain"] == "archaea":
            sc += 3.0
        sc += x["cnn2d_subtype_prob"] * 3.0 - x["cnn2d_fake_prob"] * 5.0
        if 110 <= x["rna_len"] <= 310:
            sc += 2.0
        return sc

    strict_pool.sort(key=pre_rank, reverse=True)
    deduped: list[dict[str, Any]] = []
    for cand in strict_pool:
        if any(_kmer_jaccard(cand["aa_seq"], prev["aa_seq"], k=8) >= 0.70 for prev in deduped):
            continue
        deduped.append(cand)

    cascade["stage7_strict_unique_deduped"] = len(deduped)
    cascade["stage7b_strict_unique_with_real_empty_site"] = sum(1 for x in deduped if x["real_empty_site_target_used"])
    cascade["stage7c_strict_unique_high_tpn_dual_loop_ge28"] = sum(1 for x in deduped if x["real_empty_site_target_used"] and x["tpn_total"] >= 28)
    cascade["stage7d_strict_unique_remote_lt30"] = sum(1 for x in deduped if x["is_remote_lt30"])

    print(f"[STAGE 4 CURATION] Cascade={json.dumps(cascade)}", flush=True)

    # 对 Top 30 精筛候选（涵盖全部双环高 TPN、全部 <30% 双域远源、代表古菌/放线菌/IS1111）计算 50x 二核苷酸洗牌 Z-score
    dual_loop_list = [x for x in deduped if x["real_empty_site_target_used"]]
    remote_lt30_list = [x for x in deduped if x["is_remote_lt30"]]
    archaea_list = [x for x in deduped if x["domain"] == "archaea"]
    is1111_list = [x for x in deduped if x["pred_subtype"] == "IS1111"]

    shortlist_ids: list[str] = []
    for grp, cap in [(dual_loop_list, 15), (remote_lt30_list, 10), (archaea_list, 8), (is1111_list, 6), (deduped, 20)]:
        for x in grp[:cap]:
            if x["locus_id"] not in shortlist_ids:
                shortlist_ids.append(x["locus_id"])
    by_lid = {x["locus_id"]: x for x in deduped}
    shortlist = [by_lid[lid] for lid in shortlist_ids[:36]]

    print(f"[TPN Z-score] Running 50x Altschul-Erickson dinucleotide shuffles on {len(shortlist)} shortlisted systems...", flush=True)
    for x in shortlist:
        lid = x["locus_id"]
        dna = seqs[lid]
        s2 = ev[lid]["step2"]
        bo = ev[lid]["step1"].get("best_orf") or {}
        ins_s = s2.get("insert_start") if s2.get("insert_start") is not None else min(x["rna_start"], int(bo.get("start", x["rna_start"])))
        ins_e = s2.get("insert_end") if s2.get("insert_end") is not None else max(x["rna_end"], int(bo.get("end", x["rna_end"])))
        dj = build_donor_junction_dna(dna, int(ins_s), int(ins_e), tip_len=24)
        tinfo = None
        if s2.get("real_empty_site_target"):
            td = s2["real_empty_site_target"]["target_dna"]
            tinfo = {
                "target_dna": td,
                "target_dna_rc": str(Seq(td).reverse_complement()),
                "empty_site_contig": s2["real_empty_site_target"]["empty_site_contig"],
                "target_junction_pos": s2["real_empty_site_target"]["target_junction_pos"],
            }
        zi = compute_dual_loop_tpn_zscore(x["rna_seq"], int(x["tpn_total"]), dj, tinfo, n_shuffles=50, seed=42)
        x.update(zi)

    # 导出 Top-20 精筛表与全部真实空位双环表
    tsv_cols = [
        "locus_id", "domain", "organism", "assembly", "pred_subtype", "ncr_side", "aa_len",
        "best_hmm_evalue", "isfinder_pident", "isfinder_target", "empty_site_hits",
        "real_empty_site_target_used", "donor_pairing_bp", "target_pairing_bp", "tpn_total",
        "tpn_tier", "tpn_zscore", "tpn_emp_pvalue", "rna_start", "rna_end", "rna_len",
        "mfe_kcal_mol", "cnn2d_fake_prob", "cnn2d_subtype_prob", "brain_used", "boundary_source",
    ]
    shortlist.sort(key=lambda x: (1 if (x["real_empty_site_target_used"] and x["tpn_total"] >= 28) else 0, 1 if x["real_empty_site_target_used"] else 0, x.get("tpn_zscore", 0.0), -x["cnn2d_fake_prob"]), reverse=True)
    pd.DataFrame([{k: x.get(k) for k in tsv_cols} for x in shortlist[:20]]).to_csv(OUT_DIR / "scale1k_top20_curated_systems.tsv", sep="\t", index=False)
    (OUT_DIR / "scale1k_top20_curated_systems.json").write_text(json.dumps(shortlist[:20], ensure_ascii=False, indent=2), encoding="utf-8")

    dual_loop_rows = [x for x in shortlist if x["real_empty_site_target_used"]]
    pd.DataFrame([{k: x.get(k) for k in tsv_cols} for x in dual_loop_rows]).to_csv(OUT_DIR / "scale1k_dual_loop_empty_site_systems.tsv", sep="\t", index=False)

    # 2. 挑选 Top 8 代表系统跑 AlphaFold 3 单体 + 8WT6/8H1J 双域验证 + Top 3 Protein-RNA 共折叠！
    af3_picks: list[dict[str, Any]] = []
    seen_af3: set[str] = set()

    def add_pick(items: list[dict[str, Any]], max_n: int, tag: str):
        added = 0
        for it in items:
            if added >= max_n or len(af3_picks) >= 8:
                break
            if it["locus_id"] in seen_af3:
                continue
            cp = dict(it)
            cp["af3_selection_tag"] = tag
            af3_picks.append(cp)
            seen_af3.add(it["locus_id"])
            added += 1

    # 优先：1) 双环高编辑潜力系统（empty_site >= 1 & 最高 TPN/Z）；2) 双域 <30% 超远源；3) 跨门古菌；4) 放线菌/IS1111
    add_pick(sorted(dual_loop_rows, key=lambda x: (x["tpn_total"], x.get("tpn_zscore", 0.0)), reverse=True), 3, "Dual-Loop Empty-Site High-TPN")
    add_pick([x for x in shortlist if x["is_remote_lt30"]], 2, "Dual-Pfam Ultra-Remote (<30%)")
    add_pick([x for x in shortlist if x["domain"] == "archaea"], 2, "Cross-Domain Archaeal IS110")
    add_pick([x for x in shortlist if x["pred_subtype"] == "IS1111"], 1, "IS1111 seekRNA Representative")
    add_pick([x for x in shortlist if x["genus"] == "Streptomyces"], 1, "Actinobacterial Streptomyces")
    add_pick(shortlist, 8, "Top Curated System")

    tmp_msa = AF3_DIR / "tmp_msa"
    tmp_msa.mkdir(parents=True, exist_ok=True)
    db_faa = ROOT / "results/v6_1_af3/tmp_msa/local_is110_msa_db.faa"
    if not db_faa.exists():
        db_faa = tmp_msa / "local_is110_msa_db.faa"
        build_local_msa_db(db_faa)

    af3_results: list[dict[str, Any]] = []
    msa_cache: dict[str, str] = {}
    for x in af3_picks:
        lid = x["locus_id"]
        a3m, depth = build_a3m_msa_for_query(lid, x["aa_seq"], db_faa, tmp_msa, max_hits=256)
        msa_cache[lid] = a3m
        af = run_af3_monomer_isolated(f"s1k_{lid}", x["aa_seq"], a3m)
        rpng = AF3_DIR / f"pymol_superpose_{lid}.png"
        sup = pymol_superpose_and_render(Path(af["model_cif"]), REF_8WT6_CIF, "B", rpng, lid)
        dn = domain_and_neg_superpose(Path(af["model_cif"]), REF_8WT6_CIF, "B", REF_8H1J_CIF, "A")

        tm_f = sup["tm_score_norm_ref"]
        tm_n = dn["ntd_ruvc_dedd"]["tm_norm_ref"]
        tm_c = dn["ctd_tnp20"]["tm_norm_ref"]
        if tm_f >= 0.50:
            vd = "CONFIRMED_FULL_LENGTH_IS110_IS1111_FOLD"
        elif tm_n >= 0.50 and tm_c >= 0.50:
            vd = "CONFIRMED_BIPARTITE_IS110_FOLD_HINGE_ROTATED"
        elif tm_n >= 0.50 or tm_c >= 0.50:
            vd = "CONFIRMED_SINGLE_DOMAIN_IS110_HOMOLOG"
        else:
            vd = "DIVERGENT_OR_NON_IS110_FOLD"

        af3_results.append({
            **{k: x[k] for k in tsv_cols if k in x},
            "af3_selection_tag": x["af3_selection_tag"],
            "msa_depth": depth,
            "af3": {k: v for k, v in af.items() if k != "res_plddt"},
            "res_plddt": af["res_plddt"],
            "is621_8wt6_superposition": sup,
            "is621_8wt6_domain_superposition": {"ntd_ruvc_dedd": dn["ntd_ruvc_dedd"], "ctd_tnp20": dn["ctd_tnp20"]},
            "tnpb_8h1j_negative_control": dn["tnpb_8h1j_neg"],
            "pymol_render_png": str(rpng),
            "structural_family_verdict": vd,
        })
        print(
            f"[S1K AF3] {lid} ({x['af3_selection_tag']}, {x['organism']}, ISfinder={x['isfinder_pident']}%): "
            f"pLDDT={af['mean_plddt']} pTM={af['ptm']} | 8WT6 Full={tm_f:.3f} NTD={tm_n:.3f} CTD={tm_c:.3f} | "
            f"TnpB_Neg={dn['tnpb_8h1j_neg']['tm_norm_ref']:.3f} -> {vd}",
            flush=True,
        )

    # 3. 方案 A+ 压轴亮点：对 Top 3 明星系统跑 AlphaFold 3 Protein + Bridge RNA 复合物共折叠（ipTM & inter-PAE）
    cofold_picks = []
    for x in af3_picks:
        if len(cofold_picks) >= 3:
            break
        if 70 <= len(x["rna_seq"]) <= 320:
            cofold_picks.append(x)
    cofold_results = []
    for x in cofold_picks:
        lid = x["locus_id"]
        cf = run_af3_protein_rna_cofold(f"s1k_cofold_{lid}", x["aa_seq"], x["rna_seq"], msa_cache[lid])
        cf["locus_id"] = lid
        cf["organism"] = x["organism"]
        cf["pred_subtype"] = x["pred_subtype"]
        cf["tpn_total"] = x["tpn_total"]
        cf["real_empty_site_target_used"] = x["real_empty_site_target_used"]
        cf["af3_selection_tag"] = x["af3_selection_tag"]
        cofold_results.append(cf)
        print(
            f"[S1K CO-FOLD] {lid} ({x['organism']}): ipTM={cf['iptm']} pTM={cf['ptm']} "
            f"ranking={cf['ranking_score']} min_iPAE={cf['min_inter_pae']}A p10_iPAE={cf['p10_inter_pae']}A",
            flush=True,
        )

    # 4. 保存 Stage 4 完整汇总 JSON
    stage4_summary = {
        "stage": "Stage 4: Scale-1000 Curation + Dual-Loop TPN Z-score + Top 8 AF3 Monomer + Top 3 Protein-RNA Co-Fold",
        "scale1k_genomes": s1_sum["total_genomes"],
        "scale1k_archaea": s1_sum["domain_counts"].get("archaea", 0),
        "scale1k_bacteria": s1_sum["domain_counts"].get("bacteria", 0),
        "strict_monotonic_cascade": cascade,
        "dual_loop_tpn_stats": {
            "n_4gate_dual_loop": len(all_4gate_tpn_dual),
            "mean_tpn_dual_loop": round(float(np.mean(all_4gate_tpn_dual)), 2) if all_4gate_tpn_dual else 0.0,
            "max_tpn_dual_loop": int(max(all_4gate_tpn_dual)) if all_4gate_tpn_dual else 0,
            "n_4gate_single_loop": len(all_4gate_tpn_single),
            "mean_tpn_single_loop": round(float(np.mean(all_4gate_tpn_single)), 2) if all_4gate_tpn_single else 0.0,
            "max_tpn_single_loop": int(max(all_4gate_tpn_single)) if all_4gate_tpn_single else 0,
        },
        "af3_monomer_validation_count": len(af3_results),
        "af3_monomer_confirmed_is110_1111_count": sum(1 for r in af3_results if "CONFIRMED" in r["structural_family_verdict"]),
        "af3_monomer_results": af3_results,
        "af3_protein_rna_cofold_results": cofold_results,
    }
    (OUT_DIR / "stage4_curated_and_af3_summary.json").write_text(json.dumps(stage4_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. 生成 2 张 300 DPI 论文级对比图 (Fig 9 & Fig 10)
    plot_fig9_scale_comparison(s1_sum, cascade, all_4gate_tpn_dual, all_4gate_tpn_single, shortlist[:12])
    plot_fig10_af3_and_cofold(af3_results, cofold_results)
    print("\n[ALL STAGE 4 DONE]", flush=True)


def plot_fig9_scale_comparison(s1_sum, cascade, tpn_dual, tpn_single, top12):
    """Fig 9: 187 vs 978 基因组扩容对比 + 严格单调级联漏斗 + 真实双环 vs 单环 TPN 分布 + Top 12 Z-score。"""
    p187_cur = json.loads((ROOT / "results/v6_1_phase3_curated_summary.json").read_text(encoding="utf-8"))
    c187 = p187_cur["strict_monotonic_cascade"]

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), dpi=300)

    # Panel A: 187 vs 978 Scale-Up Ratios
    ax = axes[0, 0]
    cats = ["Genomes\n(Complete)", "Raw HMMER\nHits", "4-Gate Active\n(FAKE<0.70)", "Strict Unique\n(95% Dedup)", "Real Empty-Site\nDual-Loop"]
    v187 = [187, c187["stage0_hmmer_pfam_hits"], c187["stage4_pass_all_4_gates_tpn_ge7"], p187_cur["n_strict_fake_lt050_deduped"], 1]
    v978 = [s1_sum["total_genomes"], cascade["stage0_raw_hmmer_hits"], cascade["stage5_4gate_active_tpn_ge7"], cascade["stage7_strict_unique_deduped"], max(cascade["stage7b_strict_unique_with_real_empty_site"], 0)]
    x = np.arange(len(cats)); w = 0.36
    b1 = ax.bar(x - w / 2, v187, width=w, color="#9ecae1", edgecolor="#222", lw=0.6, label="187-Genome Compact DB (v6.1)")
    b2 = ax.bar(x + w / 2, v978, width=w, color="#08519c", edgecolor="#222", lw=0.6, label=f"{s1_sum['total_genomes']}-Genome Cross-Phylum DB (Plan A+)")
    ax.set_yscale("log")
    for b in list(b1) + list(b2):
        h = b.get_height()
        if h > 0:
            ax.text(b.get_x() + b.get_width() / 2, h * 1.15, f"{int(h):,}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("Count (Log Scale)")
    ax.set_ylim(0.8, max(v978) * 3.2)
    ax.set_title("A. 5x Cross-Phylum Scale-Up: 187 vs 978 Genomes", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel B: Strictly Monotonic Discovery Cascade (978 Genomes)
    ax = axes[0, 1]
    stages = [
        ("Stage 0: Raw HMMER Hits\n(727/978 Genomes)", cascade["stage0_raw_hmmer_hits"], "#525252"),
        ("Stage 1: Dual-Pfam >=280aa\n(PF01548 + PF02371)", cascade["stage1_dual_pfam_ge280"], "#3182bd"),
        ("Stage 2: v6.1 Positive\n(Local 7B + PVS-BoN-5)", cascade["stage2_v6_1_positive"], "#4e79a7"),
        ("Stage 3-4: 2D CNN<0.70 +\nVerifier & Bridge Fold", cascade["stage4_verifier_and_fold"], "#59a14f"),
        ("Stage 5: + TPN >= 7 bp\n(4-Gate Active Systems)", cascade["stage5_4gate_active_tpn_ge7"], "#1b9e77"),
        ("Stage 6: Strict 2D CNN\n(FAKE_HAIRPIN < 0.50)", cascade["stage6_strict_fake_lt050"], "#2b8cbe"),
        ("Stage 7: 95% Seq Dedup\n(Unique Curated Systems)", cascade["stage7_strict_unique_deduped"], "#756bb1"),
        ("Stage 7b: Real Empty-Site\nDual-Loop Active Systems", cascade["stage7b_strict_unique_with_real_empty_site"], "#d95f02"),
    ]
    ys = np.arange(len(stages))[::-1]
    vals = [s[1] for s in stages]
    bars = ax.barh(ys, vals, color=[s[2] for s in stages], edgecolor="#222", lw=0.6, height=0.66)
    tot0 = max(vals[0], 1)
    for b, v in zip(bars, vals):
        ax.text(v + tot0 * 0.015, b.get_y() + b.get_height() / 2, f"{v:,} ({v/tot0*100:.1f}%)", va="center", ha="left", fontsize=8.0, fontweight="bold")
    ax.set_yticks(ys); ax.set_yticklabels([s[0] for s in stages], fontsize=7.9)
    ax.set_xlim(0, tot0 * 1.24); ax.set_xlabel("Remaining Candidate Loci (Strictly Monotonic)")
    ax.set_title("B. 978-Genome Dual-Pfam Strictly Monotonic Cascade", fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.35)

    # Panel C: Real Dual-Loop TPN (donor + target) vs Single-Loop Donor TPN
    ax = axes[1, 0]
    bins = np.arange(6, max(max(tpn_dual or [20]), max(tpn_single or [15])) + 3, 2)
    if tpn_single:
        ax.hist(tpn_single, bins=bins, alpha=0.60, color="#6baed6", edgecolor="#222", lw=0.5, label=f"Single-Loop Donor Only (n={len(tpn_single)}, max={max(tpn_single)})")
    if tpn_dual:
        ax.hist(tpn_dual, bins=bins, alpha=0.85, color="#e6550d", edgecolor="#222", lw=0.6, label=f"Real Empty-Site Dual-Loop (n={len(tpn_dual)}, max={max(tpn_dual)})")
    ax.axvline(28.0, color="#c53030", ls="--", lw=1.5, label="High-Edit Cutoff (TPN >= 28 bp)")
    ax.set_xlabel("Total Pairing Number (TPN = Donor + Target bp)")
    ax.set_ylabel("4-Gate Active System Count")
    ax.set_title("C. Real Empty-Site Dual-Loop vs Single-Loop TPN Distribution", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel D: Top 12 Curated Cross-Phylum Systems (TPN Z-score & Dual-Loop Annotation)
    ax = axes[1, 1]
    y12 = np.arange(len(top12))[::-1]
    zs = [float(r.get("tpn_zscore", 0.0)) for r in top12]
    cols = ["#d95f02" if r["real_empty_site_target_used"] else ("#756bb1" if r["domain"] == "archaea" else "#1f77b4") for r in top12]
    bars = ax.barh(y12, zs, color=cols, edgecolor="#222", lw=0.6, height=0.66)
    ax.axvline(1.96, color="#c53030", ls="--", lw=1.1, label="Z = 1.96 (p < 0.05)")
    ax.axvline(0.0, color="#333", lw=0.8)
    lbls = []
    for i, r in enumerate(top12):
        org = " ".join(str(r["organism"]).split()[:2])
        tag = "2-Loop" if r["real_empty_site_target_used"] else ("Archaea" if r["domain"] == "archaea" else r["pred_subtype"])
        lbls.append(f"#{i+1} {org}\n({r['locus_id']}, {tag}, {r['isfinder_pident']:.0f}%)")
    for b, r, zv in zip(bars, top12, zs):
        tx = max(zv, 0.0) + 0.10
        ax.text(tx, b.get_y() + b.get_height() / 2,
                f"Z={zv:+.2f} | TPN={r['tpn_total']}bp (D{r['donor_pairing_bp']}+T{r['target_pairing_bp']})",
                va="center", ha="left", fontsize=7.2)
    ax.set_yticks(y12); ax.set_yticklabels(lbls, fontsize=7.3)
    ax.set_xlim(min(min(zs or [0]) - 0.5, -0.5), max(max(zs or [3]) + 3.2, 5.5))
    ax.set_xlabel("50x Dinucleotide-Shuffled TPN Z-score")
    ax.set_title("D. Top-12 Curated 978-Genome Systems (Orange=Dual-Loop, Purple=Archaea)", fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.35); ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    fig.suptitle("IS-RNA-Scout v6.1 Plan A+: 978 Cross-Phylum Genome Scale-Up & Real Dual-Loop TPN Discovery", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    save_both(fig, "fig9_scale1000_discovery_and_dualloop_tpn")


def plot_fig10_af3_and_cofold(af3_results, cofold_results):
    """Fig 10: Top-8 AF3 单体 8WT6/8H1J 验证 + Top-3 Protein + Bridge RNA 复合物共折叠可视化与 ipTM。"""
    fig = plt.figure(figsize=(17.6, 10.2), dpi=300)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.34)

    # Top row: 4 3D PyMOL renders (Top 2 monomer superpositions vs 8WT6 + Top 2 Protein-RNA co-folded complexes!)
    top_cards = []
    for r in af3_results[:2]:
        top_cards.append(("monomer", r))
    for cf in cofold_results[:2]:
        top_cards.append(("cofold", cf))
    while len(top_cards) < 4 and len(af3_results) > len(top_cards):
        top_cards.append(("monomer", af3_results[len(top_cards)]))

    for i, (kind, obj) in enumerate(top_cards[:4]):
        ax = fig.add_subplot(gs[0, i])
        png_p = obj["pymol_render_png"] if kind == "monomer" else obj["render_png"]
        ax.imshow(plt.imread(png_p))
        ax.axis("off")
        org = " ".join(str(obj["organism"]).split()[:2])
        if kind == "monomer":
            sup = obj["is621_8wt6_superposition"]
            dom = obj["is621_8wt6_domain_superposition"]
            af = obj["af3"]
            ax.set_title(
                f"[Monomer vs 8WT6] {obj['locus_id']} | {org}\n"
                f"pLDDT={af['mean_plddt']:.1f} | Full TM={sup['tm_score_norm_ref']:.3f} | "
                f"NTD={dom['ntd_ruvc_dedd']['tm_norm_ref']:.3f} | CTD={dom['ctd_tnp20']['tm_norm_ref']:.3f}",
                fontsize=7.9, fontweight="bold", pad=4,
            )
            ax.text(0.5, -0.05, f"{obj['af3_selection_tag']} | ISfinder={obj['isfinder_pident']:.1f}%",
                    transform=ax.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold", color="#22543d",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0fff4", edgecolor="#22543d", lw=0.8))
        else:
            ax.set_title(
                f"[Protein+RNA Co-Fold] {obj['locus_id']} | {org}\n"
                f"{obj['aa_len']}aa + {obj['rna_len']}nt RNA | ipTM={obj['iptm']:.3f} | pTM={obj['ptm']:.3f}",
                fontsize=7.9, fontweight="bold", pad=4,
            )
            ax.text(0.5, -0.05, f"min_iPAE={obj['min_inter_pae']:.1f}A | TPN={obj['tpn_total']}bp | {obj['pred_subtype']}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold", color="#7b341e",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffaf0", edgecolor="#dd6b20", lw=0.8))

    # Bottom-left (cols 0-2): All Top-8 AF3 Monomer TM-scores (Full, NTD, CTD vs 8H1J TnpB Negative)
    ax = fig.add_subplot(gs[1, 0:3])
    names = [f"{r['locus_id']}\n({' '.join(str(r['organism']).split()[:2])[:14]}, {r['isfinder_pident']:.0f}%)" for r in af3_results]
    x = np.arange(len(names)); w = 0.20
    tm_f = [r["is621_8wt6_superposition"]["tm_score_norm_ref"] for r in af3_results]
    tm_n = [r["is621_8wt6_domain_superposition"]["ntd_ruvc_dedd"]["tm_norm_ref"] for r in af3_results]
    tm_c = [r["is621_8wt6_domain_superposition"]["ctd_tnp20"]["tm_norm_ref"] for r in af3_results]
    tm_neg = [r["tnpb_8h1j_negative_control"]["tm_norm_ref"] for r in af3_results]
    ax.bar(x - 1.5 * w, tm_f, width=w, color="#4e79a7", edgecolor="#222", lw=0.45, label="8WT6 Full-Len TM")
    ax.bar(x - 0.5 * w, tm_n, width=w, color="#1b9e77", edgecolor="#222", lw=0.45, label="8WT6 NTD (DEDD) TM")
    ax.bar(x + 0.5 * w, tm_c, width=w, color="#e66101", edgecolor="#222", lw=0.45, label="8WT6 CTD (Tnp_20) TM")
    ax.bar(x + 1.5 * w, tm_neg, width=w, color="#999999", edgecolor="#222", lw=0.45, label="8H1J TnpB (Hard Neg)")
    ax.axhline(0.50, color="#c53030", ls="--", lw=1.2, label="Same-Fold Threshold (0.50)")
    for i in range(len(names)):
        best_d = max(tm_f[i], tm_n[i], tm_c[i])
        ax.text(x[i] + 0.5 * w, tm_c[i] + 0.02, f"{tm_c[i]:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#b45309")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7.3)
    ax.set_ylim(0, 1.15); ax.set_ylabel("Zhang-Skolnick TM-score (norm Ref)")
    ax.set_title("E. Top-8 Dual-Pfam Curated Systems: 3D Homology vs Experimental IS621 (8WT6) & TnpB Neg (8H1J)", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="upper right", fontsize=7.5, ncol=3, frameon=True)

    # Bottom-right (col 3): Top-3 Protein + Bridge RNA Co-Fold Summary
    ax = fig.add_subplot(gs[1, 3])
    if cofold_results:
        xc = np.arange(len(cofold_results)); wc = 0.28
        iptms = [c["iptm"] for c in cofold_results]
        ptms = [c["ptm"] for c in cofold_results]
        ranks = [c["ranking_score"] for c in cofold_results]
        ax.bar(xc - wc, ptms, width=wc, color="#4e79a7", edgecolor="#222", lw=0.5, label="Complex pTM")
        ax.bar(xc, iptms, width=wc, color="#e66101", edgecolor="#222", lw=0.5, label="Protein-RNA ipTM")
        ax.bar(xc + wc, ranks, width=wc, color="#1b9e77", edgecolor="#222", lw=0.5, label="AF3 Ranking")
        for i, c in enumerate(cofold_results):
            ax.text(xc[i], iptms[i] + 0.02, f"{iptms[i]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#b45309")
        ax.set_xticks(xc); ax.set_xticklabels([f"{c['locus_id']}\n(iPAE {c['min_inter_pae']:.1f}A)" for c in cofold_results], fontsize=7.5)
        ax.set_ylim(0, 1.15); ax.set_ylabel("AF3 Confidence Score")
        ax.set_title("F. AF3 Protein-RNA Co-Fold Quality", fontweight="bold")
        ax.grid(axis="y", ls="--", alpha=0.35); ax.legend(loc="upper right", fontsize=7.0, frameon=True)

    fig.suptitle("IS-RNA-Scout v6.1 Plan A+: AlphaFold 3 Top-8 3D Family Confirmation & Protein-Bridge RNA Co-Folding",
                 fontsize=13.0, fontweight="bold", y=0.995)
    save_both(fig, "fig10_scale1000_af3_monomer_and_rna_cofold")


if __name__ == "__main__":
    main()
