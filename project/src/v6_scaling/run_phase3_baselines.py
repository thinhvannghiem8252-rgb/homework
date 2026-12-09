"""
IS-RNA-Scout v6.1 Phase 3 — Task 1: 传统生信基线对照（Baseline 0）
在严格冻结的 Layer 3（50 例）和 Layer 3b（30 例）上同口径评测：
1. BLASTP-equiv (MMseqs2 Smith-Waterman, -s 7.5 --alignment-mode 3)：
   仅使用零泄露 Layer 1 训练集（data/splits/train_30.csv，1,156 条蛋白；并审计/排除与测试集蛋白>=30%重叠者以防泄露）
   建库，以 E-value <= 1e-5 最高比特分最近邻标签预测（无命中判 NEGATIVE）；
2. HMMER-only (PF01548 DEDD_Tnp_IS110 / PF02371 Transposase_20)：
   基于 v5/v6 已预计算的 pyhmmer 实测结果，按经典 Pfam 规则（无命中 -> NEGATIVE；命中 PF01548/PF02371 依据
   最高 bit-score / E-value 规则路由，并对比纯 Pfam 无法区分 IS110 vs IS1111 的真实局限性）。
输出统一采用 scripts/eval_metrics_v5.py 95% Bootstrap CI 口径（边界 IoU 记为 N/A）。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_metrics_v5 import bootstrap_ci
from sklearn.metrics import f1_score


def compute_cls_metrics(df_gold: pd.DataFrame, preds: list[str]) -> dict[str, Any]:
    y_true = [str(r["subtype"]).upper() if bool(r["is_valid_is"]) else "NEGATIVE" for _, r in df_gold.iterrows()]
    y_pred = [str(p).upper() for p in preds]
    classes = ["IS110", "IS1111", "NEGATIVE"]
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    per_cls = {c: round(float(f1_score([1 if y == c else 0 for y in y_true], [1 if y == c else 0 for y in y_pred], zero_division=0)), 4) for c in classes}

    # Bootstrap 95% CI on Macro-F1 (seed=42, B=2000，与 eval_metrics_v5 同口径)
    rng = np.random.default_rng(42)
    n = len(y_true)
    boot_f1 = []
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        yt_b = [y_true[i] for i in idx]
        yp_b = [y_pred[i] for i in idx]
        boot_f1.append(float(f1_score(yt_b, yp_b, labels=classes, average="macro", zero_division=0)))
    ci_lo, ci_hi = float(np.percentile(boot_f1, 2.5)), float(np.percentile(boot_f1, 97.5))

    neg_idx = [i for i, y in enumerate(y_true) if y == "NEGATIVE"]
    fp_count = sum(1 for i in neg_idx if y_pred[i] != "NEGATIVE")
    fpr = fp_count / max(len(neg_idx), 1)

    tnpb_idx = [
        i for i, (_, r) in enumerate(df_gold.iterrows())
        if (not bool(r["is_valid_is"])) and ("TnpB" in str(r["locus_id"]) or "IS200" in str(r.get("neg_category", "")) or "IS200" in str(r["locus_id"]))
    ]
    tnpb_blocked = sum(1 for i in tnpb_idx if y_pred[i] == "NEGATIVE")

    return {
        "n_total": n,
        "macro_f1_3class": round(macro_f1, 4),
        "macro_f1_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "per_class_f1": per_cls,
        "hard_neg_fpr": round(fpr, 4),
        "hard_neg_fp_count": int(fp_count),
        "is200_tnpb_blocked": f"{tnpb_blocked}/{len(tnpb_idx)}",
        "is200_tnpb_intercept_rate": round(tnpb_blocked / max(len(tnpb_idx), 1), 4),
        "mean_iou": None,
        "boundary_note": "N/A (protein-only baseline cannot localize ncRNA boundaries)",
    }


def extract_query_proteins(tsv_path: Path, fa_path: Path, ev_cache: dict[str, Any], out_faa: Path) -> dict[str, str]:
    """为所有测试位点（含阴性）提取最长 ORF 蛋白用于 BLASTP / MMseqs2-SW 检索。"""
    import pyrodigal

    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(fa_path), "fasta")}
    df = pd.read_csv(tsv_path, sep="\t")
    gf = pyrodigal.GeneFinder(meta=True)
    prots: dict[str, str] = {}
    with out_faa.open("w", encoding="utf-8") as fh:
        for _, row in df.iterrows():
            lid = str(row["locus_id"])
            cid = str(row["contig_id"])
            seq = seqs[cid]
            item = ev_cache[lid]
            best_orf = item["step1"].get("best_orf")
            aa = ""
            if best_orf:
                sub = seq[int(best_orf["start"]) : int(best_orf["end"])]
                if best_orf["strand"] == "-":
                    sub = str(Seq(sub).reverse_complement())
                aa = str(Seq(sub).translate()).replace("*", "")
            else:
                genes = list(gf.find_genes(seq))
                if genes:
                    g = max(genes, key=lambda x: x.end - x.begin)
                    aa = g.translate().upper().replace("*", "")
            prots[lid] = aa
            if len(aa) >= 30:
                fh.write(f">{lid}\n{aa}\n")
    return prots


def run_mmseqs_sw_blastp(query_faa: Path, db_faa: Path, label_map: dict[str, str], tmp_dir: Path, tag: str) -> dict[str, dict[str, Any]]:
    """使用 MMseqs2 高灵敏度 Smith-Waterman (-s 7.5 --alignment-mode 3, BLASTP 等效) 执行蛋白检索。"""
    out_m8 = tmp_dir / f"{tag}.m8"
    sub = tmp_dir / f"sub_{tag}"
    shutil.rmtree(sub, ignore_errors=True)
    cmd = [
        "mmseqs", "easy-search",
        str(query_faa), str(db_faa), str(out_m8), str(sub),
        "-s", "7.5", "--alignment-mode", "3", "-e", "1e-5",
        "--format-output", "query,target,pident,alnlen,evalue,bits",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    best_hits: dict[str, dict[str, Any]] = {}
    if out_m8.exists():
        for line in out_m8.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q, t, pident, alnlen, ev, bits = line.split("\t")
            bits_f = float(bits)
            if q not in best_hits or bits_f > best_hits[q]["bits"]:
                raw_lbl = label_map.get(t, "NEGATIVE")
                mapped = "NEGATIVE" if raw_lbl == "OTHER_OR_NEG" else raw_lbl
                best_hits[q] = {
                    "target": t,
                    "pident": float(pident),
                    "alnlen": int(alnlen),
                    "evalue": float(ev),
                    "bits": bits_f,
                    "pred": mapped,
                }
    shutil.rmtree(sub, ignore_errors=True)
    return best_hits


def eval_hmmer_only(df_gold: pd.DataFrame, ev_cache: dict[str, Any]) -> dict[str, Any]:
    """
    HMMER-only (PF01548 / PF02371) 传统基线：
    - 无 Pfam 命中 -> NEGATIVE；
    - 命中 PF01548 / PF02371 时，按传统单域启发式区分：
      1) 若主命中为 PF01548 (DEDD_Tnp_IS110) 且无更强 PF02371 -> IS110；
      2) 若 PF02371 (Transposase_20) 得分显著高于 PF01548 -> IS1111；
      （同时统计将全部 PF01548/PF02371 命中统一归为 IS110 时的经典无亚型区分上限）
    """
    preds_heuristic = []
    preds_all_is110 = []
    for _, row in df_gold.iterrows():
        lid = str(row["locus_id"])
        hits = ev_cache[lid]["step1"].get("top_hmm_hits") or []
        if not hits:
            preds_heuristic.append("NEGATIVE")
            preds_all_is110.append("NEGATIVE")
            continue
        preds_all_is110.append("IS110")
        by_name = {h.get("hmm_name", ""): float(h.get("score", 0.0) or 0.0) for h in hits}
        s_dedd = by_name.get("DEDD_Tnp_IS110", 0.0)
        s_t20 = by_name.get("Transposase_20", 0.0)
        if s_t20 > s_dedd:
            preds_heuristic.append("IS1111")
        else:
            preds_heuristic.append("IS110")

    res = compute_cls_metrics(df_gold, preds_heuristic)
    res["hmmer_no_subtype_collapse_macro_f1"] = compute_cls_metrics(df_gold, preds_all_is110)["macro_f1_3class"]
    return res


def main():
    tmp_dir = Path("data/_tmp_phase3_baselines")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. 构建零泄露 BLASTP/MMseqs2-SW 参考蛋白库（来自 Layer 1 train_30.csv，1,156 条蛋白；剔除任何与 L3/L3b 蛋白 >=30% 重叠者）
    df_l1 = pd.read_csv("data/splits/train_30.csv")
    raw_db_faa = tmp_dir / "l1_train_raw.faa"
    label_map: dict[str, str] = {}
    with raw_db_faa.open("w", encoding="utf-8") as fh:
        for i, row in df_l1.iterrows():
            pid = f"L1_{i}_{row['protein_id']}"
            seq = str(row["sequence"]).strip().upper()
            if len(seq) >= 30:
                fh.write(f">{pid}\n{seq}\n")
                label_map[pid] = str(row["label"]).upper()

    # 检查并排除与 Layer 3 / Layer 3b 蛋白 >=30% 重叠的库蛋白（确保严格零泄露）
    all_gold_prot = tmp_dir / "all_gold_prot.faa"
    all_gold_prot.write_text(
        Path("data/gold_standard/gold_standard_proteins.faa").read_text(encoding="utf-8")
        + "\n"
        + Path("data/gold_standard/layer3b_prospective_30_proteins.faa").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    from scripts.build_v5_datasets_and_layer3b import run_mmseqs_overlap

    leaked_db_ids = run_mmseqs_overlap(raw_db_faa, all_gold_prot, "p3_l1db_vs_gold", 0.3, is_nuc=False)
    clean_db_faa = tmp_dir / "l1_train_zeroleak.faa"
    n_kept = 0
    with clean_db_faa.open("w", encoding="utf-8") as fh:
        for rec in SeqIO.parse(str(raw_db_faa), "fasta"):
            if rec.id not in leaked_db_ids:
                fh.write(f">{rec.id}\n{str(rec.seq)}\n")
                n_kept += 1
    print(f"[Zero-Leak BLASTP DB] raw={len(label_map)}, dropped_overlap_ge30={len(leaked_db_ids)}, clean_db={n_kept}")

    results: dict[str, Any] = {
        "blastp_engine": "MMseqs2 Smith-Waterman (-s 7.5 --alignment-mode 3, E<=1e-5, BLASTP-equivalent)",
        "blastp_db_raw": len(label_map),
        "blastp_db_dropped_overlap_ge30": len(leaked_db_ids),
        "blastp_db_clean": n_kept,
    }

    for ds_tag, tsv_p, fa_p, ev_p in [
        ("layer3_50", Path("data/gold_standard/gold_standard_50.tsv"), Path("data/gold_standard/gold_standard_50.fa"), Path("results/v6_cache/v6_evidence_layer3_50.json")),
        ("layer3b_30", Path("data/gold_standard/layer3b_prospective_30.tsv"), Path("data/gold_standard/layer3b_prospective_30.fa"), Path("results/v6_cache/v6_evidence_layer3b_30.json")),
    ]:
        df = pd.read_csv(tsv_p, sep="\t")
        ev_cache = json.loads(ev_p.read_text(encoding="utf-8"))
        q_faa = tmp_dir / f"query_{ds_tag}.faa"
        extract_query_proteins(tsv_p, fa_p, ev_cache, q_faa)

        # (A) Zero-Leak BLASTP-equiv
        hits = run_mmseqs_sw_blastp(q_faa, clean_db_faa, label_map, tmp_dir, f"blastp_{ds_tag}")
        preds_blast = [hits[str(r["locus_id"])]["pred"] if str(r["locus_id"]) in hits else "NEGATIVE" for _, r in df.iterrows()]
        m_blast = compute_cls_metrics(df, preds_blast)
        m_blast["hit_rate_on_positives"] = round(
            sum(1 for _, r in df.iterrows() if bool(r["is_valid_is"]) and str(r["locus_id"]) in hits)
            / max(sum(1 for _, r in df.iterrows() if bool(r["is_valid_is"])), 1),
            4,
        )

        # (B) HMMER-only (PF01548 / PF02371)
        m_hmmer = eval_hmmer_only(df, ev_cache)

        results[ds_tag] = {
            "blastp_zeroleak": m_blast,
            "hmmer_only_pfam": m_hmmer,
        }
        print(f"\n=== {ds_tag} Traditional Bioinfo Baselines ===")
        print("  BLASTP-equiv:", json.dumps(m_blast, ensure_ascii=False))
        print("  HMMER-only  :", json.dumps(m_hmmer, ensure_ascii=False))

    out_p = Path("results/v6_1_phase3_traditional_baselines.json")
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved traditional baselines -> {out_p}")


if __name__ == "__main__":
    main()
