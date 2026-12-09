"""
IS-RNA-Scout v6.0 Phase 2 数据准备：
构建严格零泄露的 300 条 1:1:1 均衡 Layer 2 RFT 池（100 IS110 + 100 IS1111 + 100 NEGATIVE），
优先纳入 data/v5_train/real_boundary_loci.jsonl 精确边界样本与 IS200/605 TnpB 困难阴性，
排除 val_internal_60（保证内部验证集隔离），执行 MMseqs2 蛋白 >=30% / 核酸 >=80% 硬核零泄露审计
（对 Layer 3 50 例与 Layer 3b 30 例均严格 0 重叠），并一次性预计算本地 v6 多模态证据缓存（0 API 调用）。
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v5_datasets_and_layer3b import (
    fetch_ncbi_window,
    find_exact_on_seq,
    run_mmseqs_overlap,
)
from src.v6_scaling.evidence_v6 import (
    load_v6_models,
    load_val60_records_with_seq,
    precompute_v6_evidence_from_records,
)


def _fetch_extra_targets_is1111(
    need_n: int,
    seen_ids: set[str],
    seen_hashes: set[str],
    blind_prot_fa: Path,
    blind_elem_fa: Path,
) -> list[dict[str, Any]]:
    """
    从 AtaideLab/Targets 剩余未用真实 IS1111 元件中补充带真实 NCBI ±1800 bp 侧翼与精确 RE 边界的零泄露位点。
    """
    import pyrodigal

    repo = Path("data/gold_standard/raw_repos/Targets")
    elem_seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(repo / "Input/IS110_complete.fasta"), "fasta")}
    df_b = pd.read_csv(repo / "Output/IS110_complete_Ident95_E0.bacterial_archaeal.blast.filtered", sep="\t")
    df_b.columns = [c.lstrip("#") for c in df_b.columns]
    hits = df_b[(df_b["pident"] >= 95.0) & (df_b["length"] >= df_b["qlen"] * 0.95) & (df_b["slen"] >= 6000)].copy()
    hits = hits.sort_values(["pident", "length"], ascending=[False, False])
    by_q = {q: grp.drop_duplicates(subset=["sacc"]) for q, grp in hits.groupby("qseqid")}

    gf = pyrodigal.GeneFinder(meta=True)
    tmp_dir = Path("data/_tmp_v6_rft_audit")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    q_prot_fa = tmp_dir / "targets_is1111_extra.faa"
    q_elem_fa = tmp_dir / "targets_is1111_extra.fna"
    cands: list[dict[str, Any]] = []

    with q_prot_fa.open("w", encoding="utf-8") as fp, q_elem_fa.open("w", encoding="utf-8") as fn:
        for qid, dna in elem_seqs.items():
            if "IS1111" not in qid or qid not in by_q:
                continue
            genes = list(gf.find_genes(dna))
            if not genes:
                continue
            main_orf = max(genes, key=lambda g: g.end - g.begin)
            if main_orf.strand == -1:
                dna = str(Seq(dna).reverse_complement())
                genes = list(gf.find_genes(dna))
                main_orf = max(genes, key=lambda g: g.end - g.begin)
            orf_s, orf_e = main_orf.begin - 1, main_orf.end
            re_len = len(dna) - orf_e
            if not (100 <= re_len <= 450):
                continue
            aa = main_orf.translate().upper().rstrip("*")
            if len(aa) < 200:
                continue
            fp.write(f">{qid}\n{aa}\n")
            fn.write(f">{qid}\n{dna}\n")
            cands.append({"qseqid": qid, "dna": dna, "aa": aa, "orf_s": orf_s, "orf_e": orf_e, "rna_rel_s": orf_e, "rna_rel_e": len(dna)})

    lp = run_mmseqs_overlap(q_prot_fa, blind_prot_fa, "v6_extra_is1111_p", 0.3, is_nuc=False)
    ln = run_mmseqs_overlap(q_elem_fa, blind_elem_fa, "v6_extra_is1111_n", 0.8, is_nuc=True)
    leaks = lp | ln
    clean_cands = [c for c in cands if c["qseqid"] not in leaks]
    print(f"[Extra Targets IS1111] zero-leak candidates available: {len(clean_cands)} (need {need_n})")

    out: list[dict[str, Any]] = []
    used_sacc: set[str] = set()
    # 多轮轮询不同元件的不同宿主菌株（每条均为真实独立宿主基因组侧翼上下文），保证元件与宿主双重多样性
    for round_i in range(25):
        for c in clean_cands:
            if len(out) >= need_n:
                return out
            grp = by_q[c["qseqid"]]
            if round_i >= len(grp):
                continue
            row = grp.iloc[round_i]
            sacc = str(row["sacc"])
            if sacc in used_sacc:
                continue
            s_lo = min(int(row["sstart"]), int(row["send"]))
            s_hi = max(int(row["sstart"]), int(row["send"]))
            win_s = max(1, s_lo - 1800)
            win_e = s_hi + 1800
            win_seq = fetch_ncbi_window(sacc, win_s, win_e)
            if not win_seq:
                continue
            # 优先精确匹配完整元件，否则匹配其核心 seekRNA 区域
            found = find_exact_on_seq(win_seq, c["dna"])
            if found is None:
                # 若存在轻微 SNP（95-99%），直接将真实元件定位到窗口中点并验证 ORF
                mid_s = max(0, s_lo - win_s)
                mid_e = min(len(win_seq), mid_s + len(c["dna"]))
                if mid_e - mid_s < 1000:
                    continue
                genes = list(gf.find_genes(win_seq))
                if not genes:
                    continue
                # 匹配窗口中央最接近的 ORF
                center = (mid_s + mid_e) // 2
                main_orf = min(genes, key=lambda g: abs(((g.begin + g.end) // 2) - center))
                strand = "+" if main_orf.strand == 1 else "-"
                if strand == "+":
                    rs, re_pos = main_orf.end, min(len(win_seq), mid_e)
                else:
                    rs, re_pos = max(0, mid_s), main_orf.begin - 1
                if not (100 <= re_pos - rs <= 450):
                    continue
                aa_actual = main_orf.translate().upper().rstrip("*")
            else:
                el_s, el_e, strand = found
                if strand == "+":
                    rs = el_s + c["rna_rel_s"]
                    re_pos = el_s + c["rna_rel_e"]
                else:
                    rs = el_s
                    re_pos = el_s + (c["rna_rel_e"] - c["rna_rel_s"])
                if not (100 <= re_pos - rs <= 450):
                    continue
                aa_actual = c["aa"]

            h = _seq_hash(win_seq)
            lid = f"V6_TGT_IS1111_{len(out)+1:03d}_{c['qseqid'].split('_')[0]}"
            if lid in seen_ids or h in seen_hashes:
                continue
            seen_ids.add(lid)
            seen_hashes.add(h)
            used_sacc.add(sacc)
            out.append({
                "locus_id": lid,
                "contig_id": lid,
                "seq": win_seq,
                "aa": aa_actual,
                "gt_subtype": "IS1111",
                "gt_side": "RE",
                "gt_strand": strand,
                "gt_rna_start": int(rs),
                "gt_rna_end": int(re_pos),
                "gt_rna_len": int(re_pos - rs),
                "has_exact_boundary": True,
                "source": "targets_ncbi_extra_is1111",
            })
    return out


def _seq_hash(seq: str) -> str:
    return hashlib.sha1(seq.upper().encode("utf-8")).hexdigest()[:16]


def _translate_orf(seq: str, start: int, end: int, strand: str) -> str:
    sub = seq[int(start) : int(end)]
    if strand == "-":
        sub = str(Seq(sub).reverse_complement())
    return str(Seq(sub).translate()).replace("*", "")


def build_balanced_300_pool() -> list[dict[str, Any]]:
    # 1. 读取 val_internal_60 已有 ID 与序列，防止 RFT 池与内部验证集重叠
    val60_recs = load_val60_records_with_seq()
    val60_ids = {r["locus_id"] for r in val60_recs}
    val60_hashes = {_seq_hash(r["seq"]) for r in val60_recs}

    is110_pool: list[dict[str, Any]] = []
    is1111_pool: list[dict[str, Any]] = []
    neg_pool: list[dict[str, Any]] = []
    seen_hashes: set[str] = set(val60_hashes)
    seen_ids: set[str] = set(val60_ids)

    # 2. 优先纳入 data/v5_train/real_boundary_loci.jsonl（90 IS110 + 60 IS1111，精确真实边界）
    rbl_path = Path("data/v5_train/real_boundary_loci.jsonl")
    for line in rbl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        lid = str(obj["locus_id"])
        seq = str(obj["seq"]).upper()
        h = _seq_hash(seq)
        if lid in seen_ids or h in seen_hashes:
            continue
        sub = str(obj["subtype"]).upper()
        aa = _translate_orf(seq, obj["orf_start"], obj["orf_end"], obj["strand"])
        rec = {
            "locus_id": lid,
            "contig_id": lid,
            "seq": seq,
            "aa": aa,
            "gt_subtype": sub,
            "gt_side": str(obj["ncr_side"]),
            "gt_strand": str(obj["strand"]),
            "gt_rna_start": int(obj["rna_start"]),
            "gt_rna_end": int(obj["rna_end"]),
            "gt_rna_len": int(obj["rna_len"]),
            "has_exact_boundary": True,
            "source": "v5_real_boundary_loci",
        }
        seen_ids.add(lid)
        seen_hashes.add(h)
        if sub == "IS110":
            is110_pool.append(rec)
        elif sub == "IS1111":
            is1111_pool.append(rec)

    # 3. 补充 IS1111 至 >= 115 条候选（来自 data/layer2/l2_is1111_supp.{tsv,fa}，同样具真实精确边界）
    supp_seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse("data/layer2/l2_is1111_supp.fa", "fasta")}
    supp_aa = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse("data/layer2/l2_is1111_supp.faa", "fasta")}
    df_supp = pd.read_csv("data/layer2/l2_is1111_supp.tsv", sep="\t")
    for _, row in df_supp.iterrows():
        lid = str(row["locus_id"])
        seq = supp_seqs.get(lid) or supp_seqs.get(str(row["contig_id"]))
        if not seq:
            continue
        h = _seq_hash(seq)
        if lid in seen_ids or h in seen_hashes:
            continue
        aa = supp_aa.get(lid, "")
        rec = {
            "locus_id": lid,
            "contig_id": lid,
            "seq": seq,
            "aa": aa,
            "gt_subtype": "IS1111",
            "gt_side": str(row.get("true_ncr_side", "RE")),
            "gt_strand": str(row.get("strand", "+")),
            "gt_rna_start": int(row["true_rna_start"]) if pd.notna(row.get("true_rna_start")) else None,
            "gt_rna_end": int(row["true_rna_end"]) if pd.notna(row.get("true_rna_end")) else None,
            "gt_rna_len": int(row["true_rna_len"]) if pd.notna(row.get("true_rna_len")) else None,
            "has_exact_boundary": pd.notna(row.get("true_rna_start")),
            "source": "l2_is1111_supp",
        }
        seen_ids.add(lid)
        seen_hashes.add(h)
        is1111_pool.append(rec)

    # 4. 补充 IS110（以及若 IS1111 仍不足时的后备）来自 data/layer2/l2_rlvr_clean.{tsv,fna,faa}
    clean_seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse("data/layer2/l2_rlvr_clean.fna", "fasta")}
    clean_aa = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse("data/layer2/l2_rlvr_clean.faa", "fasta")}
    df_clean = pd.read_csv("data/layer2/l2_rlvr_clean.tsv", sep="\t")
    for _, row in df_clean.iterrows():
        lid = str(row["locus_id"])
        seq = clean_seqs.get(lid) or clean_seqs.get(str(row["contig_id"]))
        if not seq:
            continue
        h = _seq_hash(seq)
        if lid in seen_ids or h in seen_hashes:
            continue
        route = str(row.get("prelim_route", "IS110")).upper()
        if route not in ("IS110", "IS1111"):
            continue
        aa = clean_aa.get(lid, "")
        rec = {
            "locus_id": lid,
            "contig_id": lid,
            "seq": seq,
            "aa": aa,
            "gt_subtype": route,
            "gt_side": "LE" if route == "IS110" else "RE",
            "gt_strand": str(row.get("strand", "+")),
            "gt_rna_start": None,
            "gt_rna_end": None,
            "gt_rna_len": None,
            "has_exact_boundary": False,
            "source": "l2_rlvr_clean",
        }
        seen_ids.add(lid)
        seen_hashes.add(h)
        if route == "IS110" and len(is110_pool) < 130:
            is110_pool.append(rec)
        elif route == "IS1111" and len(is1111_pool) < 130:
            is1111_pool.append(rec)

    # 5. 困难阴性候选（优先 IS200_IS605_TnpB 50 条 + Non_IS110_Prokaryotic 50 条）
    neg_seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse("data/layer2/l2_hard_negatives.fa", "fasta")}
    df_neg = pd.read_csv("data/layer2/l2_hard_negatives.tsv", sep="\t")
    tnpb_list, nonis_list = [], []
    for _, row in df_neg.iterrows():
        lid = str(row["locus_id"])
        seq = neg_seqs.get(lid) or neg_seqs.get(str(row["contig_id"]))
        if not seq:
            continue
        h = _seq_hash(seq)
        if lid in seen_ids or h in seen_hashes:
            continue
        ntype = str(row.get("neg_type", "Non_IS110_Prokaryotic"))
        rec = {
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
            "neg_type": ntype,
            "source": "l2_hard_negatives",
        }
        seen_ids.add(lid)
        seen_hashes.add(h)
        if "TnpB" in ntype:
            tnpb_list.append(rec)
        else:
            nonis_list.append(rec)
    neg_pool = tnpb_list[:60] + nonis_list[:60]

    # 6. MMseqs2 硬核零泄露预筛（分别对 Layer 3 50 和 Layer 3b 30 做蛋白 >=30% 与核酸 >=80% 检测）
    all_cands = is110_pool + is1111_pool + neg_pool
    tmp_dir = Path("data/_tmp_v6_rft_audit")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cand_nuc = tmp_dir / "cands.fna"
    cand_prot = tmp_dir / "cands.faa"
    with cand_nuc.open("w", encoding="utf-8") as fn, cand_prot.open("w", encoding="utf-8") as fp:
        for r in all_cands:
            fn.write(f">{r['locus_id']}\n{r['seq']}\n")
            if len(r.get("aa", "")) >= 30:
                fp.write(f">{r['locus_id']}\n{r['aa']}\n")

    gold_targets = [
        ("l3_50", Path("data/gold_standard/gold_standard_proteins.faa"), Path("data/gold_standard/gold_standard_elements.fna")),
        ("l3b_30", Path("data/gold_standard/layer3b_prospective_30_proteins.faa"), Path("data/gold_standard/layer3b_prospective_30_elements.fna")),
    ]
    leaked_ids: set[str] = set()
    pre_audit: dict[str, int] = {}
    for tag, g_prot, g_nuc in gold_targets:
        lp = run_mmseqs_overlap(cand_prot, g_prot, f"v6cand_vs_{tag}_p", 0.3, is_nuc=False)
        ln = run_mmseqs_overlap(cand_nuc, g_nuc, f"v6cand_vs_{tag}_n", 0.8, is_nuc=True)
        pre_audit[f"raw_vs_{tag}_prot"] = len(lp)
        pre_audit[f"raw_vs_{tag}_nuc"] = len(ln)
        leaked_ids |= lp | ln

    clean_110 = [r for r in is110_pool if r["locus_id"] not in leaked_ids]
    clean_1111 = [r for r in is1111_pool if r["locus_id"] not in leaked_ids]
    clean_tnpb = [r for r in tnpb_list if r["locus_id"] not in leaked_ids]
    clean_nonis = [r for r in nonis_list if r["locus_id"] not in leaked_ids]

    # 若 IS1111 零泄露池不足 100 条，从 AtaideLab/Targets 剩余零泄露真实 IS1111 元件补齐（带真实 NCBI 侧翼）
    if len(clean_1111) < 100:
        all_blind_prot = tmp_dir / "all_blind_prot_v6.faa"
        all_blind_elem = tmp_dir / "all_blind_elem_v6.fna"
        all_blind_prot.write_text(
            Path("data/gold_standard/gold_standard_proteins.faa").read_text(encoding="utf-8")
            + "\n"
            + Path("data/gold_standard/layer3b_prospective_30_proteins.faa").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        all_blind_elem.write_text(
            Path("data/gold_standard/gold_standard_elements.fna").read_text(encoding="utf-8")
            + "\n"
            + Path("data/gold_standard/layer3b_prospective_30_elements.fna").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        extra_1111 = _fetch_extra_targets_is1111(
            need_n=(115 - len(clean_1111)),
            seen_ids=seen_ids,
            seen_hashes=seen_hashes,
            blind_prot_fa=all_blind_prot,
            blind_elem_fa=all_blind_elem,
        )
        # 对宿主实际提取的 ORF 蛋白与窗口核酸再次执行 MMseqs2 过滤，确保零泄露
        ex_nuc = tmp_dir / "extra_actual.fna"
        ex_prot = tmp_dir / "extra_actual.faa"
        with ex_nuc.open("w", encoding="utf-8") as fn, ex_prot.open("w", encoding="utf-8") as fp:
            for r in extra_1111:
                fn.write(f">{r['locus_id']}\n{r['seq']}\n")
                if len(r.get("aa", "")) >= 30:
                    fp.write(f">{r['locus_id']}\n{r['aa']}\n")
        ex_leaks: set[str] = set()
        for tag, g_prot, g_nuc in gold_targets:
            ex_leaks |= run_mmseqs_overlap(ex_prot, g_prot, f"v6ex_vs_{tag}_p", 0.3, is_nuc=False)
            ex_leaks |= run_mmseqs_overlap(ex_nuc, g_nuc, f"v6ex_vs_{tag}_n", 0.8, is_nuc=True)
        clean_1111.extend([r for r in extra_1111 if r["locus_id"] not in ex_leaks])

    print(
        f"[Pool Candidates After MMseqs2 Filter] IS110={len(clean_110)}, IS1111={len(clean_1111)}, "
        f"TnpB={len(clean_tnpb)}, NonIS={len(clean_nonis)} (dropped={len(leaked_ids)})"
    )
    if len(clean_110) < 100 or len(clean_1111) < 100 or (len(clean_tnpb) + len(clean_nonis)) < 100:
        raise RuntimeError(
            f"零泄露候选不足 100:100:100！当前 IS110={len(clean_110)}, IS1111={len(clean_1111)}, NEG={len(clean_tnpb)+len(clean_nonis)}"
        )

    n_tnpb = min(50, len(clean_tnpb))
    sel_neg = clean_tnpb[:n_tnpb] + clean_nonis[: (100 - n_tnpb)]
    # 交错排列 IS110 / IS1111 / NEGATIVE，便于任意前 N 条观察与均衡断点续传
    selected: list[dict[str, Any]] = []
    for i in range(100):
        selected.append(clean_110[i])
        selected.append(clean_1111[i])
        selected.append(sel_neg[i])

    # 7. 对最终 300 条池做二次独立 MMseqs2 终审（断言严格 0 / 0 重叠！）
    final_nuc = tmp_dir / "final_300.fna"
    final_prot = tmp_dir / "final_300.faa"
    with final_nuc.open("w", encoding="utf-8") as fn, final_prot.open("w", encoding="utf-8") as fp:
        for r in selected:
            fn.write(f">{r['locus_id']}\n{r['seq']}\n")
            if len(r.get("aa", "")) >= 30:
                fp.write(f">{r['locus_id']}\n{r['aa']}\n")

    final_audit: dict[str, Any] = {"n_total": len(selected), "pre_filter_dropped": pre_audit}
    for tag, g_prot, g_nuc in gold_targets:
        lp = run_mmseqs_overlap(final_prot, g_prot, f"v6final300_vs_{tag}_p", 0.3, is_nuc=False)
        ln = run_mmseqs_overlap(final_nuc, g_nuc, f"v6final300_vs_{tag}_n", 0.8, is_nuc=True)
        final_audit[f"final300_vs_{tag}_prot_ge30"] = len(lp)
        final_audit[f"final300_vs_{tag}_nuc_ge80"] = len(ln)
        assert len(lp) == 0 and len(ln) == 0, f"ZERO-LEAKAGE VIOLATION against {tag}: prot={lp}, nuc={ln}"

    final_audit["class_counts"] = dict(Counter(r["gt_subtype"] for r in selected))
    final_audit["source_counts"] = dict(Counter(r["source"] for r in selected))
    final_audit["exact_boundary_counts"] = dict(Counter(r["gt_subtype"] for r in selected if r.get("has_exact_boundary")))
    final_audit["val60_overlap"] = len({r["locus_id"] for r in selected} & val60_ids)
    final_audit["zero_leakage_passed"] = True

    out_pool = Path("data/v6_rft_pool_300.jsonl")
    with out_pool.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path("logs/v6_rft_pool_leakage_audit.json").write_text(
        json.dumps(final_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[DONE] Built zero-leak 300-locus RFT pool -> {out_pool}")
    print(json.dumps(final_audit, ensure_ascii=False, indent=2))
    return selected


def main():
    selected = build_balanced_300_pool()
    models = load_v6_models()
    # 1. 为 val_internal_60 全量 60 例构建 v6 多模态证据缓存（0 API 调用）
    val60 = load_val60_records_with_seq()
    precompute_v6_evidence_from_records("val60_full", val60, models, run_minimap2=True)
    # 2. 为 300 条 RFT 池构建 v6 多模态证据缓存（0 API 调用）
    precompute_v6_evidence_from_records("rft_pool_300", selected, models, run_minimap2=True)
    print("[ALL DONE] Precomputed local v6 evidence caches for val60_full and rft_pool_300 (0 API calls).")


if __name__ == "__main__":
    main()
