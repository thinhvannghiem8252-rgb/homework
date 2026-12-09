"""Screen the 89 strict (FAKE<0.50, 4-gate active) BLASTP-missed (<30% ISfinder) candidates for full-length Dual-Pfam AF3 targets."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools.tpn_mechanistic_scorer import build_donor_junction_dna
from src.v6_scaling.run_phase3_discovery_187 import build_isfinder_ref_db, run_batch_isfinder_blastp
from src.v6_scaling.run_phase3_polish_and_stats import (
    _kmer_jaccard,
    compute_tpn_zscore,
    fetch_assembly_organisms,
)

df_raw = pd.read_csv(ROOT / "data/layer2/l2_candidates_raw.tsv", sep="\t")
seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(ROOT / "data/layer2/l2_candidates_raw.fna", "fasta")}
aas = {rec.id: str(rec.seq).upper().replace("*", "") for rec in SeqIO.parse(ROOT / "data/layer2/l2_candidates_raw.faa", "fasta")}
row_by_id = {str(r["locus_id"]): r for r in df_raw.to_dict(orient="records")}

ev = json.loads((ROOT / "results/v6_cache/v6_evidence_ncbi187_794.json").read_text(encoding="utf-8"))
loc_map = {
    str(obj["locus_id"]): obj
    for obj in (json.loads(l) for l in (ROOT / "results/v6_1_discovery_187_local.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
}
cld_map = {
    str(obj["locus_id"]): obj
    for obj in (json.loads(l) for l in (ROOT / "results/v6_1_discovery_187_cloud_bon3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
}

tmp_dir = ROOT / "data/_tmp_phase3_polish"
tmp_dir.mkdir(parents=True, exist_ok=True)
isf_faa = tmp_dir / "isfinder_ref.faa"
build_isfinder_ref_db(isf_faa)
isf_hits = run_batch_isfinder_blastp(ROOT / "data/layer2/l2_candidates_raw.faa", isf_faa, tmp_dir)

rows = []
for lid in [str(x) for x in df_raw["locus_id"]]:
    rec = cld_map[lid] if lid in cld_map else loc_map[lid]
    parsed = rec.get("parsed") or {}
    passed_ver = bool(rec.get("passed"))
    route = str(parsed.get("assigned_route", "NEGATIVE")).upper() if isinstance(parsed, dict) else "NEGATIVE"
    is_pos = bool(parsed.get("is_valid_is")) and route in ("IS110", "IS1111")
    if not is_pos:
        continue

    s3 = rec.get("s3_summary") or {}
    cnn2d_p = s3.get("cnn2d_probs") or {}
    fake_p = float(cnn2d_p.get("FAKE_HAIRPIN", 1.0))
    sub_p = float(cnn2d_p.get("IS110_FOLD" if route == "IS110" else "IS1111_FOLD", 0.0))
    fold_ok = bool(s3.get("bridge_fold_valid"))
    fold_m = s3.get("bridge_fold_metrics") or {}
    tpn_m = s3.get("tpn_metrics") or {}
    tpn_bp = int(tpn_m.get("tpn_total", 0) or 0)
    tpn_ok = tpn_bp >= 7 or bool(tpn_m.get("half_match_detected"))

    if not (passed_ver and fold_ok and fake_p < 0.50 and tpn_ok):
        continue

    isf = isf_hits.get(lid)
    pident = float(isf["pident"]) if isf else 0.0
    if pident >= 30.0:
        continue

    s1 = ev[lid]["step1"]
    hits_s1 = s1.get("top_hmm_hits") or []
    pfams = sorted({str(h.get("hmm_name", "")) for h in hits_s1})
    has_dual_pfam = ("DEDD_Tnp_IS110" in pfams) and ("Transposase_20" in pfams)
    best_ev = min((float(h.get("evalue", 1.0)) for h in hits_s1), default=float(row_by_id[lid].get("evalue", 1.0)))
    cat_motifs = s1.get("catalytic_motifs") or {}
    best_orf = s1.get("best_orf") or {}
    aa_seq = aas.get(lid, "")
    if best_orf and best_orf.get("start") is not None and best_orf.get("end") is not None:
        sub_dna = seqs[lid][int(best_orf["start"]) : int(best_orf["end"])]
        if best_orf.get("strand") == "-":
            sub_dna = str(Seq(sub_dna).reverse_complement())
        aa_orf = str(Seq(sub_dna).translate()).replace("*", "")
        if len(aa_orf) > len(aa_seq):
            aa_seq = aa_orf

    rs, re_pos = parsed.get("rna_start"), parsed.get("rna_end")
    strand = parsed.get("strand", "+")
    rna_seq = ""
    if isinstance(rs, int) and isinstance(re_pos, int) and 0 <= rs < re_pos <= len(seqs[lid]):
        raw_sl = seqs[lid][rs:re_pos]
        rna_seq = (str(Seq(raw_sl).reverse_complement()) if strand == "-" else raw_sl).replace("T", "U")

    rows.append({
        "locus_id": lid,
        "assembly": str(row_by_id[lid]["assembly"]),
        "contig_id": str(row_by_id[lid]["contig_id"]),
        "pred_subtype": route,
        "ncr_side": str(parsed.get("ncr_side")),
        "strand": strand,
        "aa_len": len(aa_seq),
        "has_dual_pfam": has_dual_pfam,
        "pfam_domains": "+".join(pfams),
        "best_hmm_evalue": best_ev,
        "dedd_motif_present": bool(cat_motifs.get("dedd_motif_present", False)),
        "isfinder_pident": round(pident, 2),
        "isfinder_target": str(isf["target"]) if isf else "NO_HIT",
        "rna_start": int(rs or 0),
        "rna_end": int(re_pos or 0),
        "rna_len": len(rna_seq),
        "mfe_kcal_mol": round(float(fold_m.get("mfe_kcal_mol", 0.0)), 1),
        "cnn2d_fake_prob": round(fake_p, 4),
        "cnn2d_subtype_prob": round(sub_p, 4),
        "tpn_total": tpn_bp,
        "boundary_source": str(parsed.get("boundary_source", "")),
        "aa_seq": aa_seq,
        "rna_seq": rna_seq,
    })

df = pd.DataFrame(rows)
print(f"Total strict (FAKE<0.50, 4-gate) BLASTP-missed (<30%) candidates: {len(df)}")
print("  aa_len >= 280:", int((df["aa_len"] >= 280).sum()))
print("  has_dual_pfam:", int(df["has_dual_pfam"].sum()))
print("  aa_len >= 280 AND has_dual_pfam:", int(((df["aa_len"] >= 280) & df["has_dual_pfam"]).sum()))
print("  pident == 0 (pure NO_HIT) AND aa_len >= 280:", int(((df["isfinder_pident"] == 0.0) & (df["aa_len"] >= 280)).sum()))
print("  Subtype breakdown (aa_len >= 280):", df[df["aa_len"] >= 280]["pred_subtype"].value_counts().to_dict())

# 95% protein dedup among full-length (>=280 aa)
full = df[df["aa_len"] >= 280].copy()
# Sort with strong preference for low HMM e-value, DEDD motif, low FAKE prob, high TPN, compact canonical length 300-400aa
full["rank_score"] = (
    full["has_dual_pfam"].astype(int) * 4.0
    + full["dedd_motif_present"].astype(int) * 2.5
    + ((full["aa_len"] >= 300) & (full["aa_len"] <= 410)).astype(int) * 2.0
    + (full["best_hmm_evalue"] <= 1e-10).astype(int) * 3.0
    + (full["best_hmm_evalue"] <= 1e-5).astype(int) * 1.5
    + full["tpn_total"] * 0.25
    - full["cnn2d_fake_prob"] * 4.0
    - ((full["rna_len"] < 120) | (full["rna_len"] > 330)).astype(int) * 1.5
)
full = full.sort_values("rank_score", ascending=False)

deduped = []
for _, r in full.iterrows():
    if any(_kmer_jaccard(r["aa_seq"], prev["aa_seq"], k=8) >= 0.70 for prev in deduped):
        continue
    deduped.append(r.to_dict())

print(f"  Full-length (>=280 aa) unique after dedup: {len(deduped)}")
# Always include both IS1111 remote full-length candidates + top 13 IS110
is1111_d = [d for d in deduped if d["pred_subtype"] == "IS1111"]
is110_d = [d for d in deduped if d["pred_subtype"] != "IS1111"]
sel = is110_d[:13] + is1111_d[:2]
top = pd.DataFrame(sel)
orgs = fetch_assembly_organisms(top["assembly"].tolist())
top["organism"] = top["assembly"].map(orgs)

# Compute 50x dinucleotide-shuffled TPN Z-score
zscores, pvals = [], []
for _, r in top.iterrows():
    lid = r["locus_id"]
    dna = seqs[lid]
    s2 = ev[lid]["step2"]
    ins_s = s2.get("element_start")
    ins_e = s2.get("element_end")
    if ins_s is None or ins_e is None:
        bo = ev[lid]["step1"].get("best_orf") or {}
        ins_s = min(int(r["rna_start"]), int(bo.get("start", r["rna_start"])))
        ins_e = max(int(r["rna_end"]), int(bo.get("end", r["rna_end"])))
    donor_dna = build_donor_junction_dna(dna, int(ins_s), int(ins_e))
    if len(r["rna_seq"]) >= 50 and donor_dna:
        zi = compute_tpn_zscore(r["rna_seq"], int(r["tpn_total"]), donor_dna, n_shuffles=50, seed=42)
        zscores.append(zi["tpn_zscore"])
        pvals.append(zi["tpn_emp_pvalue"])
    else:
        zscores.append(0.0)
        pvals.append(1.0)
top["tpn_zscore"] = zscores
top["tpn_emp_pvalue"] = pvals

cols = ["locus_id", "organism", "pred_subtype", "aa_len", "pfam_domains", "dedd_motif_present", "best_hmm_evalue", "isfinder_pident", "rna_len", "cnn2d_fake_prob", "tpn_total", "tpn_zscore", "tpn_emp_pvalue"]
print("\nTOP 15 Full-Length (>=280aa) Unique Strict BLASTP-Missed (NO_HIT <30%) Candidates:")
print(top[cols].to_string(index=False))

out_p = ROOT / "results/v6_1_af3/remote_lt30_full_length_candidates.json"
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(top.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nSaved -> {out_p}")
