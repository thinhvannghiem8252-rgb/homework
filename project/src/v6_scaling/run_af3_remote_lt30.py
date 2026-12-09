"""Run AlphaFold 3 + full/NTD/CTD 8WT6 & TnpB 8H1J validation on Top 3 BLASTP-missed (0% ISfinder NO_HIT) full-length candidates."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v6_scaling.enrich_af3_domain_and_foldseek import domain_and_neg_superpose
from src.v6_scaling.run_phase3_af3_validation import (
    OUT_ROOT,
    build_a3m_msa_for_query,
    build_local_msa_db,
    pymol_superpose_and_render,
    run_af3_single,
)

TARGET_IDS = ["L2_01033", "L2_00593", "L2_00358"]


def main():
    cand_pool = json.loads((OUT_ROOT / "remote_lt30_full_length_candidates.json").read_text(encoding="utf-8"))
    by_id = {str(r["locus_id"]): r for r in cand_pool}

    summ_p = OUT_ROOT / "af3_structural_validation_summary.json"
    summary = json.loads(summ_p.read_text(encoding="utf-8"))
    ref_cif = OUT_ROOT / "ref_pdb/8WT6.cif"
    ref_chain = summary["reference_experimental_structure"]["chain"]
    tnpb_cif = OUT_ROOT / "ref_pdb/8H1J.cif"
    tnpb_chain = summary["negative_control_structure"]["chain"]

    tmp_dir = OUT_ROOT / "tmp_msa"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    db_faa = tmp_dir / "local_is110_msa_db.faa"
    if not db_faa.exists():
        build_local_msa_db(db_faa)

    # Remove any prior duplicate entries for TARGET_IDS
    existing = [c for c in summary["candidates"] if c["locus_id"] not in set(TARGET_IDS)]
    new_entries = []

    for lid in TARGET_IDS:
        r = by_id[lid]
        seq = r["aa_seq"]
        org = r["organism"]
        desc = (
            f"{r['pred_subtype']}-{r['ncr_side']} (BLASTP NO_HIT 0%, {r['pfam_domains']}, "
            f"E={r['best_hmm_evalue']:.1e}, fake={r['cnn2d_fake_prob']:.3f}, TPN={r['tpn_total']}bp)"
        )
        a3m, msa_depth = build_a3m_msa_for_query(lid, seq, db_faa, tmp_dir, max_hits=256)
        print(f"[MSA] {lid}: depth={msa_depth} homologous sequences", flush=True)
        af3_res = run_af3_single(f"af3_{lid}", seq, a3m)
        render_png = OUT_ROOT / f"pymol_superpose_{lid}.png"
        sup_res = pymol_superpose_and_render(Path(af3_res["model_cif"]), ref_cif, ref_chain, render_png, lid)
        dom_neg = domain_and_neg_superpose(Path(af3_res["model_cif"]), ref_cif, ref_chain, tnpb_cif, tnpb_chain)

        tm_full = sup_res["tm_score_norm_ref"]
        tm_ntd = dom_neg["ntd_ruvc_dedd"]["tm_norm_ref"]
        tm_ctd = dom_neg["ctd_tnp20"]["tm_norm_ref"]
        tm_tnpb = dom_neg["tnpb_8h1j_neg"]["tm_norm_ref"]

        if tm_full >= 0.50:
            verdict = "CONFIRMED_FULL_LENGTH_IS110_IS1111_FOLD"
        elif tm_ntd >= 0.50 and tm_ctd >= 0.50:
            verdict = "CONFIRMED_BIPARTITE_IS110_FOLD_HINGE_ROTATED"
        elif tm_ntd >= 0.50 or tm_ctd >= 0.50:
            verdict = "CONFIRMED_SINGLE_DOMAIN_IS110_HOMOLOG"
        else:
            verdict = "NON_IS110_OR_TRUNCATED_DIVERGENT_FOLD"

        entry = {
            "locus_id": lid,
            "organism": org,
            "description": desc,
            "category": "blastp_no_hit_remote_full_length",
            "isfinder_pident": 0.0,
            "pfam_domains": r["pfam_domains"],
            "best_hmm_evalue": r["best_hmm_evalue"],
            "aa_len": len(seq),
            "msa_depth": msa_depth,
            "af3": {k: v for k, v in af3_res.items() if k != "res_plddt"},
            "res_plddt": af3_res["res_plddt"],
            "is621_8wt6_superposition": sup_res,
            "is621_8wt6_domain_superposition": {
                "ntd_ruvc_dedd": dom_neg["ntd_ruvc_dedd"],
                "ctd_tnp20": dom_neg["ctd_tnp20"],
            },
            "tnpb_8h1j_negative_control": dom_neg["tnpb_8h1j_neg"],
            "foldseek_top_hits": [],
            "pymol_render_png": str(render_png),
            "structural_family_verdict": verdict,
        }
        new_entries.append(entry)
        print(
            f"[REMOTE AF3] {lid} ({org}, {len(seq)}aa, BLASTP=0%): "
            f"pLDDT={af3_res['mean_plddt']} pTM={af3_res['ptm']} PAE={af3_res['mean_pae']} | "
            f"8WT6_Full={tm_full:.4f} ({sup_res['cealign_rmsd']}A, {sup_res['cealign_aligned_len']}aa) | "
            f"NTD={tm_ntd:.4f} ({dom_neg['ntd_ruvc_dedd']['rmsd']}A) | "
            f"CTD={tm_ctd:.4f} ({dom_neg['ctd_tnp20']['rmsd']}A) | "
            f"TnpB_Neg={tm_tnpb:.4f} -> {verdict}",
            flush=True,
        )

    # Order: 3 mid-remote curated -> 3 BLASTP NO_HIT remote full-length -> 1 loose short control (L2_00549)
    curated_3 = [c for c in existing if c["locus_id"] != "L2_00549"]
    ctrl_1 = [c for c in existing if c["locus_id"] == "L2_00549"]
    summary["candidates"] = curated_3 + new_entries + ctrl_1
    summ_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Updated {summ_p} with {len(summary['candidates'])} total AF3-validated structures.")


if __name__ == "__main__":
    main()
