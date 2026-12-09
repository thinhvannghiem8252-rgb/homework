"""
IS-RNA-Scout v6.1 Phase 3 终版论文级全系对比与 187 基因组实盘发现图绘制：
输出 figures/fig6_v6_1_full_evolution_and_discovery.{png,pdf}（300 DPI，色盲安全，四联图）。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    v5 = json.loads(Path("results/v5_benchmark_summary.json").read_text(encoding="utf-8"))
    v6_p1 = json.loads(Path("results/v6_phase1_scaling_summary.json").read_text(encoding="utf-8"))
    v6_0 = json.loads(Path("results/v6_final_benchmark_summary.json").read_text(encoding="utf-8"))
    v6_1 = json.loads(Path("results/v6_1_final_benchmark_summary.json").read_text(encoding="utf-8"))
    trad = json.loads(Path("results/v6_1_phase3_traditional_baselines.json").read_text(encoding="utf-8"))
    disc = json.loads(Path("results/v6_1_phase3_discovery_187_summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=300)

    def _collect_systems(ds_v5: str, ds_short: str):
        rows = [
            ("BLASTP\n(0-leak)", trad[ds_short]["blastp_zeroleak"]["macro_f1_3class"], trad[ds_short]["blastp_zeroleak"]["macro_f1_ci95"], None, "#8c8c8c"),
            ("HMMER\nonly", trad[ds_short]["hmmer_only_pfam"]["macro_f1_3class"], trad[ds_short]["hmmer_only_pfam"]["macro_f1_ci95"], None, "#bdbdbd"),
            ("v4.0\nBaseline", v5[ds_v5]["v4_0_baseline"]["macro_f1_3class"], v5[ds_v5]["v4_0_baseline"]["macro_f1_ci95"], v5[ds_v5]["v4_0_baseline"]["mean_iou"], "#4e79a7"),
            ("v5.1\nLocal 7B", v5[ds_v5]["v5_1_local_7b"]["macro_f1_3class"], v5[ds_v5]["v5_1_local_7b"]["macro_f1_ci95"], v5[ds_v5]["v5_1_local_7b"]["mean_iou"], "#a0cbe8"),
            ("v5.1\nDual-Brain", v5[ds_v5]["v5_1_dual_brain"]["macro_f1_3class"], v5[ds_v5]["v5_1_dual_brain"]["macro_f1_ci95"], v5[ds_v5]["v5_1_dual_brain"]["mean_iou"], "#59a14f"),
            ("v6.0\nLocal 7B", v6_0[ds_v5]["v6_0_local_7b"]["macro_f1_3class"], v6_0[ds_v5]["v6_0_local_7b"]["macro_f1_ci95"], v6_0[ds_v5]["v6_0_local_7b"]["mean_iou"], "#f28e2b"),
            ("v6.1\nLocal 7B", v6_1[ds_v5]["v6_0_local_7b"]["macro_f1_3class"], v6_1[ds_v5]["v6_0_local_7b"]["macro_f1_ci95"], v6_1[ds_v5]["v6_0_local_7b"]["mean_iou"], "#e15759"),
            ("v6.1\nDual-Brain", v6_1[ds_v5]["v6_0_dual_brain"]["macro_f1_3class"], v6_1[ds_v5]["v6_0_dual_brain"]["macro_f1_ci95"], v6_1[ds_v5]["v6_0_dual_brain"]["mean_iou"], "#b07aa1"),
            ("v6.0\nPVS-BoN-5", v6_p1[ds_short]["bon5"]["macro_f1_3class"], v6_p1[ds_short]["bon5"]["macro_f1_ci95"], v6_p1[ds_short]["bon5"]["mean_iou"], "#1b9e77"),
        ]
        return rows

    # Panel A & B: Full Evolution on Layer 3 (50) and Layer 3b (30)
    for ax, ds_v5, ds_short, title in [
        (axes[0, 0], "layer3_50_iterative", "layer3_50", "A. Layer 3 (n=50, Hard OOD): Full System Evolution"),
        (axes[0, 1], "layer3b_30_prospective_blind", "layer3b_30", "B. Layer 3b (n=30, Strict Prospective Blind): Full System Evolution"),
    ]:
        rows = _collect_systems(ds_v5, ds_short)
        x = np.arange(len(rows))
        w = 0.38
        f1s = [r[1] for r in rows]
        lo = [max(0.0, r[1] - r[2][0]) for r in rows]
        hi = [max(0.0, r[2][1] - r[1]) for r in rows]
        ious = [0.0 if r[3] is None else r[3] for r in rows]

        b1 = ax.bar(x - w / 2, f1s, width=w, yerr=[lo, hi], capsize=3, color="#2b8cbe", edgecolor="#222", linewidth=0.5, label="3-Class Macro-F1 (95% CI)")
        b2 = ax.bar(x + w / 2, ious, width=w, color="#fdae61", edgecolor="#222", linewidth=0.5, label="Positive Boundary Mean IoU")

        for i, (r, bar_f, bar_i) in enumerate(zip(rows, b1, b2)):
            top_f = min(1.06, r[2][1] + 0.025)
            ax.text(bar_f.get_x() + bar_f.get_width() / 2, top_f, f"{r[1]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1b4f72")
            if r[3] is None:
                ax.text(bar_i.get_x() + bar_i.get_width() / 2, 0.03, "N/A", ha="center", va="bottom", fontsize=7.2, color="#666", rotation=90)
            else:
                ax.text(bar_i.get_x() + bar_i.get_width() / 2, r[3] + 0.018, f"{r[3]:.2f}", ha="center", va="bottom", fontsize=7.3, color="#b35806")

        ax.set_xticks(x)
        ax.set_xticklabels([r[0] for r in rows], fontsize=8.0)
        ax.set_ylim(0.0, 1.24)
        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper center", ncol=2, fontsize=8.2, frameon=True)

    # Panel C: 187-Genome Real-World Discovery Funnel & Pseudogene Filtering
    ax = axes[1, 0]
    fg = disc["four_gate_pseudogene_filter"]
    sc = disc["set_comparison_blastp_vs_hmmer_vs_scout"]
    stages = [
        "HMMER Pfam Hits\n(187 Genomes)",
        "BLASTP (ISfinder\n>=30% id)",
        "v6.1 Positive\n(Local7B+BoN3)",
        "Pass Verifier\n(Coord+Fold)",
        "Pass 2D BPPM\nCNN (Non-Fake)",
        "Pass 4-Gate\nActive (TPN>=7)",
        "Remote Novel\n(<30% ISfinder)",
    ]
    vals = [
        fg["n_hmmer_input"],
        sc["blastp_isfinder_ge30_hits"],
        fg["n_scout_positive"],
        fg["n_pass_verifier"],
        fg["n_pass_2d_cnn"],
        fg["n_pass_all_four_gates"],
        sc["remote_lt30_active_count"],
    ]
    cols = ["#737373", "#969696", "#4e79a7", "#76b7b2", "#59a14f", "#1b9e77", "#d95f02"]
    y_pos = np.arange(len(stages))[::-1]
    bars = ax.barh(y_pos, vals, color=cols, edgecolor="#222", linewidth=0.6, height=0.65)
    max_v = max(vals) if vals else 1
    for bar, v in zip(bars, vals):
        pct = 100.0 * v / max(fg["n_hmmer_input"], 1)
        ax.text(v + max_v * 0.015, bar.get_y() + bar.get_height() / 2, f"{v} ({pct:.1f}%)", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(stages, fontsize=8.5)
    ax.set_xlim(0, max_v * 1.24)
    ax.set_xlabel("Number of Candidate Loci")
    ax.set_title(
        f"C. 187-Genome Discovery Funnel (Inactive/Pseudogene Filtered: {fg['inactive_pseudogene_filtered_rate']*100:.1f}%)",
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel D: Top-10 Remote Novel High-TPN Systems (Horizontal Bar Chart — zero overlap!)
    ax = axes[1, 1]
    top10 = disc.get("top10_novel_high_tpn_systems", [])
    tp = disc["throughput"]
    if top10:
        c_map = {"IS110": "#2b8cbe", "IS1111": "#e66101"}
        y_t = np.arange(len(top10))[::-1]
        ylabels = []
        bar_vals = []
        bar_cols = []
        for idx_r, r in enumerate(top10, 1):
            org_parts = str(r.get("organism", r["assembly"])).split()
            short_org = " ".join(org_parts[:2]) if len(org_parts) >= 2 else org_parts[0]
            if len(short_org) > 22:
                short_org = short_org[:20] + ".."
            ylabels.append(f"#{idx_r} {short_org}\n({r['locus_id']}, {r['pred_subtype']}-{r['ncr_side']})")
            bar_vals.append(float(r["tpn_total"]))
            bar_cols.append(c_map.get(str(r["pred_subtype"]), "#4e79a7"))

        bars_d = ax.barh(y_t, bar_vals, color=bar_cols, edgecolor="#222", linewidth=0.6, height=0.68)
        max_tpn = max(bar_vals) if bar_vals else 24
        for bar, r in zip(bars_d, top10):
            v = float(r["tpn_total"])
            mfe = float(r.get("mfe_kcal_mol") or 0.0)
            rlen = int(r.get("rna_len") or 0)
            stems = int(r.get("n_stems") or 0)
            ax.text(
                v + 0.35,
                bar.get_y() + bar.get_height() / 2,
                f"{int(v)} bp | {rlen} nt | {mfe:.1f} kcal | {stems}st | ISf=0%",
                va="center",
                ha="left",
                fontsize=7.3,
                color="#222",
            )
        ax.set_yticks(y_t)
        ax.set_yticklabels(ylabels, fontsize=7.6)
        ax.set_xlim(0, max_tpn * 1.72)
        from matplotlib.patches import Patch
        ax.legend(
            handles=[
                Patch(facecolor="#2b8cbe", edgecolor="#222", label="IS110 (LE Bridge RNA)"),
                Patch(facecolor="#e66101", edgecolor="#222", label="IS1111 (RE seekRNA)"),
            ],
            loc="lower right",
            fontsize=8.0,
            frameon=True,
        )
    ax.set_xlabel("TPN Donor / Internal-Loop Pairing (bp)")
    ax.set_title(
        f"D. Top-10 Remote Novel High-TPN Systems (All 0% ISfinder Hit; API: {tp['cloud_escalation_ratio']*100:.1f}%)",
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        "IS-RNA-Scout v6.1: End-to-End Evolution (v4.0 -> v6.1) & 187-Genome Real-World Discovery",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)
    fig.savefig(out_dir / "fig6_v6_1_full_evolution_and_discovery.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig6_v6_1_full_evolution_and_discovery.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig6_v6_1_full_evolution_and_discovery.{png,pdf}")


if __name__ == "__main__":
    main()
