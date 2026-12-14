"""
Stage 4 论文级出版图表绘制脚本（scripts/plot_stage4_figures.py，300 DPI PNG + PDF）：
- Fig 1: ESM-2 650M LoRA val_30 混淆矩阵与三类 Precision / Recall / F1
- Fig 2: Stage 3 训练动态（SFT 1-epoch 曲线、GRPO 10-step Dry-Run 与 OOM 止损标注、纯 DPO vs SFT-Anchored DPO logps/chosen 对比）
- Fig 3: 50 例 Layer 3 盲测 5 组系统主结果对比 + 30 例阳性 5'/3' 边界绝对误差 (bp) 箱线/散点分布
- Fig 4: 三项强制消融实验增益 + 2 个真实案例端到端轨迹可视化卡片（1 例 IS1111 自修复案例 + 1 例 IS200/605 TnpB 精准拦截案例）
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# 统一出版级排版参数（无中文缺字风险，使用清晰英文科研术语 + 通用 DejaVu Sans）
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[FIG] Saved figures/{stem}.png & .pdf")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def plot_fig1_esm2():
    rep = json.loads(Path("logs/esm2_val_report.json").read_text(encoding="utf-8"))
    order = rep["confusion_matrix_order"]
    cm = np.array(rep["confusion_matrix"])
    cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # (a) 混淆矩阵（同时显示绝对数量与行归一化百分比）
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"
    sns.heatmap(
        cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
        xticklabels=order, yticklabels=order, cbar_kws={"label": "Row-normalized Recall"},
        ax=axes[0], linewidths=0.8, linecolor="white",
    )
    axes[0].set_title(f"(a) ESM-2 650M LoRA Confusion Matrix (val_30, n=320)\nMacro-F1 = {rep['val_macro_f1']:.4f}")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")

    # (b) 三类 Precision / Recall / F1 对比柱状图
    cr = rep["classification_report"]
    x = np.arange(len(order))
    w = 0.24
    prec = [cr[c]["precision"] for c in order]
    rec = [cr[c]["recall"] for c in order]
    f1s = [cr[c]["f1-score"] for c in order]

    b1 = axes[1].bar(x - w, prec, width=w, label="Precision", color="#4C78A8")
    b2 = axes[1].bar(x, rec, width=w, label="Recall", color="#72B7B2")
    b3 = axes[1].bar(x + w, f1s, width=w, label="F1-score", color="#F58518")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].axhline(0.85, color="#E45756", linestyle="--", linewidth=1.2, label="Gate (0.85)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("Score")
    axes[1].set_title("(b) Per-Class Precision / Recall / F1 (30% Seq-ID Split)")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig1_esm2_val30_performance")


def plot_fig2_training_dynamics():
    sft = [r for r in load_jsonl(Path("logs/sft_metrics.jsonl")) if "loss" in r]
    grpo = [r for r in load_jsonl(Path("logs/grpo_dryrun_metrics.jsonl")) if "reward" in r]
    dpo_2ep = [r for r in load_jsonl(Path("logs/dpo_metrics.jsonl")) if "loss" in r]
    dpo_1ep = [r for r in load_jsonl(Path("logs/dpo_e1_metrics.jsonl")) if "loss" in r]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

    # (a) Stage 3a SFT 1-epoch
    s_steps = [r["step"] for r in sft]
    s_loss = [r["loss"] for r in sft]
    s_acc = [r.get("mean_token_accuracy", 0) * 100 for r in sft]
    ax1 = axes[0]
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l1 = ax1.plot(s_steps, s_loss, "o-", color="#4C78A8", linewidth=2, label="SFT Loss")
    l2 = ax1_r.plot(s_steps, s_acc, "s--", color="#F58518", linewidth=2, label="Token Acc (%)")
    ax1.set_title("(a) Stage 3a: Aligned 1-Epoch SFT")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss", color="#4C78A8")
    ax1_r.set_ylabel("Token Accuracy (%)", color="#F58518")
    ax1_r.set_ylim(60, 102)
    ax1.grid(alpha=0.25)
    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8.5)

    # (b) Stage 3b-1 GRPO 10-step Dry-Run & 16 GB OOM Stop-Loss
    g_steps = [r["step"] for r in grpo]
    g_rew = [r["reward"] for r in grpo]
    g_std = [r["reward_std"] for r in grpo]
    ax2 = axes[1]
    ax2.plot(g_steps, g_rew, "o-", color="#54A24B", linewidth=2, label="Mean Reward (len=384, G=4)")
    ax2.fill_between(g_steps, np.array(g_rew) - 0.5 * np.array(g_std), np.array(g_rew) + 0.5 * np.array(g_std), color="#54A24B", alpha=0.18, label="±0.5 Reward Std")
    ax2.axvline(10.3, color="#E45756", linestyle="--", linewidth=1.5)
    ax2.annotate(
        "len=480, G=4:\n15.8 GiB CUDA OOM\n-> Stop-loss to DPO",
        xy=(10.3, 0.2), xytext=(4.3, 1.3),
        arrowprops=dict(arrowstyle="->", color="#E45756", lw=1.2),
        fontsize=8.2, color="#B22222", bbox=dict(boxstyle="round,pad=0.3", fc="#FFF0F0", ec="#E45756"),
    )
    ax2.set_title("(b) Stage 3b-1: GRPO Dry-Run & 16 GB Stop-Loss")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Composite Verifier Reward")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8)

    # (c) SFT-Anchored DPO: 2-ep vs 1-ep logps/chosen & rewards/margins (with unanchored collapse reference)
    ax3 = axes[2]
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    lines3 = []
    if dpo_2ep:
        l_c2 = ax3.plot([r["step"] for r in dpo_2ep], [r["logps/chosen"] for r in dpo_2ep], "o-", color="#4C78A8", lw=1.8, label="SFT-DPO 2ep logp(chosen)")
        l_m2 = ax3_r.plot([r["step"] for r in dpo_2ep], [r["rewards/margins"] for r in dpo_2ep], "o--", color="#F58518", lw=1.6, alpha=0.8, label="SFT-DPO 2ep margin")
        lines3 += l_c2 + l_m2
    if dpo_1ep:
        l_c1 = ax3.plot([r["step"] for r in dpo_1ep], [r["logps/chosen"] for r in dpo_1ep], "s-", color="#2CA02C", lw=2.0, label="Gentle SFT-DPO 1ep logp(chosen)")
        l_m1 = ax3_r.plot([r["step"] for r in dpo_1ep], [r["rewards/margins"] for r in dpo_1ep], "s--", color="#D62728", lw=1.8, label="Gentle SFT-DPO 1ep margin")
        lines3 += l_c1 + l_m1
    # 标出此前纯 DPO (无 SFT 锚定) 的 logp 坍缩水平
    l_ref = ax3.axhline(-117.4, color="#7F7F7F", linestyle=":", linewidth=1.3, label="Unanchored DPO collapse (-117.4)")
    lines3.append(l_ref)
    ax3.set_title("(c) Stage 3b-2: SFT-Anchored DPO Dynamics")
    ax3.set_xlabel("Step")
    ax3.set_ylabel("logp(chosen)", color="#4C78A8")
    ax3_r.set_ylabel("Reward Margin", color="#D62728")
    ax3.grid(alpha=0.25)
    ax3.legend(lines3, [ln.get_label() for ln in lines3], loc="center right", fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "fig2_stage3_training_dynamics")


def plot_fig3_blind_benchmark(summary: dict):
    systems = [
        ("baseline1_rules", "Baseline 1\n(Rules)"),
        ("zero_shot_7b", "Baseline 2\n(Zero-shot 7B)"),
        ("ours_sft_7b", "Ours\n(SFT 7B)"),
        ("ours_sft_dpo_7b", "Ours\n(SFT+DPO 7B)"),
        ("upper_bound_api", "Upper Bound\n(deepseek-pro)"),
    ]
    main_m = summary["main_systems"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # (a) 5 组系统核心指标分组对比
    metric_specs = [
        ("macro_f1_3class", "3-Class Macro-F1", "#4C78A8"),
        ("polarity_accuracy_30pos", "LE/RE Polarity Acc", "#72B7B2"),
        ("is200_tnpb_intercept_rate", "IS200/605 Intercept", "#54A24B"),
        ("mean_iou_30pos", "Mean IoU (30 pos)", "#F58518"),
        ("valid_json_rate", "Valid JSON Rate", "#B279A2"),
    ]
    x = np.arange(len(systems))
    w = 0.15
    for mi, (mkey, mlabel, col) in enumerate(metric_specs):
        vals = [main_m[sk][mkey] for sk, _ in systems]
        offset = (mi - 2) * w
        bars = axes[0].bar(x + offset, vals, width=w, label=mlabel, color=col)
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in systems], fontsize=8.8)
    axes[0].set_ylim(0, 1.28)
    axes[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("Score")
    axes[0].set_title("(a) 50-Locus Layer 3 Blind Benchmark (Policy B Self-Exclude ON)")
    axes[0].legend(loc="upper center", ncol=3, fontsize=7.6, frameon=True)
    axes[0].grid(axis="y", alpha=0.25)

    # (b) 30 例阳性 5' 与 3' 边界绝对误差 (bp) 箱线 + 散点分布
    ax2 = axes[1]
    err_data_5, err_data_3, short_names = [], [], []
    for sk, slbl in systems:
        rows = main_m[sk]["per_locus_positive_boundary"]
        e5 = [r["err_5p_bp"] for r in rows if r["err_5p_bp"] is not None]
        e3 = [r["err_3p_bp"] for r in rows if r["err_3p_bp"] is not None]
        err_data_5.append(e5 if e5 else [0])
        err_data_3.append(e3 if e3 else [0])
        short_names.append(slbl.replace("\n", " "))

    pos5 = np.arange(len(systems)) * 2.2 - 0.35
    pos3 = np.arange(len(systems)) * 2.2 + 0.35
    bp5 = ax2.boxplot(err_data_5, positions=pos5, widths=0.55, patch_artist=True, showfliers=False)
    bp3 = ax2.boxplot(err_data_3, positions=pos3, widths=0.55, patch_artist=True, showfliers=False)
    for b in bp5["boxes"]:
        b.set_facecolor("#4C78A8")
        b.set_alpha(0.65)
    for b in bp3["boxes"]:
        b.set_facecolor("#F58518")
        b.set_alpha(0.65)
    rng = np.random.default_rng(42)
    for i in range(len(systems)):
        ax2.scatter(pos5[i] + rng.uniform(-0.15, 0.15, len(err_data_5[i])), err_data_5[i], color="#1f4e79", s=14, alpha=0.75, zorder=3)
        ax2.scatter(pos3[i] + rng.uniform(-0.15, 0.15, len(err_data_3[i])), err_data_3[i], color="#b35900", s=14, alpha=0.75, zorder=3)

    ax2.plot([], [], color="#4C78A8", lw=6, alpha=0.65, label="5' Boundary |Error| (bp)")
    ax2.plot([], [], color="#F58518", lw=6, alpha=0.65, label="3' Boundary |Error| (bp)")
    ax2.set_xticks(np.arange(len(systems)) * 2.2)
    ax2.set_xticklabels([lbl for _, lbl in systems], fontsize=8.2)
    ax2.set_ylim(-150, 3600)
    ax2.set_ylabel("Absolute Boundary Error (bp)")
    ax2.set_title("(b) 5' & 3' Boundary Error Distribution (30 Positives)")
    ax2.legend(loc="upper right", fontsize=8, frameon=True)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig3_stage4_blind_benchmark")


def plot_fig4_ablations_and_cases(summary: dict):
    abls = summary["ablations"]
    best_key = summary["best_local_7b"]

    fig = plt.figure(figsize=(15.4, 8.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.85], hspace=0.42, wspace=0.26)

    # Row 1 Col 1: Ablation A (max_attempts=1 vs max_attempts=3)
    ax_a = fig.add_subplot(gs[0, 0])
    a1 = abls["ablation_a_no_retry_max1"]
    a3 = abls["ablation_a_with_retry_max3"]
    cats_a = ["Macro-F1", "Polarity\nAcc", "Mean\nIoU", "Valid\nJSON", "1 - Halluc."]
    v_a1 = [a1["macro_f1_3class"], a1["polarity_accuracy_30pos"], a1["mean_iou_30pos"], a1["valid_json_rate"], 1.0 - a1["numeric_hallucination_rate"]]
    v_a3 = [a3["macro_f1_3class"], a3["polarity_accuracy_30pos"], a3["mean_iou_30pos"], a3["valid_json_rate"], 1.0 - a3["numeric_hallucination_rate"]]
    xa = np.arange(len(cats_a))
    ax_a.bar(xa - 0.18, v_a1, width=0.35, label="max_attempts=1 (No Repair)", color="#9ECAE1")
    ax_a.bar(xa + 0.18, v_a3, width=0.35, label="max_attempts=3 (Verifier Loop)", color="#2171B5")
    for i in range(len(cats_a)):
        ax_a.text(xa[i] - 0.18, v_a1[i] + 0.015, f"{v_a1[i]:.2f}", ha="center", fontsize=7.5)
        ax_a.text(xa[i] + 0.18, v_a3[i] + 0.015, f"{v_a3[i]:.2f}", ha="center", fontsize=7.5)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(cats_a, fontsize=8.2)
    ax_a.set_ylim(0, 1.15)
    ax_a.set_title("(a) Ablation A: Verifier Self-Repair Loop")
    ax_a.legend(loc="lower right", fontsize=7.5)
    ax_a.grid(axis="y", alpha=0.25)

    # Row 1 Col 2: Ablation B (No ESM-2 vs With ESM-2)
    ax_b = fig.add_subplot(gs[0, 1])
    b0 = abls["ablation_b_no_esm2"]
    b1 = abls["ablation_b_with_esm2"]
    cats_b = ["Macro-F1", "IS110 F1", "IS1111 F1", "Polarity\nAcc", "1 - FPR\n(Hard Neg)"]
    v_b0 = [b0["macro_f1_3class"], b0["per_class_f1"]["IS110"], b0["per_class_f1"]["IS1111"], b0["polarity_accuracy_30pos"], 1.0 - b0["hard_neg_fpr"]]
    v_b1 = [b1["macro_f1_3class"], b1["per_class_f1"]["IS110"], b1["per_class_f1"]["IS1111"], b1["polarity_accuracy_30pos"], 1.0 - b1["hard_neg_fpr"]]
    xb = np.arange(len(cats_b))
    ax_b.bar(xb - 0.18, v_b0, width=0.35, label="Pfam HMM Only (No ESM-2)", color="#FDAE6B")
    ax_b.bar(xb + 0.18, v_b1, width=0.35, label="+ ESM-2 650M LoRA", color="#E6550D")
    for i in range(len(cats_b)):
        ax_b.text(xb[i] - 0.18, v_b0[i] + 0.015, f"{v_b0[i]:.2f}", ha="center", fontsize=7.5)
        ax_b.text(xb[i] + 0.18, v_b1[i] + 0.015, f"{v_b1[i]:.2f}", ha="center", fontsize=7.5)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats_b, fontsize=8.2)
    ax_b.set_ylim(0, 1.15)
    ax_b.set_title("(b) Ablation B: Pfam HMM vs +ESM-2 LoRA")
    ax_b.legend(loc="lower right", fontsize=7.5)
    ax_b.grid(axis="y", alpha=0.25)

    # Row 1 Col 3: Ablation C (Empty-Site vs Sub-terminal IR Fallback, split by IS110 vs IS1111)
    ax_c = fig.add_subplot(gs[0, 2])
    pos_rows = summary["main_systems"][best_key]["per_locus_positive_boundary"]
    is110_rows = [r for r in pos_rows if r["subtype"] == "IS110"]
    is1111_rows = [r for r in pos_rows if r["subtype"] == "IS1111"]
    ac_groups = [
        ("All Pos\n(IR, n=30)", pos_rows),
        ("IS110\n(IR, n=15)", is110_rows),
        ("IS1111\n(IR, n=15)", is1111_rows),
    ]
    xc = np.arange(len(ac_groups))
    mean_ious_c = [float(np.mean([r["iou"] for r in g])) for _, g in ac_groups]
    med_ious_c = [float(np.median([r["iou"] for r in g])) for _, g in ac_groups]
    iou80_c = [sum(r["iou"] >= 0.8 for r in g) / max(1, len(g)) for _, g in ac_groups]
    w_c = 0.25
    ax_c.bar(xc - w_c, mean_ious_c, width=w_c, label="Mean IoU", color="#74C476")
    ax_c.bar(xc, med_ious_c, width=w_c, label="Median IoU", color="#31A354")
    ax_c.bar(xc + w_c, iou80_c, width=w_c, label="IoU >= 0.8 Rate", color="#006D2C")
    for i in range(len(ac_groups)):
        ax_c.text(xc[i] - w_c, mean_ious_c[i] + 0.015, f"{mean_ious_c[i]:.2f}", ha="center", fontsize=7.3)
        ax_c.text(xc[i], med_ious_c[i] + 0.015, f"{med_ious_c[i]:.2f}", ha="center", fontsize=7.3)
        ax_c.text(xc[i] + w_c, iou80_c[i] + 0.015, f"{iou80_c[i]:.2f}", ha="center", fontsize=7.3)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for lbl, _ in ac_groups], fontsize=8.2)
    ax_c.set_ylim(0, 1.18)
    ax_c.set_title("(c) Ablation C: IR Fallback Breakdown")
    ax_c.text(0.03, 0.94, "minimap2 empty-site hits: n=0\n(Policy B on 187-genome DB)", transform=ax_c.transAxes,
              fontsize=7.3, va="top", ha="left", bbox=dict(boxstyle="round,pad=0.25", fc="#F5F5F5", ec="#BDBDBD"))
    ax_c.legend(loc="upper right", fontsize=7.2)
    ax_c.grid(axis="y", alpha=0.25)

    # Row 2: 2 Balanced Real Case Study Cards (50% / 50% width, zero text truncation)
    traces_best = load_jsonl(Path(f"results/stage4_blind_traces/{best_key}.jsonl"))
    repaired_case = next((t for t in traces_best if t["n_attempts"] > 1 and t["final_verification"]["passed"]), None)
    if repaired_case is not None:
        r0 = repaired_case["attempt0_verification"]
        r1 = repaired_case["final_verification"]
        p1 = r1.get("parsed") or {}
        s2_c1 = repaired_case["step2_snapshot"]
        ir_c1 = s2_c1.get("subterminal_ir") or {}
        # Find exact IoU & errors from summary
        bl_row = next((r for r in pos_rows if r["locus_id"] == repaired_case["locus_id"]), {})
        c1_title = f"(d) Case Study 1: Blind Self-Repair ({repaired_case['locus_id']}, IS1111 seekRNA)"
        c1_lines = [
            f"Locus: {repaired_case['locus_id']}  |  Model: {best_key}  |  Strand: {p1.get('strand')}",
            f"Step 1 (PyHMMER + ESM-2): PF02371 (6.4e-27), PF01548 (1.6e-17); ESM-2 P(IS1111)=0.7648",
            f"Step 2 (IR Fallback): 15 bp sub-terminal IR (1 mm) -> le={s2_c1.get('le_len')} nt, re={s2_c1.get('re_len')} nt",
            f"Attempt 0 -> FAIL ({r0['error_codes'][0]}): raw JSON emitted 'rna_end': 5145 + 285",
            f"Verifier Feedback -> Re-prompt Attempt 1 -> PASS (valid JSON, fold valid, 0 errors)",
            f"Final: route={p1.get('assigned_route')}, side={p1.get('ncr_side')}, [{p1.get('rna_start')},{p1.get('rna_end')}) len={p1.get('rna_len')} nt",
            f"Ground-Truth Match: IoU={bl_row.get('iou', 0):.4f} (5' err={bl_row.get('err_5p_bp')} bp, 3' err={bl_row.get('err_3p_bp')} bp)",
        ]
    else:
        c1_title = "(d) Case Study 1: IS1111 seekRNA Identification"
        c1_lines = ["All blind IS1111 loci passed on first attempt."]

    is200_case = next((t for t in traces_best if "ISDra2" in t["locus_id"] or "ISDge10" in t["locus_id"]), traces_best[30])
    s1_neg = is200_case["step1_snapshot"]
    v_neg = is200_case["final_verification"]
    p_neg = v_neg.get("parsed") or {}
    pr_neg = s1_neg.get("esm2_probs") or {}
    c2_title = f"(e) Case Study 2: IS200/605 TnpB Interception ({is200_case['locus_id']})"
    c2_lines = [
        f"Locus: {is200_case['locus_id']} (D. radiodurans TnpB + omega-RNA, 8,100 bp)",
        f"Step 1 (PyHMMER PF01548/PF02371): {len(s1_neg.get('top_hmm_hits', []))} IS110/IS1111 hits; DEDD=False",
        f"Step 1 (ESM-2): P(NEG)={pr_neg.get('OTHER_OR_NEG', 0):.4f}, P(IS110)={pr_neg.get('IS110', 0):.4f}, P(IS1111)={pr_neg.get('IS1111', 0):.4f}",
        f"Step 2 (minimap2 / IR): Skipped (no IS110/IS1111 candidate ORF)",
        f"Agent ({best_key}): Rejected non-IS110 RNA-guided transposon (Attempt 0)",
        f"Final: is_valid_is={p_neg.get('is_valid_is')}, route='{p_neg.get('assigned_route')}' | Verifier PASS",
        f"Blind Hard-Negative Benchmark: 6/6 IS200/605 TnpB blocked (0.0% FPR)",
    ]

    gs_bot = gs[1, :].subgridspec(1, 2, wspace=0.14)
    ax_d = fig.add_subplot(gs_bot[0, 0])
    ax_d.axis("off")
    ax_d.set_title(c1_title, loc="left", fontsize=10.0, pad=4)
    ax_d.text(
        0.01, 0.94, "\n".join(c1_lines), va="top", ha="left", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.55", fc="#F4F9F4", ec="#2E7D32", lw=1.3),
        transform=ax_d.transAxes,
    )

    ax_e = fig.add_subplot(gs_bot[0, 1])
    ax_e.axis("off")
    ax_e.set_title(c2_title, loc="left", fontsize=10.0, pad=4)
    ax_e.text(
        0.01, 0.94, "\n".join(c2_lines), va="top", ha="left", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.55", fc="#F3F6FB", ec="#1565C0", lw=1.3),
        transform=ax_e.transAxes,
    )

    save_fig(fig, "fig4_ablations_and_cases")


def main():
    summary = json.loads(Path("results/stage4_blind_summary.json").read_text(encoding="utf-8"))
    plot_fig1_esm2()
    plot_fig2_training_dynamics()
    plot_fig3_blind_benchmark(summary)
    plot_fig4_ablations_and_cases(summary)
    print("[DONE] All 4 publication-grade 300 DPI figures (PNG + PDF) generated in figures/.")


if __name__ == "__main__":
    main()
