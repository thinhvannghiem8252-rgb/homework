"""
IS-RNA-Scout v7.1 Step 0 — 纯上游（Layer 2 / val_60 + rft_pool_300）超参溯源核查与网格校准脚本。

科研防污染红线：
1. 严禁读取或参考 Layer 3 (n=50) 与 Layer 3b (n=30) 的任何标签或失败样本；
2. 对 AdaptiveTemperatureScaler (t_in, t_ood)、cnn2d_likelihood_power、cnn2d_class_prior、
   主导侧翼 2D CNN 重融合策略以及 Selective EscalationPolicy (entropy, modal_js) 仅在纯 Layer 2 数据上网格校准后锁死；
3. 输出可审计的溯源日志 results/v7_1_eval/v7_1_calibration_provenance.json。
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.bayesian_calibrator import (
    LABELS,
    AdaptiveTemperatureScaler,
    BayesianMultimodalFusion,
    EscalationPolicy,
)

DEFAULT_OUT = ROOT / "results/v7_1_eval/v7_1_calibration_provenance.json"
ALLOWED_LAYER2_IDS_EXCLUDING_GOLD = True


def _macro_f1_3class(y_true: list[str], y_pred: list[str]) -> tuple[float, dict[str, float], float]:
    classes = ["NEGATIVE", "IS110", "IS1111"]
    per_cls: dict[str, float] = {}
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        denom = 2 * tp + fp + fn
        per_cls[c] = (2.0 * tp / denom) if denom > 0 else 0.0
    macro = sum(per_cls.values()) / len(classes)
    neg_n = sum(1 for yt in y_true if yt == "NEGATIVE")
    neg_fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == "NEGATIVE" and yp != "NEGATIVE")
    fpr = neg_fp / max(neg_n, 1)
    return float(macro), per_cls, float(fpr)


def compute_empirical_cnn2d_prior(cnn2d_dataset_path: Path) -> dict[str, Any]:
    """核查并返回 2D BPPM CNN 训练集真实类别分布（避免先验双重计数写死拍脑袋数值）。"""
    if not cnn2d_dataset_path.exists():
        return {
            "exists": False,
            "path": str(cnn2d_dataset_path),
            "counts": {"FAKE_HAIRPIN": 360, "IS110_FOLD": 90, "IS1111_FOLD": 60},
            "prior_vector": [0.7059, 0.1765, 0.1176],
            "note": "fallback_if_missing",
        }
    counts: Counter[str] = Counter()
    total = 0
    for ln in cnn2d_dataset_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        cname = str(row.get("class_name") or "")
        if cname not in ("FAKE_HAIRPIN", "IS110_FOLD", "IS1111_FOLD"):
            fl = row.get("fold_label")
            cname = {0: "FAKE_HAIRPIN", 1: "IS110_FOLD", 2: "IS1111_FOLD"}.get(fl, "UNKNOWN")
        counts[cname] += 1
        total += 1
    p_vec = [
        round(counts["FAKE_HAIRPIN"] / max(total, 1), 4),
        round(counts["IS110_FOLD"] / max(total, 1), 4),
        round(counts["IS1111_FOLD"] / max(total, 1), 4),
    ]
    return {
        "exists": True,
        "path": str(cnn2d_dataset_path),
        "n_total": total,
        "counts": dict(counts),
        "prior_vector": p_vec,
    }


def select_dominant_cnn2d_probs(item: dict[str, Any], mode: str = "dominant_flank_v7") -> dict[str, float] | None:
    """
    提取双侧候选中最可靠的 2D CNN 结构后验：
    - dominant_flank_v7: 分别取 LE 与 RE 最优物理窗，按 subtype_signal + (1 - FAKE_HAIRPIN) 择优主导侧翼；
    - v6_legacy: 取各侧最低 FAKE_HAIRPIN 后比较 IS110_FOLD vs IS1111_FOLD。
    """
    le_cands = item.get("le_candidates") or []
    re_cands = item.get("re_candidates") or []
    if not le_cands and not re_cands:
        return None

    def _c2d(c: dict[str, Any]) -> dict[str, float]:
        return c.get("cnn2d_probs") or {"FAKE_HAIRPIN": 1.0, "IS110_FOLD": 0.0, "IS1111_FOLD": 0.0}

    if mode == "v6_legacy":
        best_le = max(le_cands, key=lambda c: 1.0 - float(_c2d(c).get("FAKE_HAIRPIN", 1.0))) if le_cands else None
        best_re = max(re_cands, key=lambda c: 1.0 - float(_c2d(c).get("FAKE_HAIRPIN", 1.0))) if re_cands else None
        if best_le and best_re:
            return _c2d(best_le) if float(_c2d(best_le).get("IS110_FOLD", 0.0)) >= float(_c2d(best_re).get("IS1111_FOLD", 0.0)) else _c2d(best_re)
        return _c2d(best_le or best_re)  # type: ignore[arg-type]

    # dominant_flank_v7
    def _rank_side(c: dict[str, Any], side_key: str) -> tuple[int, float]:
        cp = _c2d(c)
        valid = 1 if c.get("bridge_fold_valid") else 0
        q = float(cp.get(side_key, 0.0)) + (1.0 - float(cp.get("FAKE_HAIRPIN", 1.0)))
        return (valid, q)

    best_le = max(le_cands, key=lambda c: _rank_side(c, "IS110_FOLD")) if le_cands else None
    best_re = max(re_cands, key=lambda c: _rank_side(c, "IS1111_FOLD")) if re_cands else None
    if best_le and best_re:
        le_q = float(_c2d(best_le).get("IS110_FOLD", 0.0)) + (1.0 - float(_c2d(best_le).get("FAKE_HAIRPIN", 1.0)))
        re_q = float(_c2d(best_re).get("IS1111_FOLD", 0.0)) + (1.0 - float(_c2d(best_re).get("FAKE_HAIRPIN", 1.0)))
        return _c2d(best_le) if le_q >= re_q else _c2d(best_re)
    return _c2d(best_le or best_re)  # type: ignore[arg-type]


def load_layer2_calibration_sets(
    exclude_cnn2d_train: bool = True,
) -> tuple[list[tuple[str, str, dict[str, Any]]], list[tuple[str, str, dict[str, Any]]], dict[str, Any]]:
    """
    严格加载纯上游 Layer 2 数据集，并剔除已在 cnn2d_bppm_dataset.jsonl 中见过的训练样本（防止 CNN2D 过拟合校准）：
    1) val_60 (results/v6_cache/v6_evidence_val60_full.json)
    2) rft_pool_300 (results/v6_cache/v6_evidence_rft_pool_300.json + data/v6_rft_pool_300.jsonl)
    """
    val60_p = ROOT / "results/v6_cache/v6_evidence_val60_full.json"
    pool300_ev_p = ROOT / "results/v6_cache/v6_evidence_rft_pool_300.json"
    pool300_meta_p = ROOT / "data/v6_rft_pool_300.jsonl"
    cnn2d_p = ROOT / "data/v5_train/cnn2d_bppm_dataset.jsonl"

    c2d_train_ids: set[str] = set()
    if exclude_cnn2d_train and cnn2d_p.exists():
        c2d_train_ids = {
            str(json.loads(l)["locus_id"])
            for l in cnn2d_p.read_text(encoding="utf-8").splitlines()
            if l.strip()
        }

    val60_raw = json.loads(val60_p.read_text(encoding="utf-8"))
    val60_items: list[tuple[str, str, dict[str, Any]]] = []
    for lid, item in val60_raw.items():
        if str(lid) in c2d_train_ids:
            continue
        gt = str((item.get("meta") or {}).get("gt_subtype", "")).upper()
        if gt in ("NEGATIVE", "IS110", "IS1111"):
            val60_items.append((lid, gt, item))

    pool_items: list[tuple[str, str, dict[str, Any]]] = []
    if pool300_ev_p.exists() and pool300_meta_p.exists():
        pool_raw = json.loads(pool300_ev_p.read_text(encoding="utf-8"))
        for ln in pool300_meta_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            m = json.loads(ln)
            lid = str(m["locus_id"])
            if lid in c2d_train_ids:
                continue
            gt = str(m.get("gt_subtype", "")).upper()
            if lid in pool_raw and gt in ("NEGATIVE", "IS110", "IS1111"):
                pool_items.append((lid, gt, pool_raw[lid]))

    return val60_items, pool_items, {"excluded_cnn2d_train_ids": len(c2d_train_ids), "val60_oos_n": len(val60_items), "pool300_oos_n": len(pool_items)}


def eval_fusion_on_dataset(
    dataset: list[tuple[str, str, dict[str, Any]]],
    fusion: BayesianMultimodalFusion,
    cnn2d_mode: str,
) -> dict[str, Any]:
    y_true: list[str] = []
    y_pred: list[str] = []
    nll_sum = 0.0
    outputs: list[dict[str, Any]] = []
    cls_to_key = {"NEGATIVE": "OTHER_OR_NEG", "IS110": "IS110", "IS1111": "IS1111"}

    for lid, gt, item in dataset:
        s1 = item["step1"]
        s2 = item["step2"]
        has_pfam = bool(s1.get("top_hmm_hits"))
        esm = s1.get("esm2_probs") or {"OTHER_OR_NEG": 0.98, "IS110": 0.01, "IS1111": 0.01}
        c2d = select_dominant_cnn2d_probs(item, mode=cnn2d_mode) if has_pfam else None
        out = fusion.fuse(
            esm2_probs=esm,
            ir_info=s2.get("subterminal_ir"),
            le_len=s2.get("le_len"),
            re_len=s2.get("re_len"),
            cnn2d_probs=c2d,
            has_pfam_hit=has_pfam,
            protein_pident=s1.get("max_protein_pident"),
        )
        pred = out["recommended_route"]
        y_true.append(gt)
        y_pred.append(pred)
        p_gt = max(float(out["posterior"].get(cls_to_key[gt], 1e-6)), 1e-6)
        nll_sum += -math.log(p_gt)
        outputs.append({"locus_id": lid, "gt": gt, "pred": pred, **out})

    macro_f1, per_cls, fpr = _macro_f1_3class(y_true, y_pred)
    return {
        "n": len(dataset),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": {k: round(v, 4) for k, v in per_cls.items()},
        "neg_fpr": round(fpr, 4),
        "nll": round(nll_sum / max(len(dataset), 1), 4),
        "outputs": outputs,
    }


def run_layer2_calibration(
    val60_items: list[tuple[str, str, dict[str, Any]]],
    pool_items: list[tuple[str, str, dict[str, Any]]],
    emp_tables: dict[str, Any],
    esm2_temp_info: dict[str, Any],
    cnn2d_prior_info: dict[str, Any],
) -> dict[str, Any]:
    """仅在上游 val_60 + rft_pool_300 上执行网格标定，锁定融合与升级超参。"""
    t_in_anchor = float(esm2_temp_info.get("temperature", 0.85))
    emp_prior = list(cnn2d_prior_info["prior_vector"])

    t_in_grid = sorted({round(t_in_anchor, 2), 0.75, 0.85, 0.95})
    t_ood_grid = [1.25, 1.45, 1.65, 1.85]
    # 阻尼上界 <= 0.75：防止相关的 RNA 特征与少量 IS1111 训练集在 OOD 上放大类别偏置
    power_grid = [0.35, 0.50, 0.65, 0.75]
    prior_candidates = {
        "empirical_cnn2d": emp_prior,
        "heuristic_50_25_25": [0.50, 0.25, 0.25],
        "uniform": [0.3333, 0.3333, 0.3334],
    }
    cnn2d_modes = ["dominant_flank_v7", "v6_legacy"]

    trials: list[dict[str, Any]] = []
    for mode, prior_name, t_in, t_ood, power in itertools.product(
        cnn2d_modes, prior_candidates.keys(), t_in_grid, t_ood_grid, power_grid
    ):
        if t_ood < t_in:
            continue
        fusion = BayesianMultimodalFusion(
            adaptive_scaler=AdaptiveTemperatureScaler(t_in=t_in, t_ood=t_ood),
            policy=EscalationPolicy(entropy_threshold=0.62, modal_kl_threshold=0.25),
            empirical_tables=emp_tables,
            cnn2d_class_prior=prior_candidates[prior_name],
            cnn2d_likelihood_power=power,
            use_js_divergence=True,
        )
        m60 = eval_fusion_on_dataset(val60_items, fusion, cnn2d_mode=mode)
        m300 = eval_fusion_on_dataset(pool_items, fusion, cnn2d_mode=mode) if pool_items else m60
        comb_f1 = 0.5 * m60["macro_f1"] + 0.5 * m300["macro_f1"]
        comb_nll = 0.5 * m60["nll"] + 0.5 * m300["nll"]
        comb_fpr = max(m60["neg_fpr"], m300["neg_fpr"])
        # 科学优先排序：0 假阳性约束 -> 联合 Macro-F1 最高 -> val60 F1 最高 -> 最低 NLL -> 偏好真实先验与上游 val_30 锚定 t_in
        zero_fpr_bonus = 1 if comb_fpr == 0.0 else 0
        prior_pref = 1 if prior_name == "empirical_cnn2d" else 0
        tin_pref = 1 if abs(t_in - t_in_anchor) < 1e-6 else 0
        trials.append({
            "cnn2d_mode": mode,
            "prior_name": prior_name,
            "cnn2d_class_prior": prior_candidates[prior_name],
            "t_in": t_in,
            "t_ood": t_ood,
            "cnn2d_likelihood_power": power,
            "val60_macro_f1": m60["macro_f1"],
            "val60_neg_fpr": m60["neg_fpr"],
            "val60_nll": m60["nll"],
            "pool300_macro_f1": m300["macro_f1"],
            "pool300_neg_fpr": m300["neg_fpr"],
            "pool300_nll": m300["nll"],
            "combined_macro_f1": round(comb_f1, 4),
            "combined_nll": round(comb_nll, 4),
            "_sort_key": (zero_fpr_bonus, round(comb_f1, 4), round(m60["macro_f1"], 4), round(-comb_nll, 4), prior_pref, tin_pref),
        })

    trials.sort(key=lambda x: x["_sort_key"], reverse=True)
    best = dict(trials[0])
    for x in trials:
        x.pop("_sort_key", None)
    best.pop("_sort_key", None)

    # 在锁定最佳融合器上进一步仅用 Layer 2 (val_60 + pool300) 校准 Selective 升级阈值 (entropy, modal_js)
    locked_fusion = BayesianMultimodalFusion(
        adaptive_scaler=AdaptiveTemperatureScaler(t_in=best["t_in"], t_ood=best["t_ood"]),
        policy=EscalationPolicy(entropy_threshold=0.62, modal_kl_threshold=0.25),
        empirical_tables=emp_tables,
        cnn2d_class_prior=best["cnn2d_class_prior"],
        cnn2d_likelihood_power=best["cnn2d_likelihood_power"],
        use_js_divergence=True,
    )
    all_l2 = eval_fusion_on_dataset(val60_items + pool_items, locked_fusion, cnn2d_mode=best["cnn2d_mode"])
    outs_l2 = all_l2["outputs"]
    errors_l2 = [o for o in outs_l2 if o["pred"] != o["gt"]]

    esc_trials = []
    for ent_th in [0.55, 0.58, 0.62, 0.65, 0.68]:
        for js_th in [0.15, 0.20, 0.25, 0.30]:
            esc = [o for o in outs_l2 if o["entropy_total"] > ent_th or o["modal_js"] > js_th]
            err_cov = sum(1 for o in errors_l2 if o["entropy_total"] > ent_th or o["modal_js"] > js_th) / max(len(errors_l2), 1)
            ratio = len(esc) / max(len(outs_l2), 1)
            # 期望升级率落在 15%-35% 之间同时最大化错误捕获率
            in_budget = 1 if (0.12 <= ratio <= 0.35) else 0
            esc_trials.append({
                "entropy_threshold": ent_th,
                "modal_js_threshold": js_th,
                "layer2_escalation_ratio": round(ratio, 4),
                "layer2_error_capture_rate": round(err_cov, 4),
                "n_errors_captured": sum(1 for o in errors_l2 if o["entropy_total"] > ent_th or o["modal_js"] > js_th),
                "n_errors_total": len(errors_l2),
                "_key": (in_budget, round(err_cov, 4), -abs(ratio - 0.25)),
            })
    esc_trials.sort(key=lambda x: x["_key"], reverse=True)
    best_esc = dict(esc_trials[0])
    for x in esc_trials:
        x.pop("_key", None)
    best_esc.pop("_key", None)

    # 额外报告 v7.0 旧启发式参数在相同纯 Layer 2 上的对照分，便于与锁定结果对比
    v70_heur = BayesianMultimodalFusion(
        adaptive_scaler=AdaptiveTemperatureScaler(t_in=0.85, t_ood=1.65),
        policy=EscalationPolicy(entropy_threshold=0.62, modal_kl_threshold=0.25),
        empirical_tables=emp_tables,
        cnn2d_class_prior=[0.50, 0.25, 0.25],
        cnn2d_likelihood_power=0.65,
        use_js_divergence=True,
    )
    h60 = eval_fusion_on_dataset(val60_items, v70_heur, "dominant_flank_v7")
    h300 = eval_fusion_on_dataset(pool_items, v70_heur, "dominant_flank_v7") if pool_items else h60

    return {
        "version": "v7.1_layer2_calibration_provenance",
        "anti_leakage_attestation": {
            "peeking_layer3_or_layer3b": False,
            "calibration_datasets": [
                {"name": "val_internal_60", "n": len(val60_items)},
                {"name": "rft_pool_300", "n": len(pool_items)},
            ],
            "upstream_anchors": {
                "esm2_temp_scaler_val30": esm2_temp_info,
                "bayesian_empirical_params_n": emp_tables.get("n_records"),
                "cnn2d_bppm_dataset_provenance": cnn2d_prior_info,
            },
        },
        "v7_0_heuristic_reference_on_layer2": {
            "params": {"t_in": 0.85, "t_ood": 1.65, "cnn2d_class_prior": [0.50, 0.25, 0.25], "cnn2d_likelihood_power": 0.65},
            "val60": {k: h60[k] for k in ("macro_f1", "per_class_f1", "neg_fpr", "nll")},
            "pool300": {k: h300[k] for k in ("macro_f1", "per_class_f1", "neg_fpr", "nll")},
        },
        "locked_params": {
            "t_in": best["t_in"],
            "t_ood": best["t_ood"],
            "cnn2d_mode": best["cnn2d_mode"],
            "prior_name": best["prior_name"],
            "cnn2d_class_prior": best["cnn2d_class_prior"],
            "cnn2d_likelihood_power": best["cnn2d_likelihood_power"],
            "entropy_threshold": best_esc["entropy_threshold"],
            "modal_js_threshold": best_esc["modal_js_threshold"],
        },
        "locked_layer2_metrics": {
            "val60": {"macro_f1": best["val60_macro_f1"], "neg_fpr": best["val60_neg_fpr"], "nll": best["val60_nll"]},
            "pool300": {"macro_f1": best["pool300_macro_f1"], "neg_fpr": best["pool300_neg_fpr"], "nll": best["pool300_nll"]},
            "escalation_on_layer2": best_esc,
        },
        "top10_fusion_grid": trials[:10],
        "top6_escalation_grid": esc_trials[:6],
    }


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v7.1 Pure Layer 2 Hyperparameter Provenance & Grid Calibration")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    esm2_temp_p = ROOT / "models/esm2_temp_scaler.json"
    emp_p = ROOT / "models/bayesian_empirical_params.json"
    cnn2d_ds_p = ROOT / "data/v5_train/cnn2d_bppm_dataset.jsonl"

    esm2_temp_info = json.loads(esm2_temp_p.read_text(encoding="utf-8")) if esm2_temp_p.exists() else {"temperature": 0.85}
    emp_tables = json.loads(emp_p.read_text(encoding="utf-8")) if emp_p.exists() else {}
    cnn2d_prior_info = compute_empirical_cnn2d_prior(cnn2d_ds_p)

    val60_items, pool_items, oos_info = load_layer2_calibration_sets(exclude_cnn2d_train=True)
    if not val60_items:
        raise RuntimeError("Missing Layer 2 calibration cache (results/v6_cache/v6_evidence_val60_full.json)")

    res = run_layer2_calibration(val60_items, pool_items, emp_tables, esm2_temp_info, cnn2d_prior_info)
    res["anti_leakage_attestation"]["cnn2d_out_of_sample_filter"] = oos_info
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[v7.1 Calibration DONE] peeking_layer3_or_layer3b=False")
    print("Locked params:", json.dumps(res["locked_params"], ensure_ascii=False))
    print("Locked Layer 2 metrics:", json.dumps(res["locked_layer2_metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
