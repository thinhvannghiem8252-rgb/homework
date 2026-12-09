"""
IS-RNA-Scout v5.0 — 跨模态自进化发现飞轮（四重正交门控 + 快路径原型库 + 慢路径回放微调）
严格防漂移与防遗忘设计：
1) FourGateOrthogonalFilter：必须同时通过 [催化基序 + 物理边界/IR + 2D CNN/折叠 + 双脑共识 + Layer3 零重叠] 才准入池；
2) FastPrototypeBank：新确认 1 条酶即刻写入余弦向量原型库，零权重修改、秒级召回同分支新成员；
3) MicroBatchReplayManager：攒够微批后与原始回放池 + 困难阴性混训，仅在固定 Hold-out 不掉点时批准上线。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class FlywheelThresholds:
    min_cnn2d_valid_prob: float = 0.85
    min_posterior_conf: float = 0.80
    min_batch_for_retrain: int = 30


class FourGateOrthogonalFilter:
    def __init__(self, thresholds: FlywheelThresholds | None = None):
        self.th = thresholds or FlywheelThresholds()

    def evaluate_candidate(self, record: dict[str, Any]) -> tuple[bool, list[str]]:
        """对 Agent 发现的新候选执行四重正交准入审查。"""
        reasons: list[str] = []

        # Gate 1: 蛋白催化基序完整
        if not record.get("dedd_motif_ok", False):
            reasons.append("FAIL_GATE1_NO_DEDD_MOTIF")

        # Gate 2: 物理边界与 Verifier 零报错通过
        ver_passed = bool(record.get("verifier_passed", False))
        has_strong_boundary = bool(record.get("empty_site_hits", 0) > 0) or (
            bool(record.get("ir_found", False)) and int(record.get("ir_mismatches", 2)) <= 1
        ) or (float(record.get("cnn1d_score", 0.0)) >= 0.75)
        if not (ver_passed and has_strong_boundary):
            reasons.append("FAIL_GATE2_WEAK_BOUNDARY_OR_VERIFIER")

        # Gate 3: 2D BPPM CNN 折叠置信度 + 双脑共识
        cnn2d_valid = 1.0 - float((record.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0))
        if cnn2d_valid < self.th.min_cnn2d_valid_prob:
            reasons.append(f"FAIL_GATE3_CNN2D_LOW({cnn2d_valid:.3f})")
        if not record.get("dual_brain_consensus", False):
            reasons.append("FAIL_GATE3_NO_DUAL_BRAIN_CONSENSUS")
        if float(record.get("posterior_conf", 0.0)) < self.th.min_posterior_conf:
            reasons.append("FAIL_GATE3_LOW_POSTERIOR")

        # Gate 4: 严禁与 Layer 3 盲测金标准重叠
        if bool(record.get("overlaps_layer3", True)):
            reasons.append("FAIL_GATE4_LAYER3_LEAKAGE")

        return len(reasons) == 0, reasons


class FastPrototypeBank:
    """快路径：无参余弦原型记忆库（每发现 1 条高置信新酶即刻生效，零遗忘）。"""

    def __init__(self):
        self.ids: list[str] = []
        self.labels: list[str] = []
        self.vecs: list[np.ndarray] = []

    def add(self, protein_id: str, label: str, embedding: np.ndarray) -> None:
        v = np.asarray(embedding, dtype=np.float32)
        v = v / (np.linalg.norm(v) + 1e-8)
        self.ids.append(protein_id)
        self.labels.append(label)
        self.vecs.append(v)

    def query(self, embedding: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.vecs:
            return []
        q = np.asarray(embedding, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)
        mat = np.stack(self.vecs, axis=0)
        sims = mat @ q
        order = np.argsort(sims)[::-1][:top_k]
        return [
            {"protein_id": self.ids[i], "label": self.labels[i], "cosine_sim": round(float(sims[i]), 4)}
            for i in order
        ]


def regression_gate_approved(old_holdout: dict[str, float], new_holdout: dict[str, float], max_drop: float = 0.01) -> bool:
    """慢路径上线门控：老家族 Macro-F1 降幅 <= 1%、困难阴性 FPR 不上升、且未知分支 Recall 提升。"""
    f1_ok = new_holdout["old_macro_f1"] >= old_holdout["old_macro_f1"] - max_drop
    fpr_ok = new_holdout["hard_neg_fpr"] <= old_holdout["hard_neg_fpr"] + 1e-6
    gain_ok = new_holdout["unseen_clade_recall"] > old_holdout["unseen_clade_recall"]
    return bool(f1_ok and fpr_ok and gain_ok)
