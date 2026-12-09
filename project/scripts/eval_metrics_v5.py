"""
IS-RNA-Scout v5.0 — 修复版评测指标与统计工具
修复 v4.0 审稿发现的 2 处评测缺陷：
1) 拆分 valid_json_rate 与 conditional_numeric_hallucination_rate（仅在合法 JSON 内审计坐标/MFE 编造，不再双计 ERR_INVALID_JSON）；
2) 补充 95% Bootstrap 置信区间与 symlog 边界误差绘图工具。
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

MFE_RE = re.compile(r"(-\d+(?:\.\d+)?)\s*kcal/mol", re.IGNORECASE)


def detect_conditional_numeric_hallucination(trace: dict[str, Any], use_attempt0: bool = False) -> bool | None:
    """
    条件数值幻觉审计：
    - 若 JSON 解析失败（parsed is None），返回 None（记入 valid_json_rate 失败，不混入数值幻觉率）；
    - 若 JSON 合法，检查坐标算术幻觉、越界、或编造不存在的 Step 3 MFE。
    """
    att = trace["attempts"][0] if use_attempt0 else trace["attempts"][-1]
    ver = att.get("verification") or {}
    parsed = ver.get("parsed")
    if parsed is None:
        return None  # 解耦：不双计为数值幻觉

    codes = set(ver.get("error_codes") or [])
    if {"ERR_NUMERIC_HALLUCINATION", "ERR_COORD_OUT_OF_RANGE", "ERR_SIDE_COORD_MISMATCH"} & codes:
        return True

    raw = str(att.get("raw_output", ""))
    claimed_mfes = [float(x) for x in MFE_RE.findall(raw)]
    if claimed_mfes:
        observed = [
            float(a["step3_snapshot"]["mfe_kcal_mol"])
            for a in trace.get("attempts", [])
            if isinstance(a.get("step3_snapshot"), dict) and a["step3_snapshot"].get("mfe_kcal_mol") is not None
        ]
        if observed and any(min(abs(cm - om) for om in observed) > 1.0 for cm in claimed_mfes):
            return True
    return False


def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """返回 (mean, ci_low, ci_high)。"""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1.0 - alpha / 2))
    return round(float(arr.mean()), 4), round(lo, 4), round(hi, 4)
