# -*- coding: utf-8 -*-
"""run_ablation_extra.py — 补充消融实验：在 7x7,K=4 上使用更大样本、更短时限，
以减少每对局组仅 1 局时的随机波动。

输出 ablation_extra.json。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import run_experiments as R

HERE = Path(__file__).resolve().parent


def main() -> int:
    started = time.perf_counter()
    result = R.run_ablation(7, 4, 8, 0.3, seed=777)
    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": "7x7,K=4",
        "time_limit": 0.3,
        "games_per_side_per_variant": 8,
        "total_seconds": time.perf_counter() - started,
    }
    with open(HERE / "ablation_extra.json", "w", encoding="utf-8") as handle:
        json.dump({"meta": meta, "ablation": result}, handle,
                  ensure_ascii=False, indent=2)
    print("ABLATION_EXTRA_DONE total=%.1fs" % meta["total_seconds"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
