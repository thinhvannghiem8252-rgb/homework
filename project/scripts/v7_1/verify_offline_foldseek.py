"""
IS-RNA-Scout v7.1 任务三（基建）：离线 Foldseek + 本地 PDB 结构数据库验证脚本。

在远程服务器离线环境下对超远源系统 S1K_01157（<30% 一致性）与高置信系统 L2_01230 执行
foldseek easy-search，彻底替代不稳定的在线 Web API，导出 Top-3 3D 结构命中至 JSON。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BIN = ROOT / "data/foldseek_db/bin/foldseek"
DEFAULT_DB = ROOT / "data/foldseek_db/pdb"
DEFAULT_OUT = ROOT / "results/v7_1_eval/offline_foldseek_hits.json"

TARGETS = [
    {
        "locus_id": "S1K_01157",
        "description": "超远源古菌/低序列一致系统 (<30% pident)",
        "structure_path": ROOT / "results/v6_1_scale_1000/af3/outputs/s1k_s1k_01157/s1k_s1k_01157_model.cif",
    },
    {
        "locus_id": "L2_01230",
        "description": "代表性 IS110/IS1111 跨物种发现系统",
        "structure_path": ROOT / "results/v6_1_af3/outputs/af3_l2_01230/af3_l2_01230_model.cif",
    },
]

FORMAT_COLS = [
    "query",
    "target",
    "fident",
    "alnlen",
    "evalue",
    "bits",
    "prob",
    "alntmscore",
    "qtmscore",
    "ttmscore",
    "qcov",
    "tcov",
]


def parse_foldseek_tsv(tsv_path: Path, top_k: int = 3) -> list[dict[str, Any]]:
    """解析 Foldseek easy-search TSV 输出，按 E-value 升序、BitScore 降序返回 Top-K 命中。"""
    if not tsv_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for ln in tsv_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split("\t")
        if len(parts) < len(FORMAT_COLS):
            continue
        rec: dict[str, Any] = {}
        for col, val in zip(FORMAT_COLS, parts):
            if col in ("query", "target"):
                rec[col] = val
            elif col in ("alnlen", "bits"):
                try:
                    rec[col] = int(float(val))
                except Exception:
                    rec[col] = val
            else:
                try:
                    rec[col] = float(val)
                except Exception:
                    rec[col] = val
        rows.append(rec)

    rows.sort(key=lambda r: (float(r.get("evalue", 1e9)), -float(r.get("bits", 0))))
    return rows[:top_k]


def run_offline_foldseek_search(
    foldseek_bin: Path,
    db_prefix: Path,
    query_struct: Path,
    top_k: int = 3,
    threads: int = 8,
) -> list[dict[str, Any]]:
    if not foldseek_bin.exists():
        raise FileNotFoundError(f"Offline Foldseek binary not found: {foldseek_bin}")
    if not Path(str(db_prefix) + ".dbtype").exists() and not db_prefix.exists():
        raise FileNotFoundError(f"Offline Foldseek DB not found: {db_prefix}")
    if not query_struct.exists():
        raise FileNotFoundError(f"Query AF3 structure file not found: {query_struct}")

    with tempfile.TemporaryDirectory(prefix="fs_v71_") as td:
        td_p = Path(td)
        out_tsv = td_p / "hits.tsv"
        tmp_work = td_p / "tmp"
        cmd = [
            str(foldseek_bin),
            "easy-search",
            str(query_struct),
            str(db_prefix),
            str(out_tsv),
            str(tmp_work),
            "--threads",
            str(threads),
            "--max-seqs",
            "200",
            "--format-output",
            ",".join(FORMAT_COLS),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return parse_foldseek_tsv(out_tsv, top_k=top_k)


def main():
    parser = argparse.ArgumentParser(description="Verify offline Foldseek + PDB DB on S1K_01157 and L2_01230")
    parser.add_argument("--foldseek_bin", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    ver_proc = subprocess.run([str(args.foldseek_bin), "version"], capture_output=True, text=True, check=True)
    fs_ver = ver_proc.stdout.strip()

    results: dict[str, Any] = {
        "foldseek_version": fs_ver,
        "db_prefix": str(args.db),
        "format_columns": FORMAT_COLS,
        "targets": {},
    }
    for t in TARGETS:
        lid = t["locus_id"]
        hits = run_offline_foldseek_search(
            foldseek_bin=args.foldseek_bin,
            db_prefix=args.db,
            query_struct=t["structure_path"],
            top_k=3,
            threads=args.threads,
        )
        results["targets"][lid] = {
            "description": t["description"],
            "structure_path": str(t["structure_path"]),
            "n_hits_returned": len(hits),
            "top3_hits": hits,
        }
        print(f"[Offline Foldseek] {lid}: {len(hits)} hits returned")
        for idx, h in enumerate(hits, 1):
            print(
                f"  #{idx}: target={h['target']} | evalue={h['evalue']:.3e} | bits={h['bits']} | "
                f"prob={h['prob']:.3f} | qTM={h['qtmscore']:.4f} | tTM={h['ttmscore']:.4f} | fident={h['fident']:.3f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Offline Foldseek SAVED] -> {args.out}")


if __name__ == "__main__":
    main()
