"""
Layer 3 金标准 0-based 坐标与文献 RNA 序列 100% 一致性自检脚本（v3.1）。
用途：在任何评测或防泄露审计前，验证金标准表中的每条阳性位点按
`contig_id + 0-based [rna_start, rna_end) + strand (+/-)` 切片（负链反向互补）后，
与论文公布的 ωRNA / bridge RNA 序列 100% 逐碱基一致，彻底消灭 0-based/1-based 或正负链手抄错误。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

REQUIRED_COLS = {
    "locus_id",
    "contig_id",
    "strand",
    "family",
    "is_valid_is",
    "rna_start",
    "rna_end",
    "expected_rna_seq",
}


def load_contigs(fasta_path: str | None, fasta_dir: str | None) -> dict[str, str]:
    """加载单 FASTA 或目录下全部 FASTA 文件的 contig 序列映射。"""
    contigs: dict[str, str] = {}
    files: list[Path] = []
    if fasta_path:
        files.append(Path(fasta_path))
    if fasta_dir:
        for ext in ("*.fa", "*.fna", "*.fasta"):
            files.extend(sorted(Path(fasta_dir).glob(ext)))
    for fp in files:
        for rec in SeqIO.parse(str(fp), "fasta"):
            contigs[rec.id] = str(rec.seq).upper()
    return contigs


def parse_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "y")


def validate_gold_standard(table_path: str, contigs: dict[str, str]) -> dict:
    sep = "\t" if table_path.endswith(".tsv") else ","
    df = pd.read_csv(table_path, sep=sep)
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"金标准表缺少必要列：{sorted(missing)}")

    total = len(df)
    pos_checked = 0
    neg_count = 0
    failures: list[dict] = []

    for idx, row in df.iterrows():
        lid = str(row["locus_id"])
        is_valid = parse_bool(row["is_valid_is"])
        if not is_valid:
            neg_count += 1
            continue

        pos_checked += 1
        cid = str(row["contig_id"])
        strand = str(row["strand"]).strip()
        if cid not in contigs:
            failures.append({"locus_id": lid, "row": int(idx), "reason": f"contig_id '{cid}' 不存在"})
            continue
        if strand not in ("+", "-"):
            failures.append({"locus_id": lid, "row": int(idx), "reason": f"非法 strand: {strand!r}"})
            continue
        try:
            s = int(row["rna_start"])
            e = int(row["rna_end"])
        except (TypeError, ValueError):
            failures.append({"locus_id": lid, "row": int(idx), "reason": "rna_start/rna_end 非整数"})
            continue

        seq_genome = contigs[cid]
        if not (0 <= s < e <= len(seq_genome)):
            failures.append({
                "locus_id": lid,
                "row": int(idx),
                "reason": f"坐标 [{s}, {e}) 越界 (contig_len={len(seq_genome)})",
            })
            continue

        sliced = seq_genome[s:e]
        if strand == "-":
            sliced = str(Seq(sliced).reverse_complement())
        sliced_rna = sliced.replace("T", "U")

        expected_raw = "" if pd.isna(row["expected_rna_seq"]) else str(row["expected_rna_seq"]).strip()
        expected_rna = expected_raw.upper().replace("T", "U")
        if not expected_rna:
            failures.append({"locus_id": lid, "row": int(idx), "reason": "阳性位点缺少 expected_rna_seq"})
            continue

        if sliced_rna != expected_rna:
            failures.append({
                "locus_id": lid,
                "row": int(idx),
                "reason": "切片序列与文献 expected_rna_seq 不一致",
                "sliced_len": len(sliced_rna),
                "expected_len": len(expected_rna),
                "sliced_head": sliced_rna[:25],
                "expected_head": expected_rna[:25],
            })

    return {
        "table": table_path,
        "total_rows": total,
        "positives_checked": pos_checked,
        "negatives_count": neg_count,
        "passed_all": len(failures) == 0,
        "failure_count": len(failures),
        "failures": failures,
    }


def main():
    parser = argparse.ArgumentParser(description="校验 Layer 3 金标准 0-based 坐标切片与文献序列 100% 一致")
    parser.add_argument("--table", required=True, help="金标准坐标表 (.tsv 或 .csv)")
    parser.add_argument("--fasta", default=None, help="合并后的金标准基因组 FASTA")
    parser.add_argument("--fasta_dir", default=None, help="或包含多条金标准 FASTA 的目录")
    parser.add_argument("--report_out", default=None, help="可选：输出 JSON 审计报告路径")
    args = parser.parse_args()

    if not args.fasta and not args.fasta_dir:
        parser.error("必须至少提供 --fasta 或 --fasta_dir 之一")

    contigs = load_contigs(args.fasta, args.fasta_dir)
    if not contigs:
        print("[ERROR] 未加载到任何 contig 序列。", file=sys.stderr)
        sys.exit(1)

    report = validate_gold_standard(args.table, contigs)
    if args.report_out:
        Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(0 if report["passed_all"] else 1)


if __name__ == "__main__":
    main()
