"""
Stage 1: IS-RNA-Scout v6.1 方案 A+ — 1,000+ 跨门原核完整基因组流式建库与内存安全 minimap2 索引。

设计要点：
1. 目录严格隔离：仅写入 data/ncbi_scale_1000/，绝不触碰 data/ncbi_compact_db/、data/gold_standard/、models/ 与既有 results/v6_1_*。
2. 深度 + 广度混合抽样（42 个跨门原核属 = 8 古菌属 + 34 细菌属）：
   - 20 个高丰度核心细菌属采用“种内多菌株深度抽样”（每属优先选 2–3 个代表种 × 每种 8–12 株 Complete Genome），
     保障种内 ANI > 95%，从而在 Stage 3 稳定捕获真实空位（empty_site_hits >= 1）与双环 TPN >= 28 bp；
   - 22 个跨门广度属（8 古菌属 + 14 跨门/极端环境细菌属）覆盖最大进化跨度，提升跨门/远源新变体发现率。
3. 磁盘与内存护栏：
   - 直接流式解析 NCBI RefSeq assembly_summary.txt（不落地完整 150 MB 文本）；
   - 并发下载每个基因组 .fna.gz，归一化 80 列 FASTA 追加至 scale_db.fa 后立即删除 .fna.gz；
   - minimap2 强制使用 -I 1.5G（在 15 GiB RAM 主机上将建索引峰值内存压在 ~6–8 GiB，彻底杜绝 OOM）。
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data/ncbi_scale_1000"
RAW_DIR = OUT_DIR / "raw_tmp"
FA_PATH = OUT_DIR / "scale_db.fa"
FAI_PATH = OUT_DIR / "scale_db.fa.fai"
MMI_PATH = OUT_DIR / "scale_db.mmi"
META_PATH = OUT_DIR / "scale_1000_metadata.tsv"
SUMMARY_PATH = OUT_DIR / "scale_1000_summary.json"

# 20 个核心细菌属：采用“种内多株深度”抽样（每代表种 8–12 株，专攻真实空位双环 TPN >= 28）
DEPTH_BACTERIA_GENERA = [
    "Escherichia", "Klebsiella", "Pseudomonas", "Acinetobacter", "Salmonella",
    "Bacillus", "Streptomyces", "Mycobacterium", "Staphylococcus", "Enterococcus",
    "Vibrio", "Burkholderia", "Xanthomonas", "Ralstonia", "Bacteroides",
    "Clostridioides", "Streptococcus", "Neisseria", "Listeria", "Lactobacillus",
]

# 14 个跨门广度/极端环境细菌属
BREADTH_BACTERIA_GENERA = [
    "Deinococcus", "Thermus", "Synechocystis", "Nostoc", "Geobacter",
    "Desulfovibrio", "Caulobacter", "Rhizobium", "Bradyrhizobium", "Corynebacterium",
    "Bifidobacterium", "Campylobacter", "Flavobacterium", "Helicobacter",
]

# 8 个跨门古菌属（覆盖 Crenarchaeota / Euryarchaeota / Halobacteria / Methanogens / Thermococci）
ARCHAEA_GENERA = [
    "Sulfolobus", "Saccharolobus", "Haloferax", "Halorubrum",
    "Haloarcula", "Methanosarcina", "Thermococcus", "Methanococcus",
]

ALL_GENERA_SET = set(DEPTH_BACTERIA_GENERA + BREADTH_BACTERIA_GENERA + ARCHAEA_GENERA)
DEPTH_SET = set(DEPTH_BACTERIA_GENERA)
ARCHAEA_SET = set(ARCHAEA_GENERA)

MAX_PER_GENUS = 25
TARGET_TOTAL_MAX = 1050
MAX_GENOME_BP = 11_000_000  # 排除超大低密度异常基因组以控制 FASTA 总大小 < 5 GB


def stream_refseq_summary(url: str, domain_label: str) -> dict[str, list[dict[str, str]]]:
    """流式读取 NCBI RefSeq assembly_summary.txt，仅保留目标 42 属的 Complete Genome。"""
    print(f"[SUMMARY] Streaming {domain_label}: {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "IS-RNA-Scout/6.1"})
    by_genus: dict[str, list[dict[str, str]]] = defaultdict(list)
    n_lines = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            n_lines += 1
            if raw_line.startswith(b"#"):
                continue
            parts = raw_line.decode("utf-8", errors="ignore").rstrip("\r\n").split("\t")
            if len(parts) < 20:
                continue
            asm = parts[0]
            version_status = parts[10]
            asm_level = parts[11]
            if version_status != "latest" or asm_level != "Complete Genome":
                continue
            org = parts[7]
            toks = org.split()
            if not toks:
                continue
            genus = toks[0].strip("[]'")
            if genus not in ALL_GENERA_SET:
                continue
            ftp_path = parts[19].strip()
            if not ftp_path or ftp_path == "na":
                continue
            # 解析种名（Genus species）
            species = f"{genus} {toks[1]}" if len(toks) >= 2 else genus
            refseq_cat = parts[4]
            genome_size = 0
            if len(parts) > 25 and parts[25].isdigit():
                genome_size = int(parts[25])
            if genome_size > MAX_GENOME_BP:
                continue
            by_genus[genus].append({
                "assembly": asm,
                "domain": domain_label,
                "genus": genus,
                "species": species,
                "organism": org,
                "refseq_category": refseq_cat,
                "ftp_path": ftp_path.replace("ftp://", "https://"),
                "genome_size": str(genome_size),
                "seq_rel_date": parts[14] if len(parts) > 14 else "",
            })
    total_matched = sum(len(v) for v in by_genus.values())
    print(f"[SUMMARY DONE] {domain_label}: scanned {n_lines:,} rows -> matched {total_matched:,} Complete Genomes across {len(by_genus)} target genera.", flush=True)
    return by_genus


def select_balanced_genomes(by_genus: dict[str, list[dict[str, str]]]) -> list[dict[str, str]]:
    """
    混合深度 + 广度抽样策略：
    - 20 个高丰度核心属（DEPTH_SET）：按种内菌株数降序挑前 2–3 个代表种，每种取 8–12 株（上限 25 株/属），
      极大提高种内同源空位（empty_site_hits >= 1）检出率；
    - 22 个跨门广度属（8 古菌 + 14 细菌）：优先覆盖不同物种（先每物种 2–3 株保证小范围空位+最大多样性），上限 25 株/属。
    """
    selected: list[dict[str, str]] = []
    seen_asm: set[str] = set()

    def sort_key(r: dict[str, str]) -> tuple[int, str, str]:
        # 优先 reference/representative，其次按发布日期新旧与 accession 稳定排序
        cat_rank = 0 if "reference" in r["refseq_category"] else (1 if "representative" in r["refseq_category"] else 2)
        return (cat_rank, r["seq_rel_date"], r["assembly"])

    for genus in ARCHAEA_GENERA + DEPTH_BACTERIA_GENERA + BREADTH_BACTERIA_GENERA:
        pool = [r for r in by_genus.get(genus, []) if r["assembly"] not in seen_asm]
        if not pool:
            print(f"  [WARN] Genus {genus}: 0 Complete Genomes found", flush=True)
            continue
        by_sp: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in pool:
            by_sp[r["species"]].append(r)
        for sp in by_sp:
            by_sp[sp].sort(key=sort_key)

        chosen: list[dict[str, str]] = []
        if genus in DEPTH_SET:
            # 深度优先：按菌株数从多到少选出最富集的 2–3 个种，每种最多 10 株（保证种内多株空位！）
            sp_ranked = sorted(by_sp.keys(), key=lambda s: (-len(by_sp[s]), s))
            for sp in sp_ranked:
                if len(chosen) >= MAX_PER_GENUS:
                    break
                take = min(10, MAX_PER_GENUS - len(chosen), len(by_sp[sp]))
                chosen.extend(by_sp[sp][:take])
        else:
            # 广度优先（但同种最多先取 3 株兼顾种内空位）：轮转遍历该属全部物种
            sp_ranked = sorted(by_sp.keys(), key=lambda s: (-len(by_sp[s]), s))
            for round_cap in (2, 4, 8, 25):
                for sp in sp_ranked:
                    if len(chosen) >= MAX_PER_GENUS:
                        break
                    already = sum(1 for c in chosen if c["species"] == sp)
                    need = min(round_cap - already, MAX_PER_GENUS - len(chosen), len(by_sp[sp]) - already)
                    if need > 0:
                        chosen.extend(by_sp[sp][already : already + need])

        for c in chosen:
            seen_asm.add(c["assembly"])
            selected.append(c)

    return selected[:TARGET_TOTAL_MAX]


def download_one_genome(rec: dict[str, str]) -> tuple[dict[str, str], Path | None, str]:
    """下载单个基因组的 _genomic.fna.gz 到临时目录（带 3 次指数退避重试）。"""
    asm = rec["assembly"]
    ftp = rec["ftp_path"].rstrip("/")
    base = ftp.split("/")[-1]
    url = f"{ftp}/{base}_genomic.fna.gz"
    out_gz = RAW_DIR / f"{asm}.fna.gz"

    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "IS-RNA-Scout/6.1"})
            with urllib.request.urlopen(req, timeout=45) as resp, out_gz.open("wb") as fh:
                shutil.copyfileobj(resp, fh, length=262144)
            if out_gz.stat().st_size > 1000:
                return rec, out_gz, "OK"
        except Exception as exc:
            if out_gz.exists():
                out_gz.unlink(missing_ok=True)
            if attempt == 2:
                return rec, None, str(exc)[:120]
            time.sleep(1.5 * (2 ** attempt))
    return rec, None, "FAILED"


def append_gz_to_normalized_fasta(gz_path: Path, asm: str, fa_handle) -> tuple[int, int]:
    """解压单个 .fna.gz，归一化为标准 80 列 FASTA 追加写入 scale_db.fa，并立即删除 .fna.gz。"""
    n_contigs = 0
    total_bp = 0
    cur_header: str | None = None
    buf: list[str] = []

    def flush_record():
        nonlocal n_contigs, total_bp
        if cur_header is None:
            return
        seq = "".join(buf).upper()
        if not seq:
            return
        n_contigs += 1
        total_bp += len(seq)
        fa_handle.write(f">{asm}|{cur_header}\n")
        for i in range(0, len(seq), 80):
            fa_handle.write(seq[i : i + 80] + "\n")

    try:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as gf:
            for line in gf:
                if line.startswith(">"):
                    flush_record()
                    cur_header = line[1:].strip().split()[0]
                    buf = []
                else:
                    s = line.strip()
                    if s:
                        buf.append(s)
            flush_record()
    finally:
        gz_path.unlink(missing_ok=True)
    return n_contigs, total_bp


def build_fai_index(fa_path: Path, fai_path: Path) -> int:
    """生成与 samtools faidx 完全兼容的 .fai 索引（无需外部 samtools 依赖）。"""
    samtools = shutil.which("samtools")
    if samtools:
        subprocess.run([samtools, "faidx", str(fa_path)], check=True)
        return sum(1 for _ in fai_path.open("r", encoding="utf-8"))

    # 纯 Python 高速生成标准 5 列 .fai（name, length, offset, linebases, linewidth）
    n_rec = 0
    with fa_path.open("rb") as fh, fai_path.open("w", encoding="utf-8") as out:
        name: str | None = None
        seq_len = 0
        offset = 0
        line_bases = 0
        line_width = 0
        pos = 0
        for raw in fh:
            rlen = len(raw)
            if raw.startswith(b">"):
                if name is not None:
                    out.write(f"{name}\t{seq_len}\t{offset}\t{line_bases}\t{line_width}\n")
                    n_rec += 1
                name = raw[1:].decode("utf-8", errors="ignore").strip().split()[0]
                seq_len = 0
                offset = pos + rlen
                line_bases = 0
                line_width = 0
            else:
                stripped = raw.rstrip(b"\r\n")
                blen = len(stripped)
                if blen > 0:
                    if line_bases == 0:
                        line_bases = blen
                        line_width = rlen
                    seq_len += blen
            pos += rlen
        if name is not None:
            out.write(f"{name}\t{seq_len}\t{offset}\t{line_bases}\t{line_width}\n")
            n_rec += 1
    return n_rec


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 支持断点续传：读取已写入的 assembly 清单
    done_asms: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if META_PATH.exists() and FA_PATH.exists():
        lines = META_PATH.read_text(encoding="utf-8").splitlines()
        if len(lines) > 1:
            hdr = lines[0].split("\t")
            for ln in lines[1:]:
                if not ln.strip():
                    continue
                vals = ln.split("\t")
                row = dict(zip(hdr, vals))
                done_asms.add(row["assembly"])
                existing_rows.append(row)
        print(f"[RESUME] Found {len(done_asms)} already-merged genomes in {FA_PATH}", flush=True)

    # Step 1: 流式拉取 Archaea + Bacteria RefSeq Complete Genome 索引
    by_genus: dict[str, list[dict[str, str]]] = defaultdict(list)
    for dom, url in [
        ("archaea", "https://ftp.ncbi.nlm.nih.gov/genomes/refseq/archaea/assembly_summary.txt"),
        ("bacteria", "https://ftp.ncbi.nlm.nih.gov/genomes/refseq/bacteria/assembly_summary.txt"),
    ]:
        part = stream_refseq_summary(url, dom)
        for g, lst in part.items():
            by_genus[g].extend(lst)

    selected = select_balanced_genomes(by_genus)
    print(f"[SELECTED] Target {len(selected)} genomes across {len({r['genus'] for r in selected})} genera "
          f"(Archaea={sum(1 for r in selected if r['domain']=='archaea')}, "
          f"Bacteria={sum(1 for r in selected if r['domain']=='bacteria')})", flush=True)

    todo = [r for r in selected if r["assembly"] not in done_asms]
    print(f"[DOWNLOAD] Pending downloads: {len(todo)} (8 parallel workers, streaming append + instant gz cleanup)", flush=True)

    meta_cols = ["assembly", "domain", "genus", "species", "organism", "sampling_mode", "n_contigs", "total_bp"]
    write_header = not META_PATH.exists() or META_PATH.stat().st_size == 0

    n_ok = len(existing_rows)
    n_fail = 0
    with FA_PATH.open("a", encoding="utf-8") as fa_fh, META_PATH.open("a", encoding="utf-8") as meta_fh:
        if write_header:
            meta_fh.write("\t".join(meta_cols) + "\n")
            meta_fh.flush()

        # 分批并发（每批 32 个），防止临时目录堆积任何多余压缩包
        batch_sz = 32
        for b_idx in range(0, len(todo), batch_sz):
            batch = todo[b_idx : b_idx + batch_sz]
            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(download_one_genome, r) for r in batch]
                for fut in as_completed(futs):
                    rec, gz_p, status = fut.result()
                    if gz_p is None:
                        n_fail += 1
                        continue
                    try:
                        n_ctg, n_bp = append_gz_to_normalized_fasta(gz_p, rec["assembly"], fa_fh)
                        if n_ctg == 0 or n_bp < 100_000:
                            n_fail += 1
                            continue
                        mode = "depth_intra_species" if rec["genus"] in DEPTH_SET else ("archaea_breadth" if rec["domain"] == "archaea" else "bacteria_breadth")
                        row = {
                            "assembly": rec["assembly"],
                            "domain": rec["domain"],
                            "genus": rec["genus"],
                            "species": rec["species"],
                            "organism": rec["organism"].replace("\t", " "),
                            "sampling_mode": mode,
                            "n_contigs": str(n_ctg),
                            "total_bp": str(n_bp),
                        }
                        meta_fh.write("\t".join(row[c] for c in meta_cols) + "\n")
                        existing_rows.append(row)
                        n_ok += 1
                    except Exception:
                        n_fail += 1
            fa_fh.flush()
            meta_fh.flush()
            fa_gb = FA_PATH.stat().st_size / (1024 ** 3)
            print(f"  [PROGRESS] merged={n_ok}/{len(selected)} (fail={n_fail}) | scale_db.fa={fa_gb:.2f} GiB | elapsed={time.time()-t0:.0f}s", flush=True)

    # 清理临时目录
    shutil.rmtree(RAW_DIR, ignore_errors=True)

    # Step 2: 构建 .fai 索引
    print("[INDEX] Building .fai index...", flush=True)
    n_fai = build_fai_index(FA_PATH, FAI_PATH)
    print(f"[INDEX] Built {FAI_PATH} ({n_fai:,} contigs)", flush=True)

    # Step 3: 构建内存安全 minimap2 索引（强制 -I 1.5G 保护 15 GiB RAM 主机！）
    mm2 = shutil.which("minimap2")
    if not mm2:
        raise RuntimeError("minimap2 not found on PATH!")
    print(f"[INDEX] Building memory-safe minimap2 index (-I 1.5G -x asm10 -t 4) -> {MMI_PATH}...", flush=True)
    t_mmi = time.time()
    subprocess.run([mm2, "-I", "1.5G", "-x", "asm10", "-t", "4", "-d", str(MMI_PATH), str(FA_PATH)], check=True)
    mmi_sec = round(time.time() - t_mmi, 1)

    # 汇总统计
    dom_cnt = Counter(r["domain"] for r in existing_rows)
    gen_cnt = Counter(r["genus"] for r in existing_rows)
    sp_cnt = Counter(r["species"] for r in existing_rows)
    multi_strain_sp = {sp: c for sp, c in sp_cnt.items() if c >= 5}
    fa_gib = round(FA_PATH.stat().st_size / (1024 ** 3), 3)
    mmi_gib = round(MMI_PATH.stat().st_size / (1024 ** 3), 3)
    disk_usage = shutil.disk_usage(OUT_DIR)
    free_gib = round(disk_usage.free / (1024 ** 3), 2)

    summary = {
        "stage": "Stage 1: Build NCBI Scale-1000 Cross-Phylum Complete Genome DB (Plan A+)",
        "total_genomes": len(existing_rows),
        "failed_downloads": n_fail,
        "domain_counts": dict(dom_cnt),
        "genera_covered": len(gen_cnt),
        "top_genera": dict(gen_cnt.most_common(15)),
        "archaea_genera_counts": {g: gen_cnt.get(g, 0) for g in ARCHAEA_GENERA},
        "total_species": len(sp_cnt),
        "species_with_ge5_strains_for_empty_sites": len(multi_strain_sp),
        "genomes_in_ge5_strain_species": sum(multi_strain_sp.values()),
        "total_contigs": n_fai,
        "total_bp": sum(int(r["total_bp"]) for r in existing_rows),
        "scale_db_fa_gib": fa_gib,
        "scale_db_mmi_gib": mmi_gib,
        "total_scale_dir_gib": round(fa_gib + mmi_gib, 3),
        "minimap2_index_flags": "-I 1.5G -x asm10 -t 4",
        "minimap2_index_sec": mmi_sec,
        "remaining_free_disk_gib": free_gib,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== STAGE 1 SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
