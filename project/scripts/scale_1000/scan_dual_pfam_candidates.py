"""
Stage 2: IS-RNA-Scout v6.1 方案 A+ — 1,000+ 跨门原核基因组双 Pfam 前置快筛（含超远源单域探针副轨）。

设计要点：
1. 内存安全：按 genome (assembly) 流式分块读取 data/ncbi_scale_1000/scale_db.fa，绝不把 4.5 GB FASTA 全载入内存；
   使用 4 进程并行（适配云主机 4 vCPU + 15 GiB RAM）。
2. 全量记录统计：完整统计全库总 HMMER 命中数（PF01548-only / PF02371-only / Dual-Pfam）。
3. 主轨（高纯度双域完整 ORF）：仅保留同时命中 PF01548 (DEDD_Tnp_IS110) + PF02371 (Transposase_20)
   且 aa_len >= 280 的完整双域候选，切取前后 ±2,000 bp 侧翼输出至：
     - data/ncbi_scale_1000/scale_dual_candidates.{tsv,fna,faa}
4. 方案 A+ 副轨（超远源单域强信号探针）：额外单独输出单域极强命中（best_e <= 1e-10 且 aa_len >= 280，
   不混入主轨）至：
     - data/ncbi_scale_1000/scale_remote_probe_candidates.{tsv,fna,faa}
   用于 Stage 3 检验 1,000+ 基因组中是否存在 BLASTP < 30% 且 AF3 三维结构确证的真·超远源单域折叠。
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import pyhmmer
import pyrodigal
from Bio.Seq import Seq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v5_benchmark import HMM_PATH

SCALE_DIR = ROOT / "data/ncbi_scale_1000"
OUT_RES_DIR = ROOT / "results/v6_1_scale_1000"
FA_PATH = SCALE_DIR / "scale_db.fa"
META_PATH = SCALE_DIR / "scale_1000_metadata.tsv"

FLANK_BP = 2000
MIN_AA_LEN = 280
HMM_EVALUE = 1e-3
PROBE_EVALUE = 1e-10

# 子进程全局只读 HMM 缓存（避免反复读取磁盘）
_WORKER_HMMS: list[Any] | None = None


def _init_worker(hmm_path_str: str):
    global _WORKER_HMMS
    with pyhmmer.plan7.HMMFile(hmm_path_str) as fh:
        _WORKER_HMMS = list(fh)


def _scan_one_genome(payload: tuple[str, list[tuple[str, str]]]) -> dict[str, Any]:
    """在单个子进程中对一个完整基因组执行 pyrodigal ORF 预测 + pyhmmer 双域检索 + ±2,000 bp 切片。"""
    asm, contigs = payload
    assert _WORKER_HMMS is not None
    # Complete Genome 上优先使用非 meta 模式训练该基因组编码模型；过短 contig 集合回退 meta=True
    total_bp = sum(len(s) for _, s in contigs)
    gf = pyrodigal.GeneFinder(meta=(total_bp < 100_000))
    if total_bp >= 100_000:
        try:
            gf.train(*(s.encode("ascii", errors="ignore") for _, s in contigs))
        except Exception:
            gf = pyrodigal.GeneFinder(meta=True)

    alpha = pyhmmer.easel.Alphabet.amino()
    orf_meta: dict[str, dict[str, Any]] = {}
    dig_seqs: list[Any] = []

    for full_ctg, seq in contigs:
        genes = gf.find_genes(seq.encode("ascii", errors="ignore"))
        for idx, g in enumerate(genes):
            aa = g.translate(include_stop=False)
            if len(aa) < 120:  # 跳过过短噪声 ORF，但仍统计常规长度命中
                continue
            oid = f"{full_ctg}__ORF{idx}"
            orf_meta[oid] = {
                "contig_id": full_ctg,
                "orf_start_ctg": int(g.begin) - 1,  # 转为 0-based 左闭右开
                "orf_end_ctg": int(g.end),
                "strand": "+" if g.strand == 1 else "-",
                "aa_seq": aa,
                "aa_len": len(aa),
                "ctg_seq_ref": full_ctg,
            }
            dig_seqs.append(pyhmmer.easel.TextSequence(name=oid.encode(), sequence=aa).digitize(alpha))

    if not dig_seqs:
        return {"assembly": asm, "n_orfs": 0, "stats": {}, "dual_hits": [], "probe_hits": []}

    # 对 PF01548 / PF02371 同时运行 hmmsearch（子进程内固定 cpus=1 防止 4 vCPU 线程争抢）
    hits_by_orf: dict[str, dict[str, tuple[float, float]]] = {}
    for hmm_obj, top_hits in zip(_WORKER_HMMS, pyhmmer.hmmsearch(_WORKER_HMMS, dig_seqs, E=HMM_EVALUE, cpus=1)):
        hname = hmm_obj.name.decode() if isinstance(hmm_obj.name, bytes) else str(hmm_obj.name)
        for h in top_hits:
            oid = h.name.decode() if isinstance(h.name, bytes) else str(h.name)
            prev = hits_by_orf.get(oid, {}).get(hname)
            if prev is None or h.evalue < prev[0]:
                hits_by_orf.setdefault(oid, {})[hname] = (float(h.evalue), float(h.score))

    ctg_map = dict(contigs)
    n_total_hmmer = len(hits_by_orf)
    n_pf01548_only = 0
    n_pf02371_only = 0
    n_dual_all = 0
    n_dual_ge280 = 0
    dual_out: list[dict[str, Any]] = []
    probe_out: list[dict[str, Any]] = []

    def build_sliced_record(oid: str, hdict: dict[str, tuple[float, float]], track: str) -> dict[str, Any]:
        m = orf_meta[oid]
        cseq = ctg_map[m["contig_id"]]
        clen = len(cseq)
        s0 = max(0, m["orf_start_ctg"] - FLANK_BP)
        e0 = min(clen, m["orf_end_ctg"] + FLANK_BP)
        locus_dna = cseq[s0:e0]
        orf_s_loc = m["orf_start_ctg"] - s0
        orf_e_loc = m["orf_end_ctg"] - s0
        best_name, (best_ev, best_sc) = min(hdict.items(), key=lambda kv: kv[1][0])
        return {
            "assembly": asm,
            "contig_id": m["contig_id"],
            "track": track,
            "pfam_domains": "+".join(sorted(hdict.keys())),
            "hmm_name": best_name,
            "evalue": best_ev,
            "score": round(best_sc, 2),
            "pf01548_evalue": hdict.get("DEDD_Tnp_IS110", (None, None))[0],
            "pf02371_evalue": hdict.get("Transposase_20", (None, None))[0],
            "aa_len": m["aa_len"],
            "strand": m["strand"],
            "ctg_start": s0,
            "ctg_end": e0,
            "orf_start_local": orf_s_loc,
            "orf_end_local": orf_e_loc,
            "locus_len": len(locus_dna),
            "locus_dna": locus_dna,
            "aa_seq": m["aa_seq"],
        }

    for oid, hdict in hits_by_orf.items():
        has_dedd = "DEDD_Tnp_IS110" in hdict
        has_tnp = "Transposase_20" in hdict
        aa_len = orf_meta[oid]["aa_len"]
        if has_dedd and has_tnp:
            n_dual_all += 1
            if aa_len >= MIN_AA_LEN:
                n_dual_ge280 += 1
                dual_out.append(build_sliced_record(oid, hdict, "dual_pfam_main"))
        else:
            if has_dedd:
                n_pf01548_only += 1
            elif has_tnp:
                n_pf02371_only += 1
            best_ev = min(v[0] for v in hdict.values())
            if aa_len >= MIN_AA_LEN and best_ev <= PROBE_EVALUE:
                probe_out.append(build_sliced_record(oid, hdict, "single_pfam_remote_probe"))

    return {
        "assembly": asm,
        "n_orfs": len(dig_seqs),
        "stats": {
            "total_hmmer_hits": n_total_hmmer,
            "pf01548_only": n_pf01548_only,
            "pf02371_only": n_pf02371_only,
            "dual_all_len": n_dual_all,
            "dual_ge280": n_dual_ge280,
            "probe_single_e1e10_ge280": len(probe_out),
        },
        "dual_hits": dual_out,
        "probe_hits": probe_out,
    }


def stream_genomes_from_fasta(fa_path: Path):
    """按 assembly 顺序流式产出 (assembly, [(full_contig_id, seq), ...])，内存占用恒定 < 20 MB。"""
    cur_asm: str | None = None
    cur_contigs: list[tuple[str, str]] = []
    cur_hdr: str | None = None
    buf: list[str] = []

    def push_contig():
        nonlocal cur_hdr, buf
        if cur_hdr is not None and buf:
            cur_contigs.append((cur_hdr, "".join(buf).upper()))
        cur_hdr = None
        buf = []

    with fa_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(">"):
                push_contig()
                hdr = line[1:].strip().split()[0]
                asm = hdr.split("|")[0]
                if cur_asm is not None and asm != cur_asm:
                    yield cur_asm, cur_contigs
                    cur_contigs = []
                cur_asm = asm
                cur_hdr = hdr
            else:
                s = line.strip()
                if s:
                    buf.append(s)
        push_contig()
        if cur_asm is not None and cur_contigs:
            yield cur_asm, cur_contigs


def write_track_outputs(records: list[dict[str, Any]], meta_by_asm: dict[str, dict[str, str]], prefix_id: str, out_stem: Path):
    """写出 {tsv, fna, faa} 标准输入文件组。"""
    tsv_rows = []
    fna_p = out_stem.with_suffix(".fna")
    faa_p = out_stem.with_suffix(".faa")
    tsv_p = out_stem.with_suffix(".tsv")

    with fna_p.open("w", encoding="utf-8") as fn, faa_p.open("w", encoding="utf-8") as fa:
        for idx, r in enumerate(records, 1):
            lid = f"{prefix_id}_{idx:05d}"
            am = meta_by_asm.get(r["assembly"], {})
            fn.write(f">{lid}\n{r['locus_dna']}\n")
            fa.write(f">{lid}\n{r['aa_seq']}\n")
            tsv_rows.append({
                "locus_id": lid,
                "assembly": r["assembly"],
                "contig_id": r["contig_id"],
                "domain": am.get("domain", ""),
                "genus": am.get("genus", ""),
                "species": am.get("species", ""),
                "organism": am.get("organism", ""),
                "sampling_mode": am.get("sampling_mode", ""),
                "track": r["track"],
                "pfam_domains": r["pfam_domains"],
                "hmm_name": r["hmm_name"],
                "evalue": r["evalue"],
                "score": r["score"],
                "pf01548_evalue": r["pf01548_evalue"],
                "pf02371_evalue": r["pf02371_evalue"],
                "aa_len": r["aa_len"],
                "strand": r["strand"],
                "ctg_start": r["ctg_start"],
                "ctg_end": r["ctg_end"],
                "orf_start_local": r["orf_start_local"],
                "orf_end_local": r["orf_end_local"],
                "locus_len": r["locus_len"],
            })
    pd.DataFrame(tsv_rows).to_csv(tsv_p, sep="\t", index=False)
    print(f"[SAVED] {len(tsv_rows):,} loci -> {tsv_p.name}, {fna_p.name}, {faa_p.name}", flush=True)


def main():
    t0 = time.time()
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
    meta_df = pd.read_csv(META_PATH, sep="\t")
    meta_by_asm = {str(r["assembly"]): r for r in meta_df.to_dict(orient="records")}

    print(f"[STAGE 2] Scanning {FA_PATH} ({len(meta_by_asm)} genomes) with 4 workers using HMM={HMM_PATH}...", flush=True)
    agg = Counter()
    dual_all: list[dict[str, Any]] = []
    probe_all: list[dict[str, Any]] = []
    genomes_with_hmmer = 0
    genomes_with_dual = 0
    total_orfs = 0
    n_genomes_done = 0

    # 限制在途队列 <= 12 个基因组，确保 15 GiB 内存下永不爆内存
    with ProcessPoolExecutor(max_workers=4, initializer=_init_worker, initargs=(str(HMM_PATH),)) as ex:
        in_flight = set()
        gen_iter = stream_genomes_from_fasta(FA_PATH)

        def submit_next():
            try:
                item = next(gen_iter)
                in_flight.add(ex.submit(_scan_one_genome, item))
                return True
            except StopIteration:
                return False

        for _ in range(12):
            if not submit_next():
                break

        while in_flight:
            done_set = set()
            for fut in as_completed(in_flight):
                res = fut.result()
                done_set.add(fut)
                n_genomes_done += 1
                total_orfs += res["n_orfs"]
                st = res["stats"]
                for k, v in st.items():
                    agg[k] += v
                if st.get("total_hmmer_hits", 0) > 0:
                    genomes_with_hmmer += 1
                if st.get("dual_ge280", 0) > 0:
                    genomes_with_dual += 1
                dual_all.extend(res["dual_hits"])
                probe_all.extend(res["probe_hits"])
                if n_genomes_done % 100 == 0:
                    print(
                        f"  [SCAN] genomes={n_genomes_done}/{len(meta_by_asm)} | "
                        f"raw_HMMER={agg['total_hmmer_hits']:,} | Dual(>=280aa)={len(dual_all):,} | "
                        f"Probe(single,E<=1e-10)={len(probe_all):,} | elapsed={time.time()-t0:.0f}s",
                        flush=True,
                    )
                break
            in_flight -= done_set
            submit_next()

    # 稳定排序并落盘
    dual_all.sort(key=lambda r: (r["assembly"], r["contig_id"], r["ctg_start"]))
    probe_all.sort(key=lambda r: (r["evalue"], r["assembly"], r["contig_id"]))

    write_track_outputs(dual_all, meta_by_asm, "S1K", SCALE_DIR / "scale_dual_candidates")
    write_track_outputs(probe_all, meta_by_asm, "S1KP", SCALE_DIR / "scale_remote_probe_candidates")

    dual_dom = Counter(meta_by_asm.get(r["assembly"], {}).get("domain", "unknown") for r in dual_all)
    dual_gen = Counter(meta_by_asm.get(r["assembly"], {}).get("genus", "unknown") for r in dual_all)

    summary = {
        "stage": "Stage 2: Dual-Pfam Pre-Screening + Ultra-Remote Probe Track (Plan A+)",
        "genomes_scanned": n_genomes_done,
        "total_orfs_ge120aa": total_orfs,
        "genomes_with_any_hmmer_hit": genomes_with_hmmer,
        "genomes_with_dual_pfam_ge280": genomes_with_dual,
        "raw_hmmer_hits_total": int(agg["total_hmmer_hits"]),
        "raw_hmmer_pf01548_only": int(agg["pf01548_only"]),
        "raw_hmmer_pf02371_only": int(agg["pf02371_only"]),
        "raw_hmmer_dual_all_lengths": int(agg["dual_all_len"]),
        "main_track_dual_pfam_ge280_count": len(dual_all),
        "main_track_retention_vs_raw_hmmer": round(len(dual_all) / max(agg["total_hmmer_hits"], 1), 4),
        "main_track_domain_breakdown": dict(dual_dom),
        "main_track_top15_genera": dict(dual_gen.most_common(15)),
        "remote_probe_single_pfam_e1e10_ge280_count": len(probe_all),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_j = OUT_RES_DIR / "stage2_scan_summary.json"
    out_j.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== STAGE 2 SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
