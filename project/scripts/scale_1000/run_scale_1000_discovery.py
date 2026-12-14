"""
Stage 3: IS-RNA-Scout v6.1 方案 A+ — 1,000+ 跨门原核基因组实盘挖掘 + 真实空位双环 TPN + 本地 7B / 云端 PVS-BoN-5 精审

核心升级（相对 187 基因组版，完全隔离在 scripts/scale_1000/ 与 results/v6_1_scale_1000/）：
1. 内存安全流式单通道 minimap2：使用 data/ncbi_scale_1000/scale_db.mmi (-I 1.5G)，流式逐行消费 PAF（绝不整块载入内存）。
2. 真实空位靶标 DNA 提取与双环 TPN（donor + target >= 28 bp -> HIGH_TPN_EDITING_CANDIDATE）：
   - 当 empty_site_hits >= 1 时，从 CIGAR 大片段 I 或 Split-alignment 精确还原空位 contig 上的 0-based 插入点坐标，
     借助 scale_db.fa.fai O(1) 字节偏移随机切片前后 ±24 bp（48 bp 双链靶标 DNA），传入
     compute_tpn_and_halfmatch(..., target_dna=target_dna) 计算真实双环配对！
3. 方案 A+ 不计 API 成本精审策略：
   - 全量双域主轨先跑本地 v6.1 7B (4-bit QLoRA, batch_size=8, max_new_tokens=768, append_jsonl 断点续传)；
   - 取消 <=25% 成本上限，对所有 FAKE < 0.50 且满足任一高价值条件
     (empty_site_hits >= 1 OR not local_passed OR entropy >= 0.45 OR archaea OR isfinder < 40% OR IS1111)
     的位点全量触发云端 PVS-BoN-5（append_jsonl 逐条落盘断点续传）；
   - 同步运行方案 A+ 超远源单域探针副轨（single-Pfam E<=1e-10 & ISfinder <30% & FAKE<0.25 & TPN>=10）。
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v5_benchmark import HMM_PATH, batch_esm2_score, orient_and_cnn1d_windows
from src.models.cnn2d_bppm import compute_bppm_matrix
from src.run_agent import (
    SYSTEM_PROMPT,
    extract_candidate_rna_window,
    fold_rna_viennarna,
    run_step1_protein_scan,
)
from src.tools.dna_boundary_caller import (
    _compute_le_re_lens,
    apply_subtype_conditional_ir_gate,
    extract_core_flanks,
    parse_paf_empty_site_candidates,
    scan_is1111_subterminal_ir,
)
from src.tools.tpn_mechanistic_scorer import (
    build_donor_junction_dna,
    classify_insert_cargo_scale,
    compute_tpn_and_halfmatch,
)
from src.tools.verifier import extract_strict_json, verify_online
from src.v6_scaling.evidence_v6 import (
    align_state_for_verification,
    build_v6_payload_and_state,
    load_v6_models,
    select_best_of_k,
)
from src.v6_scaling.run_phase3_discovery_187 import (
    ADAPTER_V6_1,
    BASE_MODEL,
    build_isfinder_ref_db,
    build_step2_from_paf,
    run_batch_isfinder_blastp,
)
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl, load_done_ids

SCALE_DIR = ROOT / "data/ncbi_scale_1000"
OUT_DIR = ROOT / "results/v6_1_scale_1000"
SCALE_FA = SCALE_DIR / "scale_db.fa"
SCALE_FAI = SCALE_DIR / "scale_db.fa.fai"
SCALE_MMI = SCALE_DIR / "scale_db.mmi"

CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


class FaiFastaReader:
    """基于 .fai 的 O(1) 随机切片读取器（读取 4.5 GB FASTA 仅占 ~3 MB 内存）。"""

    def __init__(self, fa_path: Path, fai_path: Path):
        self.fa_path = fa_path
        self.index: dict[str, tuple[int, int, int, int]] = {}
        with fai_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 5:
                    self.index[parts[0]] = (int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
        self._fh = fa_path.open("rb")

    def fetch(self, contig: str, start: int, end: int) -> str:
        info = self.index.get(contig)
        if info is None:
            return ""
        seq_len, offset, line_bases, line_width = info
        s = max(0, min(seq_len, start))
        e = max(s, min(seq_len, end))
        if e <= s or line_bases <= 0:
            return ""
        b_start = offset + (s // line_bases) * line_width + (s % line_bases)
        b_end = offset + ((e - 1) // line_bases) * line_width + ((e - 1) % line_bases) + 1
        self._fh.seek(b_start)
        raw = self._fh.read(b_end - b_start)
        return raw.replace(b"\r", b"").replace(b"\n", b"").decode("ascii", errors="ignore").upper()

    def close(self):
        self._fh.close()


def extract_empty_site_target_dna(
    paf_lines: list[str],
    exclude_contig: str,
    orf_strand: str,
    fai_reader: FaiFastaReader,
    min_insert_bp: int = 500,
    max_insert_bp: int = 25000,
    max_target_gap: int = 30,
    pad: int = 24,
) -> dict[str, Any] | None:
    """
    从单通道 minimap2 PAF 中精确还原空位参考 contig 上的 0-based 插入点坐标，
    并利用 .fai 随机切取插入点前后 ±24 bp（48 bp 双链靶标 DNA）供双环 TPN 计算。
    """
    best_cand: dict[str, Any] | None = None
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    def consider(cand: dict[str, Any]):
        nonlocal best_cand
        if best_cand is None or (cand["mapq"], 1 if cand["source"] == "cigar" else 0) > (
            best_cand["mapq"],
            1 if best_cand["source"] == "cigar" else 0,
        ):
            best_cand = cand

    for line in paf_lines:
        if not line:
            continue
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        t_name = cols[5]
        if t_name == exclude_contig:
            continue
        q_start, q_end = int(cols[2]), int(cols[3])
        p_strand = cols[4]
        t_start, t_end = int(cols[7]), int(cols[8])
        mapq = int(cols[11])
        cigar = next((t[5:] for t in cols[12:] if t.startswith("cg:Z:")), "")

        grouped[(t_name, p_strand)].append({
            "q_start": q_start,
            "q_end": q_end,
            "t_start": t_start,
            "t_end": t_end,
            "mapq": mapq,
        })

        # 1) CIGAR 内部大片段 I 操作 -> 同步追踪 t_pos 定位精确空位断点
        if cigar:
            t_pos = t_start
            for m in CIGAR_RE.finditer(cigar):
                ln = int(m.group(1))
                op = m.group(2)
                if op == "I" and (min_insert_bp <= ln <= max_insert_bp):
                    consider({
                        "empty_site_contig": t_name,
                        "target_junction_pos": t_pos,
                        "paf_strand": p_strand,
                        "source": "cigar",
                        "insert_len": ln,
                        "mapq": mapq,
                    })
                elif op in ("M", "=", "X", "D", "N"):
                    t_pos += ln

    # 2) Split-alignment 相邻片段配对
    for (t_name, p_strand), alns in grouped.items():
        if len(alns) < 2:
            continue
        alns.sort(key=lambda x: (x["t_start"], x["t_end"]))
        for i in range(len(alns)):
            a = alns[i]
            for j in range(i + 1, len(alns)):
                b = alns[j]
                t_gap = b["t_start"] - a["t_end"]
                if t_gap > max_target_gap:
                    break
                if t_gap < -max_target_gap:
                    continue
                ins_len = (b["q_start"] - a["q_end"]) if p_strand == "+" else (a["q_start"] - b["q_end"])
                if min_insert_bp <= ins_len <= max_insert_bp:
                    t_pos = (a["t_end"] + b["t_start"]) // 2
                    consider({
                        "empty_site_contig": t_name,
                        "target_junction_pos": t_pos,
                        "paf_strand": p_strand,
                        "source": "split_alignment",
                        "insert_len": ins_len,
                        "mapq": min(a["mapq"], b["mapq"]),
                    })

    if best_cand is None:
        return None

    t_pos = best_cand["target_junction_pos"]
    raw_target = fai_reader.fetch(best_cand["empty_site_contig"], t_pos - pad, t_pos + pad)
    if len(raw_target) < 20:
        return None
    # 按比对链与 ORF 链方向统一对齐，同时保留双链正/反链供双链 dsDNA 靶标识别
    aligned_q_plus = str(Seq(raw_target).reverse_complement()) if best_cand["paf_strand"] == "-" else raw_target
    aligned_orf = str(Seq(aligned_q_plus).reverse_complement()) if orf_strand == "-" else aligned_q_plus
    best_cand["target_dna"] = aligned_orf
    best_cand["target_dna_rc"] = str(Seq(aligned_orf).reverse_complement())
    return best_cand


def compute_dual_loop_tpn_best_strand(
    rna_seq: str,
    dot_bracket: str,
    donor_dna: str,
    target_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    真实双环 TPN 计算：
    - 无空位时退化为标准单侧 donor 模式；
    - 有真实空位 dsDNA 靶标时，分别测试双链两条互补链（因 Bridge RNA TBL 在活细胞中可识别双链 dsDNA 任一链），
      取较高配对并标注所用靶链方向与精确空位来源。
    """
    if not target_info or not target_info.get("target_dna"):
        res = compute_tpn_and_halfmatch(rna_seq, dot_bracket, donor_dna, target_dna=None)
        res["real_empty_site_target_used"] = False
        return res

    r_fwd = compute_tpn_and_halfmatch(rna_seq, dot_bracket, donor_dna, target_dna=target_info["target_dna"])
    r_rc = compute_tpn_and_halfmatch(rna_seq, dot_bracket, donor_dna, target_dna=target_info["target_dna_rc"])
    if r_rc["tpn_total"] > r_fwd["tpn_total"]:
        best = r_rc
        best["target_dna_used"] = target_info["target_dna_rc"]
        best["target_strand_mode"] = "dsDNA_bottom"
    else:
        best = r_fwd
        best["target_dna_used"] = target_info["target_dna"]
        best["target_strand_mode"] = "dsDNA_top"
    best["real_empty_site_target_used"] = True
    best["empty_site_contig"] = target_info["empty_site_contig"]
    best["target_junction_pos"] = target_info["target_junction_pos"]
    return best


def run_streaming_batch_minimap2(query_fna: Path, mmi_path: Path, exclude_by_q: dict[str, str]) -> dict[str, list[str]]:
    """
    流式单通道 minimap2 批比对（针对 4.5 GB scale_db.mmi 严格控内存）：
    - 使用 -N 60 -r 5000,20000 -t 4（默认 -f 过滤高频重复种子，防止 1,000 基因组重复转座子爆炸）；
    - 逐行流式过滤掉 self-contig，且每个 query 最多保留前 80 条高 MAPQ/大 CIGAR 比对，内存恒定 < 200 MB。
    """
    t0 = time.perf_counter()
    cmd = [
        "minimap2", "-x", "asm10", "-c", "-N", "60", "-r", "5000,20000", "-t", "4",
        str(mmi_path), str(query_fna),
    ]
    by_q: dict[str, list[str]] = defaultdict(list)
    n_lines = 0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    assert proc.stdout is not None
    for ln in proc.stdout:
        n_lines += 1
        ln = ln.rstrip("\r\n")
        if not ln:
            continue
        parts = ln.split("\t", 7)
        if len(parts) < 7:
            continue
        qname, tname = parts[0], parts[5]
        if exclude_by_q.get(qname) == tname:
            continue
        if len(by_q[qname]) < 120:
            by_q[qname].append(ln)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"minimap2 failed with rc={rc}")
    print(
        f"[Stream minimap2] Processed {n_lines:,} PAF lines in {time.perf_counter()-t0:.1f}s "
        f"(queries_with_non_self_hits={len(by_q):,})",
        flush=True,
    )
    return by_q


def precompute_scale1k_evidence(
    df_cand: pd.DataFrame,
    fna_path: Path,
    seqs: dict[str, str],
    models: dict[str, Any],
    cache_path: Path,
    label: str = "Dual-Main",
) -> dict[str, Any]:
    """为候选集预计算完整 v6.1 多模态证据（含真实空位双环 TPN + Phase 0 2-mm IR 门控）并缓存。"""
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(data) == len(df_cand):
            print(f"[{label} Evidence] Loaded cached {cache_path} ({len(data)} loci)", flush=True)
            return data

    t0 = time.perf_counter()
    cnn1d, cnn2d, fusion, device = models["cnn1d"], models["cnn2d"], models["fusion"], models["device"]
    exclude_by_q = {str(r["locus_id"]): str(r["contig_id"]) for r in df_cand.to_dict(orient="records")}
    paf_by_q = run_streaming_batch_minimap2(fna_path, SCALE_MMI, exclude_by_q)

    fai_reader = FaiFastaReader(SCALE_FA, SCALE_FAI)
    tmp_dir = Path(tempfile.mkdtemp(prefix="v6_scale1k_"))

    def _prep_one(row_dict: dict[str, Any]):
        lid = str(row_dict["locus_id"])
        seq = seqs[lid]
        fa_p = tmp_dir / f"{lid}.fa"
        fa_p.write_text(f">{lid}\n{seq}\n", encoding="utf-8")
        s1 = run_step1_protein_scan(str(fa_p), hmm_path=HMM_PATH, esm2_adapter=None)
        best_orf = s1.get("best_orf")
        aa = ""
        if best_orf:
            sub_dna = seq[int(best_orf["start"]) : int(best_orf["end"])]
            if best_orf["strand"] == "-":
                sub_dna = str(Seq(sub_dna).reverse_complement())
            aa = str(Seq(sub_dna).translate()).rstrip("*")
            s2 = build_step2_from_paf(
                seq,
                paf_by_q.get(lid, []),
                int(best_orf["start"]),
                int(best_orf["end"]),
                best_orf["strand"],
                exclude_contig=str(row_dict["contig_id"]),
            )
        else:
            s2 = {"method": "skipped", "empty_site_hits": 0, "subterminal_ir": {"found": False, "ir_confidence": "none"}}
        return (lid, str(fa_p), aa, s1, s2, row_dict)

    with ThreadPoolExecutor(max_workers=4) as ex:
        items_raw = list(ex.map(_prep_one, df_cand.to_dict(orient="records")))
    print(f"[{label} Step 1+2] Completed pyhmmer + PAF/IR for {len(items_raw)} loci in {time.perf_counter()-t0:.1f}s", flush=True)

    # 精确提取空位 target_dna（单线程使用同一 fai_reader，约 1 秒完成）
    target_by_lid: dict[str, dict[str, Any] | None] = {}
    n_real_target = 0
    for lid, _, _, s1, s2, rdict in items_raw:
        if int(s2.get("empty_site_hits", 0) or 0) >= 1 and s1.get("best_orf"):
            tinfo = extract_empty_site_target_dna(
                paf_by_q.get(lid, []),
                exclude_contig=str(rdict["contig_id"]),
                orf_strand=str(s1["best_orf"]["strand"]),
                fai_reader=fai_reader,
                pad=24,
            )
            target_by_lid[lid] = tinfo
            if tinfo:
                n_real_target += 1
        else:
            target_by_lid[lid] = None
    fai_reader.close()
    print(f"[{label} Empty-Site Target DNA] Extracted real ±24bp empty-site target_dna for {n_real_target}/{len(items_raw)} loci!", flush=True)

    # 批量 GPU ESM-2 打分
    t_esm = time.perf_counter()
    probs = batch_esm2_score([x[2] for x in items_raw])
    print(f"[{label} ESM-2] Scored {len(probs)} proteins in {time.perf_counter()-t_esm:.1f}s", flush=True)

    # Step 3: 1D CNN + 2D BPPM CNN + ViennaRNA + 真实双环 TPN + Bayesian Fusion + Phase 0 2-mm IR Gate
    t_s3 = time.perf_counter()
    v6_out: dict[str, Any] = {}
    n_high_tpn_dual = 0

    for idx, ((lid, fa_str, aa, s1, s2, rdict), pr) in enumerate(zip(items_raw, probs), 1):
        seq = seqs[lid]
        s1["esm2_probs"] = pr
        has_pfam = bool(s1.get("top_hmm_hits"))
        best_orf = s1.get("best_orf")
        tinfo = target_by_lid.get(lid)
        if tinfo:
            s2["real_empty_site_target"] = {
                "empty_site_contig": tinfo["empty_site_contig"],
                "target_junction_pos": tinfo["target_junction_pos"],
                "target_dna": tinfo["target_dna"],
                "source": tinfo["source"],
                "mapq": tinfo["mapq"],
            }

        le_cands, re_cands = [], []
        best_cnn2d = None
        if has_pfam and best_orf:
            orf_s, orf_e, strand = int(best_orf["start"]), int(best_orf["end"]), best_orf["strand"]
            for side, bag in [("LE", le_cands), ("RE", re_cands)]:
                s3_base = extract_candidate_rna_window(fa_str, s1, s2, ncr_side=side, search_window=260)
                # 升级 s3_base 的 TPN 为真实双环 TPN（当存在 target_dna 时！）
                if s3_base.get("rna_seq") and s3_base.get("viennarna_dot_bracket"):
                    ins_s = s2.get("insert_start") if s2.get("insert_start") is not None else min(s3_base["rna_start"], orf_s)
                    ins_e = s2.get("insert_end") if s2.get("insert_end") is not None else max(s3_base["rna_end"], orf_e)
                    dj_base = build_donor_junction_dna(seq, int(ins_s), int(ins_e), tip_len=24)
                    s3_base["tpn_metrics"] = compute_dual_loop_tpn_best_strand(
                        s3_base["rna_seq"], s3_base["viennarna_dot_bracket"], dj_base, tinfo
                    )
                s3_base["cnn2d_probs"] = cnn2d.predict_probs(compute_bppm_matrix(s3_base["rna_seq"], size=128), device=device)
                s3_base["source"] = s2.get("method", "window_260")
                bag.append(s3_base)

                c1_wins = orient_and_cnn1d_windows(cnn1d, seq, orf_s, orf_e, strand, side, device=device)
                if c1_wins:
                    w0 = c1_wins[0]
                    rs, re_pos = w0["rna_start"], w0["rna_end"]
                    raw_sl = seq[rs:re_pos]
                    rna_u = (str(Seq(raw_sl).reverse_complement()) if strand == "-" else raw_sl).replace("T", "U")
                    fres = fold_rna_viennarna(rna_u)
                    dj = build_donor_junction_dna(seq, min(rs, orf_s), max(re_pos, orf_e), tip_len=24)
                    tpn = compute_dual_loop_tpn_best_strand(rna_u, fres["viennarna_dot_bracket"], dj, tinfo)
                    c2d_c1 = cnn2d.predict_probs(compute_bppm_matrix(rna_u, size=128), device=device)
                    bag.append({
                        "contig_id": lid,
                        "strand": strand,
                        "rna_start": rs,
                        "rna_end": re_pos,
                        "rna_len": re_pos - rs,
                        "ncr_side": side,
                        "search_window": re_pos - rs,
                        "rna_seq": rna_u,
                        "tpn_metrics": tpn,
                        "cnn2d_probs": c2d_c1,
                        "cnn1d_score": w0["cnn1d_score"],
                        "source": "cnn1d_dilated",
                        **fres,
                    })

            best_le = max(le_cands, key=lambda c: 1.0 - c["cnn2d_probs"]["FAKE_HAIRPIN"])
            best_re = max(re_cands, key=lambda c: 1.0 - c["cnn2d_probs"]["FAKE_HAIRPIN"])
            best_cnn2d = best_le["cnn2d_probs"] if best_le["cnn2d_probs"]["IS110_FOLD"] >= best_re["cnn2d_probs"]["IS1111_FOLD"] else best_re["cnn2d_probs"]

        eff_le, eff_re = s2.get("le_len"), s2.get("re_len")
        if eff_le is None and has_pfam and le_cands and re_cands:
            c1_le = next((c for c in le_cands if c["source"] == "cnn1d_dilated"), le_cands[0])
            c1_re = next((c for c in re_cands if c["source"] == "cnn1d_dilated"), re_cands[0])
            if c1_le.get("cnn1d_score", 0) > c1_re.get("cnn1d_score", 0) + 0.08 and c1_le.get("bridge_fold_valid"):
                eff_le, eff_re = c1_le["rna_len"], 60
            elif c1_re.get("cnn1d_score", 0) > c1_le.get("cnn1d_score", 0) + 0.08 and c1_re.get("bridge_fold_valid"):
                eff_le, eff_re = 60, c1_re["rna_len"]

        bayes = fusion.fuse(
            esm2_probs=pr,
            ir_info=s2.get("subterminal_ir"),
            le_len=eff_le,
            re_len=eff_re,
            cnn2d_probs=best_cnn2d,
            has_pfam_hit=has_pfam,
        )
        s2_v6 = apply_subtype_conditional_ir_gate(s2, bayes.get("posterior"), seq=seq)
        if s2_v6.get("ir_gate_decision") == "promoted_2mm_ir_for_is1111" and best_orf:
            s3_ir2 = extract_candidate_rna_window(fa_str, s1, s2_v6, ncr_side="RE", search_window=260)
            ins_s = s2_v6.get("insert_start") or min(s3_ir2["rna_start"], int(best_orf["start"]))
            ins_e = s2_v6.get("insert_end") or max(s3_ir2["rna_end"], int(best_orf["end"]))
            dj_ir2 = build_donor_junction_dna(seq, int(ins_s), int(ins_e), tip_len=24)
            s3_ir2["tpn_metrics"] = compute_dual_loop_tpn_best_strand(
                s3_ir2["rna_seq"], s3_ir2["viennarna_dot_bracket"], dj_ir2, tinfo
            )
            s3_ir2["cnn2d_probs"] = cnn2d.predict_probs(compute_bppm_matrix(s3_ir2["rna_seq"], size=128), device=device)
            s3_ir2["source"] = "subterminal_ir_cond_2mm"
            re_cands = [s3_ir2] + re_cands

        if any((c.get("tpn_metrics") or {}).get("edit_potential_tier") == "HIGH_TPN_EDITING_CANDIDATE" for c in le_cands + re_cands):
            n_high_tpn_dual += 1

        v6_out[lid] = {
            "locus_id": lid,
            "contig_id": str(rdict["contig_id"]),
            "assembly": str(rdict["assembly"]),
            "domain": str(rdict.get("domain", "")),
            "genus": str(rdict.get("genus", "")),
            "species": str(rdict.get("species", "")),
            "organism": str(rdict.get("organism", "")),
            "step1": s1,
            "step2": s2_v6,
            "bayesian_fusion": bayes,
            "le_candidates": le_cands,
            "re_candidates": re_cands,
            "ppo_refined_by_side": {},
        }
        if idx % 200 == 0 or idx == len(items_raw):
            print(
                f"  [{label} Step 3] {idx}/{len(items_raw)} | HIGH_TPN_DUAL(>=28bp)={n_high_tpn_dual} ({time.perf_counter()-t_s3:.1f}s)",
                flush=True,
            )

    shutil.rmtree(tmp_dir, ignore_errors=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(v6_out, ensure_ascii=False), encoding="utf-8")
    print(f"[{label} Evidence] Saved {cache_path} ({len(v6_out)} loci, HIGH_TPN_DUAL={n_high_tpn_dual}, {time.perf_counter()-t0:.1f}s)", flush=True)
    return v6_out


def run_batched_local_7b(
    loci_ids: list[str],
    ev: dict[str, Any],
    seqs: dict[str, str],
    out_jsonl: Path,
    batch_size: int = 8,
    max_new_tokens: int = 768,
) -> dict[str, dict[str, Any]]:
    """4-bit QLoRA v6.1 Local 7B 批推理（支持 append_jsonl 断点续传）。"""
    done = load_done_ids(out_jsonl)
    todo = [lid for lid in loci_ids if lid not in done]
    print(f"[Scale1K Local 7B] total={len(loci_ids)}, done={len(done)}, todo={len(todo)}, batch_size={batch_size}", flush=True)

    if todo:
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, device_map={"": 0}, dtype=torch.bfloat16, local_files_only=True
        )
        model = PeftModel.from_pretrained(base, ADAPTER_V6_1)
        model.eval()

        def gen_batch(prompts: list[str]) -> list[str]:
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=3072).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            return [tok.decode(out[i][in_len:], skip_special_tokens=True).strip() for i in range(len(prompts))]

        n_done_run = 0
        for start in range(0, len(todo), batch_size):
            batch_ids = todo[start : start + batch_size]
            b_t0 = time.perf_counter()
            prompts, states, sides = [], [], []
            for lid in batch_ids:
                item = ev[lid]
                side = "RE" if item["bayesian_fusion"]["recommended_route"] == "IS1111" else "LE"
                pl, st = build_v6_payload_and_state(item, seqs[lid], side=side, use_ppo=False, attempt=0)
                umsg = (
                    "请综合以下工具证据与层次贝叶斯多模态后验做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决：\n"
                    + json.dumps(pl, ensure_ascii=False, separators=(",", ":"))
                )
                prompts.append(
                    tok.apply_chat_template(
                        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": umsg}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                states.append(st)
                sides.append(side)

            raw_outs = gen_batch(prompts)

            retry_indices, retry_prompts, retry_states, att0_vers = [], [], [], []
            for i, (lid, raw, st, side) in enumerate(zip(batch_ids, raw_outs, states, sides)):
                item = ev[lid]
                est = align_state_for_verification(item, st, raw)
                ver = verify_online(est, raw)
                att0_vers.append((ver, est))
                if not ver["passed"]:
                    parsed = extract_strict_json(raw) or {}
                    act = parsed.get("repair_action") if isinstance(parsed.get("repair_action"), dict) else {}
                    new_side = side
                    if any(e in ver["error_codes"] for e in ("ERR_WRONG_FLANK", "ERR_SIDE_COORD_MISMATCH", "ERR_POOR_BRIDGE_FOLD")):
                        new_side = act.get("ncr_side") if act.get("ncr_side") in ("LE", "RE") else ("RE" if side == "LE" else "LE")
                    pl1, st1 = build_v6_payload_and_state(item, seqs[lid], side=new_side, use_ppo=False, attempt=1)
                    umsg1 = (
                        f"上一轮输出未通过确定性校验。\nerror_codes: {ver['error_codes']}\nrepair_hints: {ver['repair_hints']}\n"
                        f"已更新当前推荐侧翼为 ncr_side={new_side}，请重新输出严格合法的最终裁决 JSON：\n"
                        + json.dumps(pl1, ensure_ascii=False, separators=(",", ":"))
                    )
                    retry_indices.append(i)
                    retry_prompts.append(
                        tok.apply_chat_template(
                            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": umsg1}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                    retry_states.append(st1)

            retry_outs = gen_batch(retry_prompts) if retry_prompts else []
            retry_map = {idx_i: (out_r, st_r) for idx_i, out_r, st_r in zip(retry_indices, retry_outs, retry_states)}
            b_dt = time.perf_counter() - b_t0

            for i, lid in enumerate(batch_ids):
                item = ev[lid]
                ver0, est0 = att0_vers[i]
                if i in retry_map:
                    raw_f, st1 = retry_map[i]
                    est_f = align_state_for_verification(item, st1, raw_f)
                    ver_f = verify_online(est_f, raw_f)
                    n_att = 2
                else:
                    raw_f, est_f, ver_f, n_att = raw_outs[i], est0, ver0, 1

                s3 = est_f.get("step3_rna_boundary") if isinstance(est_f.get("step3_rna_boundary"), dict) else {}
                rec = {
                    "locus_id": lid,
                    "assembly": item["assembly"],
                    "entropy": float(item["bayesian_fusion"]["entropy_total"]),
                    "modal_kl": float(item["bayesian_fusion"]["modal_kl"]),
                    "n_attempts": n_att,
                    "passed": bool(ver_f["passed"]),
                    "error_codes": ver_f.get("error_codes", []),
                    "parsed": ver_f.get("parsed"),
                    "batch_avg_sec": round(b_dt / len(batch_ids), 3),
                    "s3_summary": {
                        "ncr_side": s3.get("ncr_side"),
                        "rna_start": s3.get("rna_start"),
                        "rna_end": s3.get("rna_end"),
                        "rna_len": s3.get("rna_len"),
                        "mfe_kcal_mol": s3.get("mfe_kcal_mol"),
                        "bridge_fold_valid": s3.get("bridge_fold_valid"),
                        "bridge_fold_metrics": s3.get("bridge_fold_metrics"),
                        "cnn2d_probs": s3.get("cnn2d_probs"),
                        "tpn_metrics": s3.get("tpn_metrics"),
                        "source": s3.get("source"),
                    },
                }
                append_jsonl(out_jsonl, rec)

            n_done_run += len(batch_ids)
            if n_done_run % 64 == 0 or start + batch_size >= len(todo):
                el = time.perf_counter() - t0
                rate = n_done_run / max(el, 1e-3)
                eta = (len(todo) - n_done_run) / max(rate, 1e-6)
                print(f"  [Scale1K Local 7B] {n_done_run}/{len(todo)} | {rate*60:.1f} loci/min | ETA {eta/60:.1f} min", flush=True)

        del model, base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res_map: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                res_map[str(obj["locus_id"])] = obj
    return res_map


def run_cloud_pvs_bon(
    escalate_ids: list[str],
    ev: dict[str, Any],
    seqs: dict[str, str],
    out_jsonl: Path,
    k_samples: int = 5,
    min_interval: float = 2.5,
    tag: str = "Main",
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """方案 A+ 不计成本云端 PVS-BoN-K 精审（逐条 fsync 断点续传 + 自动防 429 退避）。"""
    done = load_done_ids(out_jsonl)
    todo = [lid for lid in escalate_ids if lid not in done]
    client = SafeDeepSeekClient(min_interval=min_interval, timeout=90.0, max_retries=12)
    print(f"[Cloud PVS-BoN-{k_samples} {tag}] total={len(escalate_ids)}, done={len(done)}, todo={len(todo)}", flush=True)

    t0 = time.perf_counter()
    for idx, lid in enumerate(todo, 1):
        item = ev[lid]
        seq = seqs[lid]
        init_side = "RE" if item["bayesian_fusion"]["recommended_route"] == "IS1111" else "LE"
        pl, base_st = build_v6_payload_and_state(item, seq, side=init_side, use_ppo=False, attempt=0)
        umsg = (
            "请综合以下工具证据与层次贝叶斯多模态后验做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决"
            "（阳性坐标须严格取自 step3_rna_boundary 或 alt_flank）：\n"
            + json.dumps(pl, ensure_ascii=False, separators=(",", ":"))
        )
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": umsg}]
        samples = []
        for k in range(k_samples):
            meta = client.chat_with_meta(msgs, temperature=0.6, max_tokens=900)
            raw = meta["text"]
            est = align_state_for_verification(item, base_st, raw)
            ver = verify_online(est, raw)
            snap = est.get("step3_rna_boundary") if isinstance(est.get("step3_rna_boundary"), dict) else {}
            samples.append({
                "sample_idx": k,
                "raw_output": raw,
                "verification": ver,
                "step3_snapshot": {
                    "ncr_side": snap.get("ncr_side"),
                    "rna_start": snap.get("rna_start"),
                    "rna_end": snap.get("rna_end"),
                    "rna_len": snap.get("rna_len"),
                    "mfe_kcal_mol": snap.get("mfe_kcal_mol"),
                    "bridge_fold_valid": snap.get("bridge_fold_valid"),
                    "bridge_fold_metrics": snap.get("bridge_fold_metrics"),
                    "cnn2d_probs": snap.get("cnn2d_probs"),
                    "tpn_metrics": snap.get("tpn_metrics"),
                    "source": snap.get("source"),
                },
            })
        best_k = select_best_of_k(item, samples, k_samples)
        rec = {
            "locus_id": lid,
            "k_samples": k_samples,
            "pvs": best_k["pvs"],
            "passed": bool(best_k["verification"]["passed"]),
            "error_codes": best_k["verification"].get("error_codes", []),
            "parsed": best_k["verification"].get("parsed"),
            "s3_summary": best_k["step3_snapshot"],
        }
        append_jsonl(out_jsonl, rec)
        if idx % 10 == 0 or idx == len(todo):
            el = time.perf_counter() - t0
            eta = (len(todo) - idx) * (el / idx) / 60.0
            print(
                f"  [Cloud BoN-{k_samples} {tag}] {idx}/{len(todo)} | calls={client.total_calls} "
                f"429s={client.total_429} | ETA={eta:.1f} min",
                flush=True,
            )

    cmap: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cmap[str(obj["locus_id"])] = obj
    return cmap, client.stats()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cloud-k", type=int, default=5, help="Plan A+ Cloud PVS-BoN depth (default 5)")
    parser.add_argument("--min-interval", type=float, default=2.5, help="SafeDeepSeekClient min_interval sec")
    parser.add_argument("--only-evidence", action="store_true")
    parser.add_argument("--only-local7b", action="store_true")
    parser.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_dual = pd.read_csv(SCALE_DIR / "scale_dual_candidates.tsv", sep="\t")
    fna_dual = SCALE_DIR / "scale_dual_candidates.fna"
    faa_dual = SCALE_DIR / "scale_dual_candidates.faa"
    seqs_dual = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(fna_dual, "fasta")}

    # 1. Batch ISfinder BLASTP-equiv novelty check
    tmp_isf = OUT_DIR / "_tmp_isfinder"
    tmp_isf.mkdir(parents=True, exist_ok=True)
    isf_faa = tmp_isf / "isfinder_ref.faa"
    n_isf_ref = build_isfinder_ref_db(isf_faa)
    isf_dual = run_batch_isfinder_blastp(faa_dual, isf_faa, tmp_isf)
    (OUT_DIR / "scale1k_isfinder_dual.json").write_text(json.dumps(isf_dual, ensure_ascii=False), encoding="utf-8")
    print(f"[ISfinder Dual] Ref={n_isf_ref} seqs | hits={len(isf_dual)}/{len(df_dual)} | <30%={sum(1 for r in df_dual['locus_id'] if (isf_dual.get(str(r), {}).get('pident', 0.0) < 30.0))}", flush=True)

    # 2. Precompute full multimodal evidence + real empty-site dual-loop TPN
    models = load_v6_models()
    ev_dual = precompute_scale1k_evidence(
        df_dual, fna_dual, seqs_dual, models, OUT_DIR / "scale1k_evidence_dual.json", label="Dual-Main"
    )

    # Plan A+ Ultra-Remote Probe Side-Track (single-Pfam E<=1e-10 & <30% ISfinder)
    probe_ev_path = OUT_DIR / "scale1k_evidence_probe.json"
    probe_tsv = SCALE_DIR / "scale_remote_probe_candidates.tsv"
    probe_ids_for_cloud: list[str] = []
    ev_probe: dict[str, Any] = {}
    seqs_probe: dict[str, str] = {}
    if not args.skip_probe and probe_tsv.exists():
        df_pr = pd.read_csv(probe_tsv, sep="\t")
        if len(df_pr) > 0:
            faa_pr = SCALE_DIR / "scale_remote_probe_candidates.faa"
            fna_pr = SCALE_DIR / "scale_remote_probe_candidates.fna"
            isf_pr = run_batch_isfinder_blastp(faa_pr, isf_faa, tmp_isf)
            keep_pr = [str(r["locus_id"]) for r in df_pr.to_dict(orient="records") if isf_pr.get(str(r["locus_id"]), {}).get("pident", 0.0) < 30.0]
            print(f"[Remote Probe Track] Total single-Pfam E<=1e-10: {len(df_pr)} -> <30% ISfinder: {len(keep_pr)}", flush=True)
            if keep_pr:
                df_pr_lt30 = df_pr[df_pr["locus_id"].isin(set(keep_pr))].copy()
                all_pr_seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(fna_pr, "fasta")}
                seqs_probe = {k: all_pr_seqs[k] for k in keep_pr if k in all_pr_seqs}
                sub_fna = tmp_isf / "probe_lt30.fna"
                with sub_fna.open("w", encoding="utf-8") as fh:
                    for k in keep_pr:
                        fh.write(f">{k}\n{seqs_probe[k]}\n")
                ev_probe = precompute_scale1k_evidence(
                    df_pr_lt30, sub_fna, seqs_probe, models, probe_ev_path, label="Remote-Probe"
                )
                # 仅对最干净的强 RNA 探针（FAKE<0.25 & TPN>=10）上云精审
                for lid, item in ev_probe.items():
                    cands = item.get("le_candidates", []) + item.get("re_candidates", [])
                    if any(
                        (c.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0) < 0.25
                        and int((c.get("tpn_metrics") or {}).get("tpn_total", 0) or 0) >= 10
                        for c in cands
                    ):
                        probe_ids_for_cloud.append(lid)
                print(f"[Remote Probe Track] Ultra-clean (FAKE<0.25 & TPN>=10) selected for Cloud BoN-{args.cloud_k}: {len(probe_ids_for_cloud)}", flush=True)

    # 释放 CNN/ESM2 显存，为 Local 7B 腾出完整 15.8 GiB VRAM
    del models
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.only_evidence:
        print("[STOP] --only-evidence finished cleanly.", flush=True)
        return

    # 3. Run Local 7B across ALL Dual-Pfam candidates
    dual_ids = [str(x) for x in df_dual["locus_id"]]
    loc_jsonl = OUT_DIR / "scale1k_local7b_dual.jsonl"
    loc_map = run_batched_local_7b(dual_ids, ev_dual, seqs_dual, loc_jsonl, batch_size=8, max_new_tokens=768)

    if args.only_local7b:
        print("[STOP] --only-local7b finished cleanly.", flush=True)
        return

    # 4. Plan A+ Uncapped Cloud PVS-BoN-K on ALL high-value FAKE<0.50 candidates
    escalate_ids: list[str] = []
    esc_reasons: Counter = Counter()
    for lid in dual_ids:
        item = ev_dual[lid]
        loc = loc_map[lid]
        s3 = loc.get("s3_summary") or {}
        fake_p = float((s3.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0))
        if fake_p >= 0.50:
            # 若本地校验直接失败也保留检查其最优候选是否 <0.50
            all_c = item.get("le_candidates", []) + item.get("re_candidates", [])
            min_fake = min(((c.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0) for c in all_c), default=1.0)
            if min_fake >= 0.50:
                continue

        emp = int(item["step2"].get("empty_site_hits", 0) or 0)
        ent = float(loc["entropy"])
        passed = bool(loc["passed"])
        dom = str(item.get("domain", ""))
        pident = float(isf_dual.get(lid, {}).get("pident", 0.0))
        route = str((loc.get("parsed") or {}).get("assigned_route", "NEGATIVE")).upper()
        bayes_route = str(item["bayesian_fusion"].get("recommended_route", "")).upper()

        reasons = []
        if emp >= 1:
            reasons.append("empty_site_dual_loop")
        if not passed:
            reasons.append("local_verify_fail")
        if ent >= 0.45:
            reasons.append("entropy_ge_0.45")
        if dom == "archaea":
            reasons.append("archaea")
        if pident < 40.0:
            reasons.append("remote_lt40")
        if route == "IS1111" or bayes_route == "IS1111":
            reasons.append("is1111_subtype")

        if reasons:
            escalate_ids.append(lid)
            for rsn in reasons:
                esc_reasons[rsn] += 1

    print(
        f"[Plan A+ Escalation] Escalating {len(escalate_ids)}/{len(dual_ids)} ({len(escalate_ids)/max(len(dual_ids),1)*100:.1f}%) "
        f"high-value loci to Cloud PVS-BoN-{args.cloud_k} | reasons={dict(esc_reasons)}",
        flush=True,
    )

    cld_jsonl = OUT_DIR / f"scale1k_cloud_bon{args.cloud_k}_dual.jsonl"
    cld_map, cld_stats = run_cloud_pvs_bon(
        escalate_ids, ev_dual, seqs_dual, cld_jsonl, k_samples=args.cloud_k, min_interval=args.min_interval, tag="Dual-Main"
    )

    # Probe Cloud BoN-K
    probe_cld_map, probe_stats = {}, {}
    if probe_ids_for_cloud:
        probe_jsonl = OUT_DIR / f"scale1k_cloud_bon{args.cloud_k}_probe.jsonl"
        probe_cld_map, probe_stats = run_cloud_pvs_bon(
            probe_ids_for_cloud, ev_probe, seqs_probe, probe_jsonl, k_samples=args.cloud_k, min_interval=args.min_interval, tag="Remote-Probe"
        )

    # 5. Stage 3 汇总统计（含 Local 7B vs Cloud PVS-BoN-5 大规模真实生态对比！）
    n_pos_final = 0
    n_4gate = 0
    n_strict_lt050 = 0
    n_empty_active = 0
    n_high_tpn_28 = 0
    n_agree_sub = 0
    n_both_pos_iou_ge80 = 0
    n_both_pos = 0
    cloud_tpn_gain = 0

    for lid in dual_ids:
        loc = loc_map[lid]
        fin = cld_map.get(lid, loc)
        parsed = fin.get("parsed") or {}
        route = str(parsed.get("assigned_route", "NEGATIVE")).upper()
        is_pos = bool(parsed.get("is_valid_is")) and route in ("IS110", "IS1111")
        if is_pos:
            n_pos_final += 1
            s3 = fin.get("s3_summary") or {}
            fake_p = float((s3.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0))
            fold_ok = bool(s3.get("bridge_fold_valid"))
            tpn_m = s3.get("tpn_metrics") or {}
            tpn_bp = int(tpn_m.get("tpn_total", 0) or 0)
            if bool(fin.get("passed")) and fold_ok and fake_p < 0.70 and (tpn_bp >= 7 or tpn_m.get("half_match_detected")):
                n_4gate += 1
                if fake_p < 0.50:
                    n_strict_lt050 += 1
                    if int(ev_dual[lid]["step2"].get("empty_site_hits", 0) or 0) >= 1:
                        n_empty_active += 1
                    if tpn_m.get("edit_potential_tier") == "HIGH_TPN_EDITING_CANDIDATE" or (tpn_m.get("real_empty_site_target_used") and tpn_bp >= 28):
                        n_high_tpn_28 += 1

        # 对比 Local 7B vs Cloud PVS-BoN-K
        if lid in cld_map:
            lp = loc.get("parsed") or {}
            cp = cld_map[lid].get("parsed") or {}
            lr = str(lp.get("assigned_route", "NEGATIVE")).upper() if lp.get("is_valid_is") else "NEGATIVE"
            cr = str(cp.get("assigned_route", "NEGATIVE")).upper() if cp.get("is_valid_is") else "NEGATIVE"
            if lr == cr:
                n_agree_sub += 1
            if lr in ("IS110", "IS1111") and cr in ("IS110", "IS1111"):
                n_both_pos += 1
                ls, le = lp.get("rna_start"), lp.get("rna_end")
                cs, ce = cp.get("rna_start"), cp.get("rna_end")
                if all(isinstance(v, int) for v in (ls, le, cs, ce)):
                    inter = max(0, min(le, ce) - max(ls, cs))
                    union = max(le, ce) - min(ls, cs)
                    if union > 0 and inter / union >= 0.80:
                        n_both_pos_iou_ge80 += 1
                ltpn = int(((loc.get("s3_summary") or {}).get("tpn_metrics") or {}).get("tpn_total", 0) or 0)
                ctpn = int(((cld_map[lid].get("s3_summary") or {}).get("tpn_metrics") or {}).get("tpn_total", 0) or 0)
                if ctpn > ltpn:
                    cloud_tpn_gain += 1

    summary = {
        "stage": f"Stage 3: Scale-1000 Dual-Loop TPN Discovery (Local 7B + Uncapped Cloud PVS-BoN-{args.cloud_k})",
        "dual_pfam_candidates_total": len(dual_ids),
        "loci_with_real_empty_site_target_dna": sum(1 for lid in dual_ids if ev_dual[lid]["step2"].get("real_empty_site_target")),
        "local_7b_completed": len(loc_map),
        "cloud_escalated_count": len(escalate_ids),
        "cloud_escalated_ratio": round(len(escalate_ids) / max(len(dual_ids), 1), 4),
        "cloud_escalation_reasons": dict(esc_reasons),
        "cloud_api_stats": cld_stats,
        "final_positive_calls": n_pos_final,
        "final_4gate_active_fake_lt070": n_4gate,
        "final_strict_active_fake_lt050": n_strict_lt050,
        "final_strict_with_real_empty_site": n_empty_active,
        "final_strict_high_tpn_dual_loop_ge28": n_high_tpn_28,
        "local_vs_cloud_ecological_comparison": {
            "n_compared": len(cld_map),
            "subtype_agreement_rate": round(n_agree_sub / max(len(cld_map), 1), 4),
            "both_positive_count": n_both_pos,
            "boundary_iou_ge080_rate_given_both_pos": round(n_both_pos_iou_ge80 / max(n_both_pos, 1), 4),
            "cloud_improved_tpn_count": cloud_tpn_gain,
        },
        "remote_probe_track": {
            "selected_ultra_clean_count": len(probe_ids_for_cloud),
            "cloud_positive_count": sum(1 for v in probe_cld_map.values() if (v.get("parsed") or {}).get("is_valid_is")),
            "api_stats": probe_stats,
        },
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "stage3_discovery_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== STAGE 3 SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
