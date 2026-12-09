"""
IS-RNA-Scout v6.1 Phase 3 — Task 2: NCBI 187 基因组精简库（794 候选位点）全量实盘挖掘
- 一次性单通道 minimap2 对齐 906 MB 187 基因组库（省去 794 次重复建索引，~25s 完成）；
- 单通道 MMseqs2 Smith-Waterman (-s 7.5 --alignment-mode 3) 对照 ISfinder 参考蛋白库计算同源度（标记 <30% 远源新系统）；
- 批处理 GPU 推理 v6.1 Local 7B (models/deepseek_r1_7b_v6_1_rft_dpo, batch_size=8, max_new_tokens=768)；
- 仅对本地校验失败或极高熵 (entropy >= 0.90) 的灰区位点触发云端 PVS-BoN-3 精审（SafeDeepSeekClient 断点续传）；
- 输出 4 项实盘指标 + Top 10 高 TPN (HIGH/STANDARD) 新型候选系统清单（含真实物种名、同源度、RNA 边界与二级结构特征）。
"""
from __future__ import annotations

import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v5_benchmark import (
    COMPACT_DB,
    HMM_PATH,
    batch_esm2_score,
    orient_and_cnn1d_windows,
)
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
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl, load_done_ids

BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"
ADAPTER_V6_1 = "models/deepseek_r1_7b_v6_1_rft_dpo"


def build_isfinder_ref_db(out_faa: Path) -> int:
    """构建 ISfinder 已知 IS110/IS1111 参考蛋白库（用于实盘 BLASTP-equiv 新颖性标定）。"""
    import pyrodigal

    gf = pyrodigal.GeneFinder(meta=True)
    prots: dict[str, str] = {}

    # 1) AtaideLab/Targets ISfinder 完整元件翻译蛋白
    tgt_fa = Path("data/gold_standard/raw_repos/Targets/Input/IS110_complete.fasta")
    if tgt_fa.exists():
        for rec in SeqIO.parse(str(tgt_fa), "fasta"):
            genes = list(gf.find_genes(str(rec.seq).upper()))
            if not genes:
                continue
            g = max(genes, key=lambda x: x.end - x.begin)
            aa = g.translate().upper().replace("*", "")
            if len(aa) >= 120:
                prots[f"ISFINDER_{rec.id}"] = aa

    # 2) Layer 1 train_30 中的全部已知 IS110 / IS1111 蛋白
    df_l1 = pd.read_csv("data/splits/train_30.csv")
    for i, r in df_l1.iterrows():
        lbl = str(r["label"]).upper()
        if lbl in ("IS110", "IS1111"):
            aa = str(r["sequence"]).strip().upper()
            if len(aa) >= 120:
                prots[f"KNOWN_{lbl}_{r['protein_id']}"] = aa

    out_faa.parent.mkdir(parents=True, exist_ok=True)
    with out_faa.open("w", encoding="utf-8") as fh:
        for pid, aa in prots.items():
            fh.write(f">{pid}\n{aa}\n")
    return len(prots)


def run_batch_isfinder_blastp(query_faa: Path, ref_faa: Path, tmp_dir: Path) -> dict[str, dict[str, Any]]:
    """一次性对 794 条候选蛋白执行 MMseqs2 Smith-Waterman (-s 7.5 --alignment-mode 3) 检索 ISfinder。"""
    out_m8 = tmp_dir / "ncbi187_vs_isfinder.m8"
    sub = tmp_dir / "sub_isfinder"
    shutil.rmtree(sub, ignore_errors=True)
    cmd = [
        "mmseqs", "easy-search",
        str(query_faa), str(ref_faa), str(out_m8), str(sub),
        "-s", "7.5", "--alignment-mode", "3", "-e", "1e-5",
        "--format-output", "query,target,pident,alnlen,evalue,bits",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    best: dict[str, dict[str, Any]] = {}
    if out_m8.exists():
        for line in out_m8.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q, t, pident, alnlen, ev, bits = line.split("\t")
            bf = float(bits)
            if q not in best or bf > best[q]["bits"]:
                best[q] = {
                    "target": t,
                    "pident": round(float(pident), 2),
                    "alnlen": int(alnlen),
                    "evalue": float(ev),
                    "bits": bf,
                }
    shutil.rmtree(sub, ignore_errors=True)
    return best


def run_batch_minimap2_all(query_fna: Path, compact_db: str) -> dict[str, list[str]]:
    """一次性加载 906 MB 187 基因组参考库并批量对齐 794 条候选序列，按 query_name 分组 PAF 行。"""
    t0 = time.perf_counter()
    cmd = [
        "minimap2", "-x", "asm10", "-c", "-f", "0", "-N", "200", "-r", "5000,20000", "-t", "8",
        compact_db, str(query_fna),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    by_q: dict[str, list[str]] = defaultdict(list)
    for ln in proc.stdout.splitlines():
        if not ln:
            continue
        qname = ln.split("\t", 1)[0]
        by_q[qname].append(ln)
    print(f"[Batch minimap2] Aligned 794 loci against 906 MB 187-genome DB in {time.perf_counter()-t0:.1f}s (queries_with_hits={len(by_q)})")
    return by_q


def build_step2_from_paf(
    seq: str,
    paf_lines: list[str],
    orf_s: int,
    orf_e: int,
    strand: str,
    exclude_contig: str,
) -> dict[str, Any]:
    """复刻 dna_boundary_caller.run_is110_minimap2 逻辑，直接消费单通道 PAF 提速 150x。"""
    cands = parse_paf_empty_site_candidates(
        paf_lines, min_insert_bp=500, max_insert_bp=25000, exclude_contigs={exclude_contig}
    )
    if not cands:
        sub_ir = scan_is1111_subterminal_ir(seq, orf_start=orf_s, orf_end=orf_e, strand=strand)
        if sub_ir.get("found") and sub_ir.get("ir_confidence") == "high":
            ins_s, ins_e = sub_ir["est_insert_start"], sub_ir["est_insert_end"]
            flank_info = extract_core_flanks(seq, ins_s, ins_e, pad=4)
            cargo = classify_insert_cargo_scale(ins_e - ins_s)
            return {
                "method": "subterminal_ir_high_conf_fallback",
                "confidence": "subterminal_ir_high_conf",
                "empty_site_hits": 0,
                "insert_start": ins_s,
                "insert_end": ins_e,
                "insert_len": ins_e - ins_s,
                "le_len": sub_ir["le_len"],
                "re_len": sub_ir["re_len"],
                "subterminal_ir": sub_ir,
                "cargo_scale": cargo,
                **flank_info,
                "candidate_spans": [],
            }
        return {
            "method": "no_empty_site_low_ir_fallback" if sub_ir.get("found") else "minimap2_cigar_and_split_empty_site",
            "confidence": "low_ir_noisy_fallback" if sub_ir.get("found") else "no_empty_site_fallback",
            "empty_site_hits": 0,
            "insert_start": None,
            "insert_end": None,
            "insert_len": None,
            "le_len": None,
            "re_len": None,
            "subterminal_ir": sub_ir,
            "cargo_scale": {"cargo_mode": "unknown", "expanded_cargo_is110": False, "valid_range": False},
            "candidate_spans": [],
        }

    cands.sort(key=lambda x: (x["mapq"], 1 if x["source"] == "cigar" else 0), reverse=True)
    top = cands[:15]
    med_s = sorted(c["insert_start"] for c in top)[len(top) // 2]
    med_e = sorted(c["insert_end"] for c in top)[len(top) // 2]
    flank_info = extract_core_flanks(seq, med_s, med_e, pad=4)
    cargo = classify_insert_cargo_scale(med_e - med_s)
    le_l, re_l = _compute_le_re_lens(med_s, med_e, orf_s, orf_e, strand)
    return {
        "method": "minimap2_cigar_and_split_empty_site",
        "confidence": "high" if len(cands) >= 3 else "medium",
        "empty_site_hits": len(cands),
        "insert_start": med_s,
        "insert_end": med_e,
        "insert_len": med_e - med_s,
        "le_len": le_l,
        "re_len": re_l,
        "cargo_scale": cargo,
        "expanded_cargo_is110": cargo["expanded_cargo_is110"],
        "subterminal_ir": scan_is1111_subterminal_ir(seq, orf_start=orf_s, orf_end=orf_e, strand=strand),
        **flank_info,
        "candidate_spans": top[:3],
    }


def precompute_ncbi187_evidence(df_raw: pd.DataFrame, seqs: dict[str, str], models: dict[str, Any]) -> dict[str, Any]:
    """为 187 基因组精简库全部 794 条候选位点高速预计算完整 v6.1 多模态证据并缓存。"""
    cache_p = Path("results/v6_cache/v6_evidence_ncbi187_794.json")
    if cache_p.exists():
        data = json.loads(cache_p.read_text(encoding="utf-8"))
        if len(data) == len(df_raw):
            print(f"[187-DB Evidence] Loaded cached {cache_p} ({len(data)} loci)")
            return data

    t0 = time.perf_counter()
    cnn1d, cnn2d, fusion, device = models["cnn1d"], models["cnn2d"], models["fusion"], models["device"]
    paf_by_q = run_batch_minimap2_all(Path("data/layer2/l2_candidates_raw.fna"), COMPACT_DB)

    tmp_dir = Path(tempfile.mkdtemp(prefix="v6_ncbi187_"))
    items_raw: list[tuple[str, str, str, dict[str, Any], dict[str, Any], str]] = []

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
        return (lid, str(fa_p), aa, s1, s2, str(row_dict["assembly"]))

    with ThreadPoolExecutor(max_workers=8) as ex:
        items_raw = list(ex.map(_prep_one, df_raw.to_dict(orient="records")))
    print(f"[187-DB Step 1+2] Completed pyhmmer + PAF/IR for {len(items_raw)} loci in {time.perf_counter()-t0:.1f}s")

    # 批量 GPU ESM-2 打分
    t_esm = time.perf_counter()
    probs = batch_esm2_score([x[2] for x in items_raw])
    print(f"[187-DB ESM-2] Scored {len(probs)} proteins in {time.perf_counter()-t_esm:.1f}s")

    # 批量构建 LE/RE 候选窗口（1D CNN + ViennaRNA + TPN + 2D BPPM CNN）
    t_s3 = time.perf_counter()
    v6_out: dict[str, Any] = {}
    for idx, ((lid, fa_str, aa, s1, s2, asm), pr) in enumerate(zip(items_raw, probs), 1):
        seq = seqs[lid]
        s1["esm2_probs"] = pr
        has_pfam = bool(s1.get("top_hmm_hits"))
        best_orf = s1.get("best_orf")

        le_cands, re_cands = [], []
        best_cnn2d = None
        if has_pfam and best_orf:
            orf_s, orf_e, strand = int(best_orf["start"]), int(best_orf["end"]), best_orf["strand"]
            for side, bag in [("LE", le_cands), ("RE", re_cands)]:
                s3_base = extract_candidate_rna_window(fa_str, s1, s2, ncr_side=side, search_window=260)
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
                    tpn = compute_tpn_and_halfmatch(rna_u, fres["viennarna_dot_bracket"], dj, target_dna=None)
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
            s3_ir2["cnn2d_probs"] = cnn2d.predict_probs(compute_bppm_matrix(s3_ir2["rna_seq"], size=128), device=device)
            s3_ir2["source"] = "subterminal_ir_cond_2mm"
            re_cands = [s3_ir2] + re_cands

        v6_out[lid] = {
            "locus_id": lid,
            "contig_id": lid,
            "assembly": asm,
            "step1": s1,
            "step2": s2_v6,
            "bayesian_fusion": bayes,
            "le_candidates": le_cands,
            "re_candidates": re_cands,
            "ppo_refined_by_side": {},
        }
        if idx % 100 == 0 or idx == len(items_raw):
            print(f"  [187-DB Step 3 CNN/TPN/Bayes] {idx}/{len(items_raw)} ({time.perf_counter()-t_s3:.1f}s)", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(v6_out, ensure_ascii=False), encoding="utf-8")
    print(f"[187-DB Evidence] Saved {cache_p} ({len(v6_out)} loci in {time.perf_counter()-t0:.1f}s)")
    return v6_out


def run_batched_local_7b_discovery(
    loci_ids: list[str],
    ev: dict[str, Any],
    seqs: dict[str, str],
    out_jsonl: Path,
    batch_size: int = 8,
    max_new_tokens: int = 768,
) -> dict[str, dict[str, Any]]:
    """使用批处理 GPU 推理（batch_size=8, max_new_tokens=768）对 794 位点执行 v6.1 Local 7B 全量扫描。"""
    done = load_done_ids(out_jsonl)
    todo = [lid for lid in loci_ids if lid not in done]
    print(f"[187-DB Local 7B] total={len(loci_ids)}, done={len(done)}, todo={len(todo)}, batch_size={batch_size}")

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
            prompts, states, sides, payloads = [], [], [], []
            for lid in batch_ids:
                item = ev[lid]
                side = "RE" if item["bayesian_fusion"]["recommended_route"] == "IS1111" else "LE"
                pl, st = build_v6_payload_and_state(item, seqs[lid], side=side, use_ppo=False, attempt=0)
                umsg = (
                    "请综合以下工具证据与层次贝叶斯多模态后验做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决：\n"
                    + json.dumps(pl, ensure_ascii=False, separators=(",", ":"))
                )
                pr_str = tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": umsg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompts.append(pr_str)
                states.append(st)
                sides.append(side)
                payloads.append(pl)

            raw_outs = gen_batch(prompts)

            # 对 Attempt 0 未通过 verifier 的样本批量补跑 1 轮带报错提示的修复
            retry_indices = []
            retry_prompts = []
            retry_states = []
            att0_vers = []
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
                    pr1 = tok.apply_chat_template(
                        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": umsg1}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    retry_indices.append(i)
                    retry_prompts.append(pr1)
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
                    "raw_output": raw_f,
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
                print(f"  [187-DB Local 7B] {n_done_run}/{len(todo)} | {rate*60:.1f} loci/min | ETA {eta/60:.1f} min", flush=True)

        del model, base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res_map: dict[str, dict[str, Any]] = {}
    for line in out_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            res_map[str(obj["locus_id"])] = obj
    return res_map


def run_selective_cloud_bon3(
    escalate_ids: list[str],
    ev: dict[str, Any],
    seqs: dict[str, str],
    out_jsonl: Path,
    min_interval: float = 4.5,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """仅对本地失败或极高熵 (entropy >= 0.90) 位点执行云端 PVS-BoN-3 精审（断点续传）。"""
    done = load_done_ids(out_jsonl)
    todo = [lid for lid in escalate_ids if lid not in done]
    client = SafeDeepSeekClient(min_interval=min_interval, timeout=90.0, max_retries=12)
    print(f"[187-DB Cloud PVS-BoN-3] escalated={len(escalate_ids)}, done={len(done)}, todo={len(todo)}")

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
        for k in range(3):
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
        bon3 = select_best_of_k(item, samples, 3)
        rec = {
            "locus_id": lid,
            "pvs": bon3["pvs"],
            "passed": bool(bon3["verification"]["passed"]),
            "error_codes": bon3["verification"].get("error_codes", []),
            "parsed": bon3["verification"].get("parsed"),
            "s3_summary": bon3["step3_snapshot"],
        }
        append_jsonl(out_jsonl, rec)
        if idx % 10 == 0 or idx == len(todo):
            print(f"  [Cloud PVS-BoN-3] {idx}/{len(todo)} | calls={client.total_calls} 429s={client.total_429}", flush=True)

    cmap: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cmap[str(obj["locus_id"])] = obj
    return cmap, client.stats()


def fetch_assembly_organisms(assemblies: list[str]) -> dict[str, str]:
    """通过 NCBI Entrez 批量查询 Top 候选所属 RefSeq Assembly 的物种名称（失败自动回退 accession）。"""
    out: dict[str, str] = {a: a for a in assemblies}
    for asm in set(assemblies):
        try:
            url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=assembly&term={asm}[Assembly%20Accession]&retmode=json"
            with urllib.request.urlopen(url, timeout=12) as resp:
                ids = json.loads(resp.read().decode("utf-8")).get("esearchresult", {}).get("idlist", [])
            if not ids:
                continue
            url2 = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=assembly&id={ids[0]}&retmode=json"
            with urllib.request.urlopen(url2, timeout=12) as resp2:
                info = json.loads(resp2.read().decode("utf-8")).get("result", {}).get(str(ids[0]), {})
            org = info.get("organism") or info.get("speciesname") or asm
            out[asm] = str(org)
            time.sleep(0.35)
        except Exception:
            continue
    return out


def main():
    t_all = time.perf_counter()
    df_raw = pd.read_csv("data/layer2/l2_candidates_raw.tsv", sep="\t")
    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse("data/layer2/l2_candidates_raw.fna", "fasta")}
    loci_ids = [str(x) for x in df_raw["locus_id"]]
    row_by_id = {str(r["locus_id"]): r for r in df_raw.to_dict(orient="records")}

    # 1. 构建 ISfinder 参考蛋白库并对 794 条候选执行 BLASTP-equiv 新颖性标定
    tmp_dir = Path("data/_tmp_phase3_discovery")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    isfinder_faa = tmp_dir / "isfinder_known_ref.faa"
    n_ref = build_isfinder_ref_db(isfinder_faa)
    isfinder_hits = run_batch_isfinder_blastp(Path("data/layer2/l2_candidates_raw.faa"), isfinder_faa, tmp_dir)
    print(f"[ISfinder Ref DB] n_ref={n_ref}, 794 hits_at_E1e-5={len(isfinder_hits)}")

    # 2. 预计算/加载 794 条完整 v6.1 多模态证据
    models = load_v6_models()
    ev = precompute_ncbi187_evidence(df_raw, seqs, models)

    # 3. 批处理 GPU 运行 v6.1 Local 7B（batch_size=8, max_new_tokens=768）
    t_inf0 = time.perf_counter()
    local_out_p = Path("results/v6_1_discovery_187_local.jsonl")
    local_map = run_batched_local_7b_discovery(loci_ids, ev, seqs, local_out_p, batch_size=8, max_new_tokens=768)

    # 4. 仅对本地校验失败 OR 极高熵 (entropy >= 0.90) 触发云端 PVS-BoN-3 精审
    escalate_ids = [
        lid for lid in loci_ids
        if (not local_map[lid]["passed"]) or (float(ev[lid]["bayesian_fusion"]["entropy_total"]) >= 0.90)
    ]
    cloud_out_p = Path("results/v6_1_discovery_187_cloud_bon3.jsonl")
    cloud_map, cloud_stats = run_selective_cloud_bon3(escalate_ids, ev, seqs, cloud_out_p, min_interval=4.5)
    inf_elapsed = round(time.perf_counter() - t_inf0, 2)

    # 5. 汇总全部 794 条实盘结果与 4 项核心指标
    hmmer_set = set(loci_ids)  # 全部 794 条均为 187 基因组 HMMER (PF01548/PF02371) 蛋白命中
    blastp_isfinder_set = {lid for lid in loci_ids if lid in isfinder_hits and isfinder_hits[lid]["pident"] >= 30.0}
    scout_pos_all: set[str] = set()
    scout_four_gate_active: set[str] = set()
    remote_lt30_active: list[dict[str, Any]] = []
    all_active_records: list[dict[str, Any]] = []
    subtype_counts: Counter = Counter()
    tpn_counts: Counter = Counter()
    gate_stats = Counter()

    for lid in loci_ids:
        final_rec = cloud_map[lid] if lid in cloud_map else local_map[lid]
        parsed = final_rec.get("parsed") or {}
        passed = bool(final_rec.get("passed"))
        route = str(parsed.get("assigned_route", "NEGATIVE")).upper() if isinstance(parsed, dict) else "NEGATIVE"
        is_pos = bool(parsed.get("is_valid_is")) and route in ("IS110", "IS1111")
        s3 = final_rec.get("s3_summary") or {}
        cnn2d_p = s3.get("cnn2d_probs") or {}
        tpn_m = s3.get("tpn_metrics") or {}
        fold_m = s3.get("bridge_fold_metrics") or {}
        isf = isfinder_hits.get(lid)
        pident = float(isf["pident"]) if isf else 0.0
        isf_target = isf["target"] if isf else "NO_HIT"

        subtype_counts[route if is_pos else "NEGATIVE"] += 1
        if is_pos:
            scout_pos_all.add(lid)
            g_ver = passed
            g_2d = float(cnn2d_p.get("FAKE_HAIRPIN", 1.0)) < 0.70
            g_fold = bool(s3.get("bridge_fold_valid"))
            tpn_bp = int(tpn_m.get("tpn_total", 0) or 0)
            tpn_tier = str(tpn_m.get("edit_potential_tier", "WEAK"))
            g_tpn = tpn_bp >= 7 or bool(tpn_m.get("half_match_detected"))
            if g_ver:
                gate_stats["pass_verifier"] += 1
            if g_2d:
                gate_stats["pass_2d_cnn"] += 1
            if g_fold:
                gate_stats["pass_fold"] += 1
            if g_tpn:
                gate_stats["pass_tpn"] += 1
            tpn_counts[tpn_tier] += 1

            rec_info = {
                "locus_id": lid,
                "assembly": row_by_id[lid]["assembly"],
                "contig_id": row_by_id[lid]["contig_id"],
                "hmm_name": row_by_id[lid]["hmm_name"],
                "hmm_evalue": float(row_by_id[lid]["evalue"]),
                "aa_len": int(row_by_id[lid]["aa_len"]),
                "pred_subtype": route,
                "ncr_side": parsed.get("ncr_side"),
                "rna_start": parsed.get("rna_start"),
                "rna_end": parsed.get("rna_end"),
                "rna_len": parsed.get("rna_len"),
                "mfe_kcal_mol": s3.get("mfe_kcal_mol"),
                "n_stems": fold_m.get("n_stems"),
                "paired_frac": fold_m.get("paired_frac"),
                "cnn2d_fake_prob": round(float(cnn2d_p.get("FAKE_HAIRPIN", 1.0)), 4),
                "cnn2d_subtype_prob": round(float(cnn2d_p.get("IS110_FOLD" if route == "IS110" else "IS1111_FOLD", 0.0)), 4),
                "tpn_total": tpn_bp,
                "tpn_tier": tpn_tier,
                "isfinder_pident": pident,
                "isfinder_target": isf_target,
                "is_remote_lt30": pident < 30.0,
                "four_gate_passed": bool(g_ver and g_2d and g_fold and g_tpn),
                "brain_used": "cloud_pvs_bon3" if lid in cloud_map else "local_v6_1_7b",
                "boundary_source": s3.get("source"),
            }
            if rec_info["four_gate_passed"]:
                scout_four_gate_active.add(lid)
                all_active_records.append(rec_info)
                if pident < 30.0:
                    remote_lt30_active.append(rec_info)

    # 6. 挑选 Top 10 高 TPN (HIGH / STANDARD 优先，其次高 TPN + 远源新颖) 候选系统（按 assembly 去重保证物种多样性）
    tier_rank = {
        "HIGH_DONOR_MATCH_NO_EMPTY_SITE": 4,
        "HIGH_DUAL_EDIT_POTENTIAL": 4,
        "STANDARD_DONOR_MATCH_NO_EMPTY_SITE": 3,
        "STANDARD_EDIT_POTENTIAL": 3,
        "HALF_MATCH_EXPANDED_CANDIDATE": 2,
        "WEAK": 1,
    }
    high_std = [r for r in all_active_records if tier_rank.get(r["tpn_tier"], 0) >= 3]
    pool_top = high_std if len(high_std) >= 10 else all_active_records
    # 排序：优先 HIGH/STANDARD -> 远源低同源度新系统 -> 高 TPN -> 高 2D CNN 置信 -> 更低 MFE
    pool_top_sorted = sorted(
        pool_top,
        key=lambda r: (
            tier_rank.get(r["tpn_tier"], 0),
            1 if r["isfinder_pident"] < 30.0 else (0.5 if r["isfinder_pident"] < 50.0 else 0.0),
            r["tpn_total"],
            r["cnn2d_subtype_prob"],
            -float(r["mfe_kcal_mol"] or 0.0),
        ),
        reverse=True,
    )
    top10: list[dict[str, Any]] = []
    seen_asm: set[str] = set()
    for r in pool_top_sorted:
        if r["assembly"] not in seen_asm:
            top10.append(r)
            seen_asm.add(r["assembly"])
        if len(top10) >= 10:
            break
    if len(top10) < 10:
        for r in pool_top_sorted:
            if r["locus_id"] not in {x["locus_id"] for x in top10}:
                top10.append(r)
            if len(top10) >= 10:
                break

    org_map = fetch_assembly_organisms([r["assembly"] for r in top10])
    for r in top10:
        r["organism"] = org_map.get(r["assembly"], r["assembly"])

    total_elapsed = round(time.perf_counter() - t_all, 2)
    n_total = len(loci_ids)
    summary = {
        "version": "v6.1_phase3_discovery_187",
        "n_genomes_compact_db": 187,
        "n_genomes_with_hmmer_hits": int(df_raw["assembly"].nunique()),
        "n_hmmer_candidates": n_total,
        "throughput": {
            "total_pipeline_sec": total_elapsed,
            "inference_plus_cloud_sec": inf_elapsed,
            "loci_per_min_inference": round(n_total / max(inf_elapsed / 60.0, 1e-3), 2),
            "cloud_escalated_count": len(escalate_ids),
            "cloud_escalation_ratio": round(len(escalate_ids) / max(n_total, 1), 4),
            "cloud_escalation_rule": "(not local_verifier_passed) OR (entropy >= 0.90) -> PVS-BoN-3",
            "cloud_api_stats": cloud_stats,
        },
        "set_comparison_blastp_vs_hmmer_vs_scout": {
            "hmmer_pfam_hits": len(hmmer_set),
            "blastp_isfinder_ge30_hits": len(blastp_isfinder_set),
            "scout_v6_1_positive_all": len(scout_pos_all),
            "scout_v6_1_four_gate_active": len(scout_four_gate_active),
            "overlap_blastp_and_scout_active": len(blastp_isfinder_set & scout_four_gate_active),
            "scout_active_only_remote_lt30_missed_by_blastp": len(scout_four_gate_active - blastp_isfinder_set),
            "blastp_only_filtered_as_inactive_or_neg": len(blastp_isfinder_set - scout_four_gate_active),
            "hmmer_only_neither_blastp_nor_scout_active": len(hmmer_set - blastp_isfinder_set - scout_four_gate_active),
            "remote_lt30_active_count": len(remote_lt30_active),
            "remote_lt30_subtype_dist": dict(Counter(r["pred_subtype"] for r in remote_lt30_active)),
        },
        "four_gate_pseudogene_filter": {
            "n_hmmer_input": n_total,
            "n_scout_positive": len(scout_pos_all),
            "n_pass_verifier": int(gate_stats["pass_verifier"]),
            "n_pass_2d_cnn": int(gate_stats["pass_2d_cnn"]),
            "n_pass_bridge_fold": int(gate_stats["pass_fold"]),
            "n_pass_tpn_ge7": int(gate_stats["pass_tpn"]),
            "n_pass_all_four_gates": len(scout_four_gate_active),
            "active_retention_rate": round(len(scout_four_gate_active) / max(n_total, 1), 4),
            "inactive_pseudogene_filtered_rate": round(1.0 - len(scout_four_gate_active) / max(n_total, 1), 4),
            "subtype_counts_all_794": dict(subtype_counts),
            "tpn_tier_counts_positive": dict(tpn_counts),
            "high_or_standard_tpn_active_count": len(high_std),
        },
        "top10_novel_high_tpn_systems": top10,
    }

    Path("results/v6_1_phase3_discovery_187_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(top10).to_csv("results/v6_1_top10_novel_systems.tsv", sep="\t", index=False)
    print("\n[DONE] Saved 187-genome discovery summary -> results/v6_1_phase3_discovery_187_summary.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "top10_novel_high_tpn_systems"}, ensure_ascii=False, indent=2))
    print("\n=== TOP 10 HIGH-TPN NOVEL CANDIDATES ===")
    for i, r in enumerate(top10, 1):
        print(
            f"  #{i:02d} {r['locus_id']} | {r['organism']} | {r['pred_subtype']} ({r['ncr_side']}) | "
            f"ISfinder={r['isfinder_pident']}% | len={r['rna_len']}nt MFE={r['mfe_kcal_mol']} stems={r['n_stems']} "
            f"2DCNN={r['cnn2d_subtype_prob']} | TPN={r['tpn_total']}bp ({r['tpn_tier']})"
        )


if __name__ == "__main__":
    main()
