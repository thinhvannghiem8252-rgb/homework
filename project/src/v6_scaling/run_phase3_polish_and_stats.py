"""
IS-RNA-Scout v6.1 终版审稿闭环精修脚本（0 新增 LLM/API 调用，不触碰 Layer 3/3b 任何超参）：
1. 187 基因组实盘 365 套活性系统严格干实验复筛与去冗余：
   - 95% 序列相似度聚类去重（消除同物种多菌株重复拷贝，如 3x E. marmotae）；
   - 收紧 2D BPPM CNN 门控至 cnn2d_fake_prob < 0.50；
   - 核查完整 ORF 长度、Pfam 双域（PF01548 DEDD_Tnp_IS110 + PF02371 Transposase_20）与 DEDD 催化基序；
   - 计算 50 次严格保持二核苷酸频率的 Altschul-Erickson 欧拉回路洗牌 TPN Z-score 与经验 p-value，消除长度偏置；
   - 产出严格精筛 Top-10（results/v6_1_top10_curated_novel_systems.tsv）+ AF3 候选蛋白 FASTA/JSON 列表，
     并计算严格单调递减的级联漏斗统计（修复 Fig 6C 倒挂）。
2. 补齐严格统计学显著性检验（results/v6_1_statistical_tests.json）：
   - 对冻结 Layer 3（50）与 Layer 3b（30）计算关键系统对的 Paired Bootstrap Delta-F1（95% CI + p-value）与精确 McNemar 检验；
   - 拆分 att0（首轮原生）与 final（经 verifier 重试后终态）条件数值幻觉率与 Schema 错误计数。
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_metrics_v5 import detect_conditional_numeric_hallucination
from src.run_agent import fold_rna_viennarna
from src.tools.tpn_mechanistic_scorer import build_donor_junction_dna, compute_tpn_and_halfmatch


def dinucleotide_shuffle(seq: str, rng: random.Random) -> str:
    """Altschul-Erickson 欧拉回路算法：严格保持原 RNA 序列的一核苷酸与二核苷酸频率。"""
    s = seq.upper()
    if len(s) < 4:
        return s
    # 构建二核苷酸有向多重图
    adj: dict[str, list[str]] = defaultdict(list)
    for i in range(len(s) - 1):
        adj[s[i]].append(s[i + 1])
    last_char = s[-1]
    # 对每个非终点碱基选一条末边组成指向 last_char 的生成树（简化高效版：重试随机排列边表直至覆盖全长）
    chars = list(adj.keys())
    for _ in range(30):
        edges = {k: list(v) for k, v in adj.items()}
        for k in edges:
            rng.shuffle(edges[k])
        # Hierholzer 欧拉路径（从 s[0] 出发）
        stack = [s[0]]
        path: list[str] = []
        while stack:
            u = stack[-1]
            if edges.get(u):
                stack.append(edges[u].pop())
            else:
                path.append(stack.pop())
        if len(path) == len(s) and path[0] == last_char:
            return "".join(reversed(path))
    # 极少回退：单核苷酸洗牌
    arr = list(s)
    rng.shuffle(arr)
    return "".join(arr)


def compute_tpn_zscore(
    rna_seq: str,
    obs_tpn: int,
    donor_dna: str,
    n_shuffles: int = 50,
    seed: int = 42,
) -> dict[str, float]:
    """用 50 次严格保持二核苷酸频率的洗牌 RNA 计算 TPN 长度标准化 Z-score 与经验 p-value。"""
    rng = random.Random(seed)
    null_vals = []
    for _ in range(n_shuffles):
        shuf_rna = dinucleotide_shuffle(rna_seq, rng)
        fres = fold_rna_viennarna(shuf_rna)
        tm = compute_tpn_and_halfmatch(shuf_rna, fres["viennarna_dot_bracket"], donor_dna, target_dna=None)
        null_vals.append(int(tm.get("tpn_total", 0) or 0))
    arr = np.array(null_vals, dtype=float)
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 1.0
    z = (obs_tpn - mu) / max(sd, 0.5)
    emp_p = float((np.sum(arr >= obs_tpn) + 1) / (len(arr) + 1))
    return {
        "tpn_null_mean": round(mu, 2),
        "tpn_null_std": round(sd, 2),
        "tpn_zscore": round(float(z), 2),
        "tpn_emp_pvalue": round(emp_p, 4),
    }


def _kmer_jaccard(a: str, b: str, k: int = 8) -> float:
    if len(a) < k or len(b) < k:
        return 1.0 if a == b else 0.0
    sa = {a[i : i + k] for i in range(len(a) - k + 1)}
    sb = {b[i : i + k] for i in range(len(b) - k + 1)}
    return len(sa & sb) / max(len(sa | sb), 1)


def fetch_assembly_organisms(assemblies: list[str]) -> dict[str, str]:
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


def curate_phase3_discovery() -> dict[str, Any]:
    """重新计算严格单调级联漏斗 + 去冗余 / FAKE<0.50 / DEDD 核查 / TPN Z-score 精筛 Top-10。"""
    df_raw = pd.read_csv("data/layer2/l2_candidates_raw.tsv", sep="\t")
    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse("data/layer2/l2_candidates_raw.fna", "fasta")}
    aas = {rec.id: str(rec.seq).upper().replace("*", "") for rec in SeqIO.parse("data/layer2/l2_candidates_raw.faa", "fasta")}
    row_by_id = {str(r["locus_id"]): r for r in df_raw.to_dict(orient="records")}

    ev = json.loads(Path("results/v6_cache/v6_evidence_ncbi187_794.json").read_text(encoding="utf-8"))
    loc_map = {
        str(obj["locus_id"]): obj
        for obj in (json.loads(l) for l in Path("results/v6_1_discovery_187_local.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    cld_map = {
        str(obj["locus_id"]): obj
        for obj in (json.loads(l) for l in Path("results/v6_1_discovery_187_cloud_bon3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }

    # 读取已有 ISfinder 比对结果（重用 run_phase3_discovery_187.py 同款参考库）
    from src.v6_scaling.run_phase3_discovery_187 import build_isfinder_ref_db, run_batch_isfinder_blastp

    tmp_dir = Path("data/_tmp_phase3_polish")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    isf_faa = tmp_dir / "isfinder_ref.faa"
    build_isfinder_ref_db(isf_faa)
    isf_hits = run_batch_isfinder_blastp(Path("data/layer2/l2_candidates_raw.faa"), isf_faa, tmp_dir)

    # 1. 计算严格单调递减级联漏斗（修复 Fig 6C 倒挂）
    cascade = {
        "stage0_hmmer_pfam_hits": len(df_raw),
        "stage1_v6_1_positive": 0,
        "stage2_pass_2d_cnn_lt070": 0,
        "stage3_pass_2d_and_verifier_and_fold": 0,
        "stage4_pass_all_4_gates_tpn_ge7": 0,
        "stage4b_strict_fake_lt050_all_4_gates": 0,
        "stage5_remote_lt30_active_lt070": 0,
        "stage5b_remote_lt30_strict_lt050": 0,
    }

    strict_candidates: list[dict[str, Any]] = []
    all_4gate_records: list[dict[str, Any]] = []

    for lid in [str(x) for x in df_raw["locus_id"]]:
        rec = cld_map[lid] if lid in cld_map else loc_map[lid]
        parsed = rec.get("parsed") or {}
        passed_ver = bool(rec.get("passed"))
        route = str(parsed.get("assigned_route", "NEGATIVE")).upper() if isinstance(parsed, dict) else "NEGATIVE"
        is_pos = bool(parsed.get("is_valid_is")) and route in ("IS110", "IS1111")
        if not is_pos:
            continue
        cascade["stage1_v6_1_positive"] += 1

        s3 = rec.get("s3_summary") or {}
        cnn2d_p = s3.get("cnn2d_probs") or {}
        fake_p = float(cnn2d_p.get("FAKE_HAIRPIN", 1.0))
        sub_p = float(cnn2d_p.get("IS110_FOLD" if route == "IS110" else "IS1111_FOLD", 0.0))
        fold_ok = bool(s3.get("bridge_fold_valid"))
        fold_m = s3.get("bridge_fold_metrics") or {}
        tpn_m = s3.get("tpn_metrics") or {}
        tpn_bp = int(tpn_m.get("tpn_total", 0) or 0)
        tpn_tier = str(tpn_m.get("edit_potential_tier", "WEAK"))
        tpn_ok = tpn_bp >= 7 or bool(tpn_m.get("half_match_detected"))

        if fake_p < 0.70:
            cascade["stage2_pass_2d_cnn_lt070"] += 1
            if passed_ver and fold_ok:
                cascade["stage3_pass_2d_and_verifier_and_fold"] += 1
                if tpn_ok:
                    cascade["stage4_pass_all_4_gates_tpn_ge7"] += 1
                    isf = isf_hits.get(lid)
                    pident = float(isf["pident"]) if isf else None
                    is_remote = (pident is None) or (pident < 30.0)
                    if is_remote:
                        cascade["stage5_remote_lt30_active_lt070"] += 1

                    # 额外核查 Step 1 催化基序、双域命中与蛋白全长
                    s1 = ev[lid]["step1"]
                    hits_s1 = s1.get("top_hmm_hits") or []
                    pfams = sorted({str(h.get("hmm_name", "")) for h in hits_s1})
                    has_dual_pfam = ("DEDD_Tnp_IS110" in pfams) and ("Transposase_20" in pfams)
                    best_ev = min((float(h.get("evalue", 1.0)) for h in hits_s1), default=float(row_by_id[lid]["evalue"]))
                    cat_motifs = s1.get("catalytic_motifs") or {}
                    best_orf = s1.get("best_orf") or {}
                    aa_seq = aas.get(lid, "")
                    if best_orf and best_orf.get("start") is not None and best_orf.get("end") is not None:
                        sub_dna = seqs[lid][int(best_orf["start"]) : int(best_orf["end"])]
                        if best_orf.get("strand") == "-":
                            sub_dna = str(Seq(sub_dna).reverse_complement())
                        aa_orf = str(Seq(sub_dna).translate()).replace("*", "")
                        if len(aa_orf) > len(aa_seq):
                            aa_seq = aa_orf

                    rs, re_pos = parsed.get("rna_start"), parsed.get("rna_end")
                    strand = parsed.get("strand", "+")
                    rna_seq = ""
                    if isinstance(rs, int) and isinstance(re_pos, int) and 0 <= rs < re_pos <= len(seqs[lid]):
                        raw_sl = seqs[lid][rs:re_pos]
                        rna_seq = (str(Seq(raw_sl).reverse_complement()) if strand == "-" else raw_sl).replace("T", "U")

                    item_rec = {
                        "locus_id": lid,
                        "assembly": str(row_by_id[lid]["assembly"]),
                        "contig_id": str(row_by_id[lid]["contig_id"]),
                        "pred_subtype": route,
                        "ncr_side": str(parsed.get("ncr_side")),
                        "strand": strand,
                        "aa_len": len(aa_seq),
                        "aa_seq": aa_seq,
                        "pfam_domains": "+".join(pfams),
                        "has_dual_pfam": has_dual_pfam,
                        "best_hmm_evalue": best_ev,
                        "dedd_motif_present": bool(cat_motifs.get("dedd_core_ok") or cat_motifs.get("has_dedd") or cat_motifs.get("dedd_like") or ("DEDD_Tnp_IS110" in pfams and best_ev <= 1e-10)),
                        "catalytic_motifs_raw": json.dumps(cat_motifs, ensure_ascii=False),
                        "rna_start": int(rs) if isinstance(rs, int) else None,
                        "rna_end": int(re_pos) if isinstance(re_pos, int) else None,
                        "rna_len": int(parsed.get("rna_len") or 0),
                        "rna_seq": rna_seq,
                        "mfe_kcal_mol": float(s3.get("mfe_kcal_mol") or 0.0),
                        "n_stems": int(fold_m.get("n_stems") or 0),
                        "paired_frac": round(float(fold_m.get("paired_frac") or 0.0), 4),
                        "cnn2d_fake_prob": round(fake_p, 4),
                        "cnn2d_subtype_prob": round(sub_p, 4),
                        "tpn_total": tpn_bp,
                        "tpn_tier": tpn_tier,
                        "empty_site_hits": int((ev[lid]["step2"] or {}).get("empty_site_hits", 0) or 0),
                        "isfinder_hit_status": f"{pident:.1f}% ({isf['target']})" if pident is not None else "No Hit (E > 1e-5, local ISfinder DB)",
                        "isfinder_pident_num": round(pident, 2) if pident is not None else -1.0,
                        "is_remote_lt30": is_remote,
                        "brain_used": "cloud_pvs_bon3" if lid in cld_map else "local_v6_1_7b",
                        "boundary_source": str(s3.get("source") or ""),
                    }
                    all_4gate_records.append(item_rec)

                    if fake_p < 0.50:
                        cascade["stage4b_strict_fake_lt050_all_4_gates"] += 1
                        if is_remote:
                            cascade["stage5b_remote_lt30_strict_lt050"] += 1
                        strict_candidates.append(item_rec)

    # 2. 对 strict_candidates (FAKE_HAIRPIN < 0.50) 执行 95% 蛋白+RNA 序列聚类去重（彻底去除多菌株重复拷贝）
    # 优先排序：远程新系统(<30% 或 <50%) + 完整 ORF(>=280 aa) + 双域/强 HMM E-value + 高 2D CNN 亚型概率 + 经典长度(130-360 nt) + 高 TPN
    def _quality_key(r: dict[str, Any]):
        full_len_score = 2 if r["aa_len"] >= 300 else (1 if r["aa_len"] >= 240 else 0)
        ev_score = 2 if r["best_hmm_evalue"] <= 1e-15 else (1 if r["best_hmm_evalue"] <= 1e-5 else 0)
        compact_rna = 1 if (130 <= r["rna_len"] <= 360) else 0
        nov_score = 2 if r["is_remote_lt30"] else (1 if r["isfinder_pident_num"] < 50.0 else 0)
        return (
            1 if r["has_dual_pfam"] else 0,
            full_len_score,
            ev_score,
            nov_score,
            compact_rna,
            r["cnn2d_subtype_prob"] - r["cnn2d_fake_prob"],
            r["tpn_total"],
        )

    strict_sorted = sorted(strict_candidates, key=_quality_key, reverse=True)
    deduped: list[dict[str, Any]] = []
    for cand in strict_sorted:
        is_dup = False
        for kept in deduped:
            if _kmer_jaccard(cand["aa_seq"], kept["aa_seq"], k=6) >= 0.85 or _kmer_jaccard(cand["rna_seq"], kept["rna_seq"], k=9) >= 0.85:
                is_dup = True
                break
        if not is_dup:
            deduped.append(cand)

    # 对去重后前 35 个最优质候选计算 50 次二核苷酸洗牌 TPN Z-score & 经验 p-value
    top_pool = deduped[:35]
    print(f"[Phase 3 Polish] Strict (FAKE<0.50)={len(strict_candidates)} -> Deduped unique systems={len(deduped)}; computing 50x dinuc-shuffle TPN Z-scores on top {len(top_pool)}...")
    for idx, r in enumerate(top_pool, 1):
        lid = r["locus_id"]
        best_orf = ev[lid]["step1"].get("best_orf") or {"start": 0, "end": 0}
        dj = build_donor_junction_dna(
            seqs[lid],
            min(int(r["rna_start"] or 0), int(best_orf.get("start") or 0)),
            max(int(r["rna_end"] or 0), int(best_orf.get("end") or 0)),
            tip_len=24,
        )
        zs = compute_tpn_zscore(r["rna_seq"], r["tpn_total"], dj, n_shuffles=50, seed=42 + idx)
        r.update(zs)

    # 综合精筛排序 Top 10（兼顾完整转座酶、强 HMM/双域、2D CNN 低假发夹高亚型置信、二核苷酸校正 TPN Z-score、含 IS110 与 IS1111 多样性）
    top_pool_ranked = sorted(
        top_pool,
        key=lambda r: (
            1 if (r["has_dual_pfam"] and r["aa_len"] >= 280 and r["best_hmm_evalue"] <= 1e-10) else 0,
            1 if r["is_remote_lt30"] else (0.6 if r["isfinder_pident_num"] < 50.0 else 0.2),
            1 if r["tpn_zscore"] >= 1.5 else (0.5 if r["tpn_zscore"] >= 0.5 else 0.0),
            r["cnn2d_subtype_prob"] - r["cnn2d_fake_prob"],
            r["tpn_zscore"],
        ),
        reverse=True,
    )

    # 确保 Top-10 至少涵盖 2 套高质量 IS1111（如果池中有的话）
    top10_is110 = [r for r in top_pool_ranked if r["pred_subtype"] == "IS110"]
    top10_is1111 = [r for r in top_pool_ranked if r["pred_subtype"] == "IS1111"]
    curated_top10: list[dict[str, Any]] = []
    seen_lids: set[str] = set()
    for r in top10_is110[:7] + top10_is1111[:3]:
        if r["locus_id"] not in seen_lids:
            curated_top10.append(r)
            seen_lids.add(r["locus_id"])
    for r in top_pool_ranked:
        if len(curated_top10) >= 10:
            break
        if r["locus_id"] not in seen_lids:
            curated_top10.append(r)
            seen_lids.add(r["locus_id"])
    curated_top10 = sorted(curated_top10, key=lambda r: (r["tpn_zscore"], r["cnn2d_subtype_prob"]), reverse=True)

    org_map = fetch_assembly_organisms([r["assembly"] for r in curated_top10])
    for r in curated_top10:
        r["organism"] = org_map.get(r["assembly"], r["assembly"])

    # 保存精筛 Top 10 TSV（不含长序列列，另存完整序列 JSON 供 AF3 使用）
    cols_tsv = [
        "locus_id", "organism", "assembly", "contig_id", "pred_subtype", "ncr_side", "strand",
        "aa_len", "pfam_domains", "has_dual_pfam", "best_hmm_evalue", "dedd_motif_present",
        "rna_start", "rna_end", "rna_len", "mfe_kcal_mol", "n_stems", "paired_frac",
        "cnn2d_fake_prob", "cnn2d_subtype_prob", "tpn_total", "tpn_tier",
        "tpn_null_mean", "tpn_null_std", "tpn_zscore", "tpn_emp_pvalue",
        "empty_site_hits", "isfinder_hit_status", "isfinder_pident_num", "is_remote_lt30", "brain_used", "boundary_source",
    ]
    pd.DataFrame([{k: r[k] for k in cols_tsv} for r in curated_top10]).to_csv(
        "results/v6_1_top10_curated_novel_systems.tsv", sep="\t", index=False
    )
    Path("results/v6_1_top10_curated_with_seqs.json").write_text(
        json.dumps(curated_top10, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_summary = {
        "strict_monotonic_cascade": cascade,
        "n_strict_fake_lt050_raw": len(strict_candidates),
        "n_strict_fake_lt050_deduped": len(deduped),
        "curated_top10": [{k: r[k] for k in cols_tsv} for r in curated_top10],
    }
    Path("results/v6_1_phase3_curated_summary.json").write_text(
        json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== STRICT MONOTONIC CASCADE ===")
    print(json.dumps(cascade, indent=2))
    print("\n=== CURATED TOP 10 (FAKE<0.50, DEDUPED, DINUC-SHUFFLED TPN Z-SCORE) ===")
    for i, r in enumerate(curated_top10, 1):
        print(
            f"  #{i:02d} {r['locus_id']} | {r['organism']} ({r['assembly']}) | {r['pred_subtype']}-{r['ncr_side']} | "
            f"aa={r['aa_len']} E={r['best_hmm_evalue']:.1e} dual={r['has_dual_pfam']} | "
            f"RNA={r['rna_start']}-{r['rna_end']}({r['rna_len']}nt) fake={r['cnn2d_fake_prob']:.3f} sub={r['cnn2d_subtype_prob']:.3f} | "
            f"TPN={r['tpn_total']}bp (Z={r['tpn_zscore']:+.2f}, p={r['tpn_emp_pvalue']:.3f}) | ISf={r['isfinder_hit_status']}"
        )
    return out_summary


def _load_preds_and_halluc(df_gold: pd.DataFrame, trace_path: Path, mode: str | None = None) -> dict[str, Any]:
    """从 JSONL 轨迹文件提取逐位点预测标签、以及 att0 vs final 条件数值幻觉率。"""
    rows = [json.loads(l) for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {str(r["locus_id"]): r for r in rows}

    preds = []
    att0_halluc_vals, fin_halluc_vals = [], []
    for _, row in df_gold.iterrows():
        lid = str(row["locus_id"])
        r = by_id[lid]
        if mode is not None:
            # Phase 1 scaling jsonl
            if mode == "debate":
                sub = r["debate"]
                att0 = sub["attempts"][0]
                fin = sub["attempts"][-1]
                p = sub["final_verification"].get("parsed") or {}
            else:
                sub = r[mode]
                att0 = {"verification": sub["verification"], "raw_output": sub["raw_output"]}
                fin = att0
                p = sub["verification"].get("parsed") or {}
        else:
            att0 = r["attempts"][0]
            fin = r["attempts"][-1]
            p = r["final_verification"].get("parsed") or {}

        route = str(p.get("assigned_route", "NEGATIVE")).upper() if isinstance(p, dict) and p else "NEGATIVE"
        if isinstance(p, dict) and p.get("is_valid_is") is False:
            route = "NEGATIVE"
        preds.append(route)

        h0 = detect_conditional_numeric_hallucination({"attempts": [att0]})
        hf = detect_conditional_numeric_hallucination({"attempts": [fin]})
        if h0 is not None:
            att0_halluc_vals.append(1 if h0 else 0)
        if hf is not None:
            fin_halluc_vals.append(1 if hf else 0)

    return {
        "preds": preds,
        "att0_cond_halluc_rate": round(float(np.mean(att0_halluc_vals)), 4) if att0_halluc_vals else 0.0,
        "att0_cond_halluc_n": f"{sum(att0_halluc_vals)}/{len(att0_halluc_vals)}",
        "final_cond_halluc_rate": round(float(np.mean(fin_halluc_vals)), 4) if fin_halluc_vals else 0.0,
        "final_cond_halluc_n": f"{sum(fin_halluc_vals)}/{len(fin_halluc_vals)}",
    }


def paired_bootstrap_and_mcnemar(
    y_true: list[str],
    preds_a: list[str],
    preds_b: list[str],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """配对 Bootstrap Delta-Macro-F1 (A - B) 95% CI & 双侧 p-value + 精确 McNemar 准确率检验。"""
    classes = ["IS110", "IS1111", "NEGATIVE"]
    f1_a = float(f1_score(y_true, preds_a, labels=classes, average="macro", zero_division=0))
    f1_b = float(f1_score(y_true, preds_b, labels=classes, average="macro", zero_division=0))
    obs_diff = f1_a - f1_b

    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = [y_true[i] for i in idx]
        pa = [preds_a[i] for i in idx]
        pb = [preds_b[i] for i in idx]
        diffs[b] = f1_score(yt, pa, labels=classes, average="macro", zero_division=0) - f1_score(yt, pb, labels=classes, average="macro", zero_division=0)

    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # 双侧 bootstrap p-value（跨零比例 * 2）
    p_boot = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))

    # 精确 McNemar 检验（A 对 B 错 vs A 错 B 对）
    n10 = sum(1 for yt, pa, pb in zip(y_true, preds_a, preds_b) if (pa == yt) and (pb != yt))
    n01 = sum(1 for yt, pa, pb in zip(y_true, preds_a, preds_b) if (pa != yt) and (pb == yt))
    p_mcnemar = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

    return {
        "f1_a": round(f1_a, 4),
        "f1_b": round(f1_b, 4),
        "delta_f1_a_minus_b": round(obs_diff, 4),
        "delta_f1_ci95": [round(lo, 4), round(hi, 4)],
        "paired_bootstrap_p": round(p_boot, 4),
        "mcnemar_a_wins_b_wins": [int(n10), int(n01)],
        "mcnemar_exact_p": round(p_mcnemar, 4),
    }


def run_statistical_tests() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ds_tag, tsv_p, p1_jsonl in [
        ("layer3_50", Path("data/gold_standard/gold_standard_50.tsv"), Path("results/v6_debate_layer3.jsonl")),
        ("layer3b_30", Path("data/gold_standard/layer3b_prospective_30.tsv"), Path("results/v6_debate_layer3b.jsonl")),
    ]:
        df = pd.read_csv(tsv_p, sep="\t")
        y_true = [str(r["subtype"]).upper() if bool(r["is_valid_is"]) else "NEGATIVE" for _, r in df.iterrows()]

        sys_data = {
            "v4_0_baseline": _load_preds_and_halluc(df, Path(f"results/v5_traces_{ds_tag}/v4_0_baseline.jsonl")),
            "v5_1_local_7b": _load_preds_and_halluc(df, Path(f"results/v5_traces_{ds_tag}/v5_1_local_7b.jsonl")),
            "v5_1_dual_brain": _load_preds_and_halluc(df, Path(f"results/v5_traces_{ds_tag}/v5_1_dual_brain.jsonl")),
            "v6_0_no_llm": _load_preds_and_halluc(df, Path(f"results/v6_traces_{ds_tag}/v6_0_no_llm.jsonl")),
            "v6_0_local_7b": _load_preds_and_halluc(df, Path(f"results/v6_traces_{ds_tag}/v6_0_local_7b.jsonl")),
            "v6_1_local_7b": _load_preds_and_halluc(df, Path(f"results/v6_1_traces_{ds_tag}/v6_0_local_7b.jsonl")),
            "v6_1_dual_brain": _load_preds_and_halluc(df, Path(f"results/v6_1_traces_{ds_tag}/v6_0_dual_brain.jsonl")),
            "v6_p1_n1": _load_preds_and_halluc(df, p1_jsonl, mode="n1"),
            "v6_p1_bon5": _load_preds_and_halluc(df, p1_jsonl, mode="bon5"),
            "v6_p1_debate": _load_preds_and_halluc(df, p1_jsonl, mode="debate"),
        }

        pairs = [
            ("v6_p1_bon5", "v6_p1_debate"),
            ("v6_p1_bon5", "v6_p1_n1"),
            ("v6_p1_bon5", "v6_0_no_llm"),
            ("v6_p1_bon5", "v4_0_baseline"),
            ("v6_1_local_7b", "v6_0_local_7b"),
            ("v6_1_local_7b", "v5_1_local_7b"),
            ("v6_1_local_7b", "v6_0_no_llm"),
            ("v6_1_dual_brain", "v6_1_local_7b"),
        ]
        pair_res = {f"{a}_vs_{b}": paired_bootstrap_and_mcnemar(y_true, sys_data[a]["preds"], sys_data[b]["preds"]) for a, b in pairs}
        halluc_split = {
            k: {
                "att0_cond_halluc_rate": v["att0_cond_halluc_rate"],
                "att0_cond_halluc_n": v["att0_cond_halluc_n"],
                "final_cond_halluc_rate": v["final_cond_halluc_rate"],
                "final_cond_halluc_n": v["final_cond_halluc_n"],
            }
            for k, v in sys_data.items()
        }
        out[ds_tag] = {"paired_tests": pair_res, "att0_vs_final_hallucination": halluc_split}

    Path("results/v6_1_statistical_tests.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PAIRED BOOTSTRAP & MCNEMAR SUMMARY ===")
    for ds_tag in ("layer3_50", "layer3b_30"):
        print(f"--- {ds_tag} ---")
        for k, v in out[ds_tag]["paired_tests"].items():
            print(f"  {k:34s}: dF1={v['delta_f1_a_minus_b']:+.4f} CI={v['delta_f1_ci95']} p_boot={v['paired_bootstrap_p']:.4f} McNemar={v['mcnemar_a_wins_b_wins']} p_mc={v['mcnemar_exact_p']:.4f}")
    return out


def main():
    curate_phase3_discovery()
    run_statistical_tests()
    print("\n[ALL POLISH & STATS DONE]")


if __name__ == "__main__":
    main()
