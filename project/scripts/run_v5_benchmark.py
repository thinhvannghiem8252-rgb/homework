"""
IS-RNA-Scout v5.1 全量统一评测引擎（scripts/run_v5_benchmark.py）
同时支持在 Layer 3（50 例迭代对比）与 Layer 3b（30 例严格单次前瞻盲测）上同台评估全部 6 组系统：
1) v4_0_baseline       : v4.0 冻结基线（原始 ESM-2 + 旧版 IR 回退 + dpo_e1_best）
2) v4_5_no_llm         : 纯 AI 组件基线（Bayesian + 1D/2D CNN + TPN + 可选 PPO，无 DeepSeek LLM）
3) v4_5_local_7b       : v4.5 本地 7B（Bayesian + 1D/2D CNN + TPN + 多假设编排 + v5.1 Verifier，无云端）
4) v4_5_dual_brain     : v4.5 双脑级联（本地 7B + 不确定性/冲突升级云端 deepseek-pro，2.2s 节流，API 占比控在 20–30%）
5) v5_1_local_7b       : v5.1 本地 7B（+ RLVR / On-Policy DPO 7B + PPO 8 步边界精修，无云端）
6) v5_1_dual_brain     : v5.1 完整双脑（+ RLVR / On-Policy DPO 7B + PPO 精修 + 双脑级联）
使用 scripts/eval_metrics_v5.py 计算解耦版条件数值幻觉率与 95% Bootstrap CI，并统计 TPN 编辑潜力分级与 API 调用率。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from peft import PeftModel
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from scripts.eval_metrics_v5 import bootstrap_ci, detect_conditional_numeric_hallucination
from src.models.bayesian_calibrator import BayesianMultimodalFusion, EscalationPolicy
from src.models.cnn1d_boundary import BoundaryDilatedCNN1D, encode_dna_onehot
from src.models.cnn2d_bppm import BPPMNet2D, compute_bppm_matrix
from src.models.dual_brain_orchestrator import DualBrainOrchestrator
from src.models.ppo_boundary_refiner import BoundaryRefinementEnv, PPOBoundaryRefiner, fast_mfe_fold_metrics
from src.run_agent import (
    SYSTEM_PROMPT,
    call_genai_api,
    extract_candidate_rna_window,
    fold_rna_viennarna,
    run_step1_protein_scan,
)
from src.tools.dna_boundary_caller import run_is110_minimap2, scan_is1111_subterminal_ir
from src.tools.tpn_mechanistic_scorer import build_donor_junction_dna, compute_tpn_and_halfmatch
from src.tools.verifier import extract_strict_json, verify_online

os.environ["HF_HUB_OFFLINE"] = "1"
BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"
ESM2_BASE = "facebook/esm2_t33_650M_UR50D"
COMPACT_DB = "data/ncbi_compact_db/compact_db.fa"
HMM_PATH = "data/hmms/is_transposase.hmm"


class Local7BRunner:
    def __init__(self, adapter_dir: str):
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map={"": 0}, torch_dtype=torch.bfloat16, local_files_only=True)
        self.model = PeftModel.from_pretrained(base, adapter_dir)
        self.model.eval()

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 384) -> str:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=3072).to(self.model.device)
        if enc["input_ids"].shape[1] >= 2950:
            raise RuntimeError(f"Prompt unexpectedly long ({enc['input_ids'].shape[1]} tokens), refusing silent truncation")
        with torch.no_grad():
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)

    def close(self):
        del self.model
        torch.cuda.empty_cache()


def make_paced_cloud_api():
    def api_call(msgs: list[dict[str, str]]) -> str:
        last_err = None
        for retry in range(8):
            try:
                time.sleep(2.2)
                return call_genai_api(msgs, temperature=0.1, max_tokens=800)
            except Exception as exc:
                last_err = exc
                wait_s = min(90.0, 10.0 * (retry + 1) + random.uniform(1.0, 3.0))
                print(f"  [API retry {retry+1}/8] {type(exc).__name__} -> sleep {wait_s:.1f}s")
                time.sleep(wait_s)
        raise RuntimeError(f"Cloud API failed: {last_err}")
    return api_call


def batch_esm2_score(aa_list: list[str], adapter_dir: str = "models/esm2_650m_lora_best") -> list[dict[str, float]]:
    tok = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
    base = AutoModelForSequenceClassification.from_pretrained(ESM2_BASE, num_labels=3, torch_dtype=torch.bfloat16, local_files_only=True)
    model = PeftModel.from_pretrained(base, adapter_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    out = []
    for i in range(0, len(aa_list), 16):
        chunk = aa_list[i : i + 16]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().tolist()
        for p in probs:
            out.append({"OTHER_OR_NEG": round(p[0], 4), "IS110": round(p[1], 4), "IS1111": round(p[2], 4)})
    del model, base
    torch.cuda.empty_cache()
    return out


def orient_and_cnn1d_windows(
    cnn1d: BoundaryDilatedCNN1D,
    seq: str,
    orf_s: int,
    orf_e: int,
    strand: str,
    side: str,
    device: str,
) -> list[dict[str, Any]]:
    """
    使用 1D 空洞 CNN 在 ORF 指定侧翼（LE/RE）预测 Top-2 物理合法候选窗口（锚定紧邻 ORF 一端，仅解码远端自由边界）：
    - 生物学硬约束：Bridge/seekRNA 非编码区紧邻转座酶 ORF 边界（LE 贴合 ORF 5' 端，RE 贴合 ORF 3' 端），
      杜绝 1D CNN 在宿主侧翼 DNA 中浮游截出脱离 ORF 的伪窗口。
    """
    n = len(seq)
    use_left = (strand == "+" and side == "LE") or (strand == "-" and side == "RE")
    # 提取覆盖 ORF 边界两侧的 1200 bp 窗口（与训练期 L=1200 对齐）
    anchor_g = orf_s if use_left else orf_e
    if use_left:
        fl_s = max(0, anchor_g - 750)
        fl_e = min(n, fl_s + 1200)
        fl_s = max(0, fl_e - 1200)
    else:
        fl_e = min(n, anchor_g + 750)
        fl_s = max(0, fl_e - 1200)
        fl_e = min(n, fl_s + 1200)

    sub = seq[fl_s:fl_e]
    L = len(sub)
    if L < 200:
        return []
    anchor_rel = anchor_g - fl_s
    if strand == "-":
        sub_o = str(Seq(sub).reverse_complement())
        anchor_o = L - anchor_rel
    else:
        sub_o = sub
        anchor_o = anchor_rel

    x = torch.from_numpy(encode_dna_onehot(sub_o, target_len=L)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(cnn1d(x))[0].cpu().numpy()  # (3, L)
    p5, p_in, p3 = probs[0], probs[1], probs[2]

    # 在定向 5'->3' 坐标中：LE 位于 anchor_o 左侧 [s, anchor_o)，RE 位于 anchor_o 右侧 [anchor_o, e)
    scored: list[dict[str, Any]] = []
    if side == "LE":
        lo_s = max(0, anchor_o - 430)
        hi_s = max(lo_s, anchor_o - 110)
        for s in range(lo_s, hi_s + 1):
            wlen = anchor_o - s
            if 110 <= wlen <= 430:
                sc = float(0.55 * p5[s] + 0.45 * np.mean(p_in[s:anchor_o]))
                scored.append({"s_o": s, "e_o": anchor_o, "score": sc})
    else:
        lo_e = min(L, anchor_o + 110)
        hi_e = min(L, anchor_o + 430)
        for e in range(lo_e, hi_e + 1):
            wlen = e - anchor_o
            if 110 <= wlen <= 430:
                sc = float(0.55 * p3[e - 1] + 0.45 * np.mean(p_in[anchor_o:e]))
                scored.append({"s_o": anchor_o, "e_o": e, "score": sc})

    scored.sort(key=lambda d: d["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    for c in scored:
        s_o, e_o = c["s_o"], c["e_o"]
        if strand == "-":
            gs, ge = fl_s + (L - e_o), fl_s + (L - s_o)
        else:
            gs, ge = fl_s + s_o, fl_s + e_o
        if all(abs(gs - k["rna_start"]) + abs(ge - k["rna_end"]) >= 35 for k in kept):
            kept.append({
                "rna_start": int(gs),
                "rna_end": int(ge),
                "rna_len": int(ge - gs),
                "cnn1d_score": round(c["score"], 4),
                "source": "cnn1d_dilated",
                "ncr_side": side,
            })
        if len(kept) >= 2:
            break
    return kept


def ppo_refine_window(
    ppo: PPOBoundaryRefiner,
    cnn1d: BoundaryDilatedCNN1D,
    seq: str,
    orf_s: int,
    orf_e: int,
    strand: str,
    side: str,
    init_s: int,
    init_e: int,
    device: str,
) -> tuple[int, int]:
    """用训练好的 PPO 离散精修器在 8 步内精修远端自由边界（保持紧邻 ORF 端锚定防飘移）。"""
    n = len(seq)
    pad = 350
    crop_s = max(0, init_s - pad)
    crop_e = min(n, init_e + pad)
    sub = seq[crop_s:crop_e]
    rel_s, rel_e = init_s - crop_s, init_e - crop_s
    if strand == "-":
        sub_o = str(Seq(sub).reverse_complement())
        L = len(sub_o)
        rel_s, rel_e = L - rel_e, L - rel_s
    else:
        sub_o = sub
        L = len(sub_o)

    x = torch.from_numpy(encode_dna_onehot(sub_o, target_len=L)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(cnn1d(x))[0].cpu().numpy()
    p5, p_in, p3 = probs[0], probs[1], probs[2]
    donor_junc = build_donor_junction_dna(seq, min(init_s, orf_s), max(init_e, orf_e), tip_len=24)

    cache: dict[tuple[int, int], dict[str, float]] = {}
    def scorer(s: int, e: int) -> dict[str, float]:
        s = max(0, min(L - 50, int(s)))
        e = max(s + 50, min(L, int(e)))
        if (s, e) in cache:
            return cache[(s, e)]
        c1d = float(0.4 * p5[max(0, s - 3) : min(L, s + 4)].max() + 0.4 * p3[max(0, e - 3) : min(L, e + 4)].max() + 0.2 * p_in[s:e].mean())
        rna_u = sub_o[s:e].replace("T", "U")
        fold = fast_mfe_fold_metrics(rna_u)
        tpn = compute_tpn_and_halfmatch(rna_u, str(fold["dot_bracket"]), donor_junc, target_dna=None)
        mfe_d = float(np.clip(-float(fold["mfe_per_nt"]) / 0.45, 0.0, 1.0))
        res = {
            "cnn1d_score": c1d,
            "cnn2d_valid_prob": 0.5 * float(fold["paired_frac"]) + 0.5 * mfe_d,
            "paired_frac": float(fold["paired_frac"]),
            "mfe_per_nt": float(fold["mfe_per_nt"]),
            "tpn_score": min(1.0, float(tpn["donor_pairing_bp"]) / 14.0),
        }
        cache[(s, e)] = res
        return res

    env = BoundaryRefinementEnv(rel_s, rel_e, L, scorer, max_steps=8)
    best = ppo.refine(env)
    bs, be = int(best["start"]), int(best["end"])
    if strand == "-":
        gs = crop_s + (L - be)
        ge = crop_s + (L - bs)
    else:
        gs, ge = crop_s + bs, crop_s + be
    # 保护紧邻 ORF 锚定端不被误拉入编码区
    use_left = (strand == "+" and side == "LE") or (strand == "-" and side == "RE")
    if use_left:
        ge = orf_s
    else:
        gs = orf_e
    if not (100 <= ge - gs <= 450):
        return init_s, init_e
    return int(gs), int(ge)


def precompute_v5_evidence(
    dataset_tag: str,
    tsv_path: Path,
    fa_path: Path,
    excl_map: dict[str, list[str]],
    cnn1d: BoundaryDilatedCNN1D,
    cnn2d: BPPMNet2D,
    ppo: PPOBoundaryRefiner | None,
    fusion: BayesianMultimodalFusion,
    device: str,
) -> dict[str, Any]:
    """为整套盲测集一次性预计算确定性 v5.1 工具链证据（含 Top-2 ORF、分级 IR、1D/2D CNN、贝叶斯融合、TPN、可选 PPO 精修窗口）。"""
    cache_p = Path(f"data/gold_standard/.v5_evidence_{dataset_tag}.json")
    df = pd.read_csv(tsv_path, sep="\t")
    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(fa_path), "fasta")}

    if cache_p.exists():
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if len(cached) == len(df) and all(str(r["locus_id"]) in cached for _, r in df.iterrows()):
            print(f"[Evidence] Loaded cached v5 evidence for {dataset_tag} ({len(cached)} loci)")
            return cached

    print(f"[Evidence] Computing v5.1 evidence for {dataset_tag} ({len(df)} loci, Policy B ON)...")
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"v5ev_{dataset_tag}_"))
    raw: dict[str, Any] = {}
    aa_list: list[tuple[str, str]] = []

    for _, row in df.iterrows():
        lid = str(row["locus_id"])
        cid = str(row["contig_id"])
        seq = seqs[cid]
        fa_p = tmp_dir / f"{lid}.fa"
        fa_p.write_text(f">{cid}\n{seq}\n", encoding="utf-8")

        s1 = run_step1_protein_scan(str(fa_p), hmm_path=HMM_PATH, esm2_adapter=None)
        best_orf = s1.get("best_orf")
        aa = ""
        if best_orf:
            sub_dna = seq[best_orf["start"] : best_orf["end"]]
            if best_orf["strand"] == "-":
                sub_dna = str(Seq(sub_dna).reverse_complement())
            aa = str(Seq(sub_dna).translate()).rstrip("*")
        aa_list.append((lid, aa))

        excl = set(excl_map.get(lid, []))
        if s1["prelim_route"] != "NEGATIVE" and best_orf:
            s2 = run_is110_minimap2(
                str(fa_p), COMPACT_DB,
                orf_start=best_orf["start"], orf_end=best_orf["end"], strand=best_orf["strand"],
                exclude_contigs=excl or None,
            )
        else:
            s2 = {"method": "skipped", "empty_site_hits": 0, "subterminal_ir": {"found": False, "ir_confidence": "none"}}

        raw[lid] = {"locus_id": lid, "contig_id": cid, "input_fasta": str(fa_p), "seq": seq, "step1": s1, "step2": s2}

    probs = batch_esm2_score([aa for _, aa in aa_list])
    for (lid, _), pr in zip(aa_list, probs):
        item = raw[lid]
        s1 = item["step1"]
        s2 = item["step2"]
        seq = item["seq"]
        s1["esm2_probs"] = pr
        has_pfam = bool(s1.get("top_hmm_hits"))
        best_orf = s1.get("best_orf")

        # 为阳性候选构建 LE 与 RE 两侧的多假设候选窗口（空位/高置信IR + 1D CNN + 260 nt 回退），计算 2D BPPM CNN 与 TPN
        le_cands, re_cands = [], []
        best_cnn2d = None
        if has_pfam and best_orf:
            orf_s, orf_e, strand = int(best_orf["start"]), int(best_orf["end"]), best_orf["strand"]
            for side, bag in [("LE", le_cands), ("RE", re_cands)]:
                # 候选 1：Step 2（空位或高置信 0-1mm IR）或默认 260 nt
                s3_base = extract_candidate_rna_window(item["input_fasta"], s1, s2, ncr_side=side, search_window=260)
                c2d_p = cnn2d.predict_probs(compute_bppm_matrix(s3_base["rna_seq"], size=128), device=device)
                s3_base["cnn2d_probs"] = c2d_p
                s3_base["source"] = s2.get("method", "window_260")
                bag.append(s3_base)

                # 候选 2：1D Dilated CNN 预测窗口（特别是无高置信空位/IR 时提供真实边界预测）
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
                        "contig_id": item["contig_id"],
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

            # 选择 2D CNN 最优折叠概率供贝叶斯融合（取 LE/RE 中非假发夹置信更高的侧翼）
            best_le = max(le_cands, key=lambda c: 1.0 - c["cnn2d_probs"]["FAKE_HAIRPIN"])
            best_re = max(re_cands, key=lambda c: 1.0 - c["cnn2d_probs"]["FAKE_HAIRPIN"])
            best_cnn2d = best_le["cnn2d_probs"] if best_le["cnn2d_probs"]["IS110_FOLD"] >= best_re["cnn2d_probs"]["IS1111_FOLD"] else best_re["cnn2d_probs"]

        # 层次贝叶斯多模态后验融合
        # 注意：若 Step 2 未锁定高置信 IR (le_len is None)，用 1D CNN 预测的 LE vs RE 窗口跨度与折叠有效度辅助估计侧翼长度
        eff_le = s2.get("le_len")
        eff_re = s2.get("re_len")
        if eff_le is None and has_pfam and le_cands and re_cands:
            c1_le = next((c for c in le_cands if c["source"] == "cnn1d_dilated"), le_cands[0])
            c1_re = next((c for c in re_cands if c["source"] == "cnn1d_dilated"), re_cands[0])
            # 仅当一侧 1D CNN 得分显著占优且折叠有效时提供弱几何提示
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
        item["bayesian_fusion"] = bayes
        item["le_candidates"] = le_cands
        item["re_candidates"] = re_cands

        # 若启用了 PPO 精修器，预先为推荐侧翼的最优候选窗口计算 PPO 精修后窗口
        item["ppo_refined_by_side"] = {}
        if ppo is not None and has_pfam and best_orf:
            orf_s, orf_e, strand = int(best_orf["start"]), int(best_orf["end"]), best_orf["strand"]
            for side, bag in [("LE", le_cands), ("RE", re_cands)]:
                if not bag:
                    continue
                # 若高置信 0-1mm IR 已命中且在 RE，直接保留或精修；若无高置信 IR，优先以 1D CNN 窗口作 PPO 起点
                if s2.get("confidence") == "subterminal_ir_high_conf":
                    init_c = bag[0]
                else:
                    init_c = next((c for c in bag if c["source"] == "cnn1d_dilated"), bag[0])
                rs, re_pos = ppo_refine_window(
                    ppo, cnn1d, seq, orf_s, orf_e, strand, side,
                    int(init_c["rna_start"]), int(init_c["rna_end"]), device=device,
                )
                raw_sl = seq[rs:re_pos]
                rna_u = (str(Seq(raw_sl).reverse_complement()) if strand == "-" else raw_sl).replace("T", "U")
                fres = fold_rna_viennarna(rna_u)
                dj = build_donor_junction_dna(seq, min(rs, orf_s), max(re_pos, orf_e), tip_len=24)
                tpn = compute_tpn_and_halfmatch(rna_u, fres["viennarna_dot_bracket"], dj, target_dna=None)
                c2d_p = cnn2d.predict_probs(compute_bppm_matrix(rna_u, size=128), device=device)
                # 仅当 2D CNN 确认非假发夹且折叠有效时采纳 PPO 精修结果，否则回退 init_c
                if c2d_p["FAKE_HAIRPIN"] < 0.70 and fres["bridge_fold_valid"]:
                    item["ppo_refined_by_side"][side] = {
                        "contig_id": item["contig_id"],
                        "strand": strand,
                        "rna_start": rs,
                        "rna_end": re_pos,
                        "rna_len": re_pos - rs,
                        "ncr_side": side,
                        "search_window": re_pos - rs,
                        "rna_seq": rna_u,
                        "tpn_metrics": tpn,
                        "cnn2d_probs": c2d_p,
                        "source": "ppo_refined",
                        **fres,
                    }
                else:
                    item["ppo_refined_by_side"][side] = init_c

        # 不保存完整长基因组 seq 到缓存 JSON（减小体积），评测时从 fa_path 读取
        del item["seq"]

    cache_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return raw


def pick_best_window(item: dict[str, Any], side: str, use_ppo: bool) -> dict[str, Any]:
    """根据是否启用 PPO 以及 Step 2 置信度选择指定侧翼的推荐候选窗口。"""
    if use_ppo and side in item.get("ppo_refined_by_side", {}):
        return item["ppo_refined_by_side"][side]
    bag = item["le_candidates"] if side == "LE" else item["re_candidates"]
    if not bag:
        return {"status": "not_applicable_negative"}
    s2 = item["step2"]
    if s2.get("confidence") in ("high", "medium", "subterminal_ir_high_conf"):
        return bag[0]
    # 无高置信空位/IR 时（典型经典 IS110），优先采用 1D CNN 预测且折叠有效的窗口
    c1 = next((c for c in bag if c["source"] == "cnn1d_dilated" and c.get("bridge_fold_valid")), None)
    return c1 if c1 is not None else bag[0]


def compact_s2(s2: dict[str, Any]) -> dict[str, Any]:
    if s2.get("method") == "skipped":
        return {"method": "skipped", "empty_site_hits": 0}
    ir = s2.get("subterminal_ir") or {}
    return {
        "method": s2.get("method"),
        "confidence": s2.get("confidence"),
        "empty_site_hits": int(s2.get("empty_site_hits", 0) or 0),
        "le_len": s2.get("le_len"),
        "re_len": s2.get("re_len"),
        "subterminal_ir": {k: ir[k] for k in ("found", "ir_len", "mismatches", "ir_confidence") if k in ir},
        "cargo_scale": s2.get("cargo_scale"),
    }


def compact_s3(s3: dict[str, Any]) -> dict[str, Any]:
    if s3.get("status") == "not_applicable_negative":
        return {"status": "not_applicable_negative"}
    return {
        "contig_id": s3.get("contig_id"),
        "strand": s3.get("strand"),
        "ncr_side": s3.get("ncr_side"),
        "rna_start": s3.get("rna_start"),
        "rna_end": s3.get("rna_end"),
        "rna_len": s3.get("rna_len"),
        "rna_seq_head30": (s3.get("rna_seq") or "")[:30],
        "mfe_kcal_mol": s3.get("mfe_kcal_mol"),
        "bridge_fold_valid": s3.get("bridge_fold_valid"),
        "bridge_fold_metrics": s3.get("bridge_fold_metrics"),
        "cnn2d_probs": s3.get("cnn2d_probs"),
        "tpn_metrics": s3.get("tpn_metrics"),
        "source": s3.get("source"),
    }


def run_v5_no_llm_locus(item: dict[str, Any], seq: str, use_ppo: bool = True) -> dict[str, Any]:
    """系统 2：v4.5 No-LLM（纯 Bayesian + 1D/2D CNN + TPN + PPO，无 DeepSeek）。"""
    t0 = time.perf_counter()
    bayes = item["bayesian_fusion"]
    route = bayes["recommended_route"]
    s1 = item["step1"]
    s2 = item["step2"]
    if route == "NEGATIVE" or not s1.get("top_hmm_hits"):
        s3 = {"status": "not_applicable_negative"}
        raw_out = "```json\n" + json.dumps({"is_valid_is": False, "assigned_route": "NEGATIVE"}) + "\n```"
    else:
        side = "RE" if route == "IS1111" else "LE"
        s3 = pick_best_window(item, side, use_ppo=use_ppo)
        raw_out = "```json\n" + json.dumps({
            "is_valid_is": True,
            "assigned_route": route,
            "contig_id": s3["contig_id"],
            "strand": s3["strand"],
            "ncr_side": side,
            "rna_start": s3["rna_start"],
            "rna_end": s3["rna_end"],
            "rna_len": s3["rna_len"],
        }) + "\n```"

    state = {"contig_seqs": {item["contig_id"]: seq}, "step1_protein": s1, "step2_dna_boundary": s2, "step3_rna_boundary": s3}
    ver = verify_online(state, raw_out)
    return {
        "locus_id": item["locus_id"],
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "n_attempts": 1,
        "brain_used": "no_llm",
        "attempts": [{"attempt": 0, "raw_output": raw_out, "verification": ver, "step3_snapshot": compact_s3(s3)}],
        "attempt0_verification": ver,
        "final_verification": ver,
        "final_raw_output": raw_out,
        "tpn_metrics": s3.get("tpn_metrics") if isinstance(s3, dict) else None,
    }


def run_v5_llm_locus(item: dict[str, Any], seq: str, call_fn, use_ppo: bool, max_attempts: int = 3) -> dict[str, Any]:
    """在 v5.1 多假设工具包（Top-2 ORF + Bayesian 融合 + LE/RE 候选 + TPN + v5.1 Verifier）上运行 LLM 闭环。"""
    t0 = time.perf_counter()
    s1 = json.loads(json.dumps(item["step1"]))
    s2 = json.loads(json.dumps(item["step2"]))
    bayes = item["bayesian_fusion"]
    route_rec = bayes["recommended_route"]
    # 将校准后贝叶斯推荐写入 prelim_route 与证据包，但仍完整保留 raw esm2_probs 供模型独立仲裁
    s1["prelim_route"] = route_rec

    if route_rec == "NEGATIVE" and not s1.get("top_hmm_hits"):
        side = "LE"
        s3 = {"status": "not_applicable_negative"}
    else:
        side = "RE" if route_rec == "IS1111" else "LE"
        s3 = pick_best_window(item, side, use_ppo=use_ppo)

    state: dict[str, Any] = {"contig_seqs": {item["contig_id"]: seq}, "step1_protein": s1, "step2_dna_boundary": s2, "step3_rna_boundary": s3}
    attempts_log = []
    last_ver = None

    for attempt in range(max_attempts):
        s3_view = compact_s3(state["step3_rna_boundary"])
        alt_side = "RE" if side == "LE" else "LE"
        alt_c = pick_best_window(item, alt_side, use_ppo=use_ppo) if s1.get("top_hmm_hits") else None
        alt_compact = None
        if alt_c and alt_c.get("rna_start") is not None:
            alt_compact = {
                "ncr_side": alt_c.get("ncr_side"),
                "rna_start": alt_c.get("rna_start"),
                "rna_end": alt_c.get("rna_end"),
                "rna_len": alt_c.get("rna_len"),
                "mfe": alt_c.get("mfe_kcal_mol"),
                "fold_ok": alt_c.get("bridge_fold_valid"),
                "cnn2d_fake": (alt_c.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN"),
                "tpn_bp": (alt_c.get("tpn_metrics") or {}).get("tpn_total"),
            }
        # 精简序列化（单条 Prompt 严格控在 ~750 tokens 内，杜绝截断，并保持与 SFT/DPO 训练分布一致的字段名 esm2_probs）
        s3_compact = (
            {"status": "not_applicable_negative"}
            if s3_view.get("status") == "not_applicable_negative"
            else {
                "contig_id": s3_view.get("contig_id"),
                "strand": s3_view.get("strand"),
                "ncr_side": s3_view.get("ncr_side"),
                "rna_start": s3_view.get("rna_start"),
                "rna_end": s3_view.get("rna_end"),
                "rna_len": s3_view.get("rna_len"),
                "rna_seq_head30": s3_view.get("rna_seq_head30"),
                "mfe_kcal_mol": s3_view.get("mfe_kcal_mol"),
                "bridge_fold_valid": s3_view.get("bridge_fold_valid"),
                "cnn2d_probs": s3_view.get("cnn2d_probs"),
                "tpn_tier": (s3_view.get("tpn_metrics") or {}).get("edit_potential_tier"),
                "tpn_bp": (s3_view.get("tpn_metrics") or {}).get("tpn_total"),
            }
        )
        ev_payload = {
            "attempt": attempt,
            "step1_protein": {
                "n_orfs": s1["n_orfs"],
                "best_orf": s1["best_orf"],
                "top2_orfs": [{"id": o.get("orf_id"), "s": o.get("start"), "e": o.get("end"), "str": o.get("strand"), "ev": o.get("hmm_evalue")} for o in s1.get("top_orfs", [])[:2]],
                "top_hmm_hits": s1.get("top_hmm_hits", [])[:2],
                "catalytic_motifs": s1.get("catalytic_motifs"),
                "esm2_probs": bayes["posterior"],
                "esm2_raw": s1.get("esm2_probs"),
                "prelim_route": route_rec,
            },
            "bayesian_fusion": {
                "posterior": bayes["posterior"],
                "recommended_route": bayes["recommended_route"],
                "entropy": bayes["entropy_total"],
                "modal_kl": bayes["modal_kl"],
            },
            "step2_dna_boundary": compact_s2(s2),
            "step3_rna_boundary": s3_compact,
            "alt_flank": alt_compact,
        }
        payload_str = json.dumps(ev_payload, ensure_ascii=False, separators=(",", ":"))
        if attempt == 0:
            user_msg = (
                "请综合以下工具证据与层次贝叶斯多模态后验做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决：\n"
                + payload_str
            )
        else:
            user_msg = (
                f"上一轮输出未通过确定性校验。\n"
                f"error_codes: {last_ver['error_codes'] if last_ver else []}\n"
                f"repair_hints: {last_ver['repair_hints'] if last_ver else []}\n"
                f"已更新当前推荐侧翼为 ncr_side={side}，请重新输出严格合法的最终裁决 JSON：\n"
                + payload_str
            )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
        raw_out = call_fn(messages)
        ver = verify_online(state, raw_out)
        last_ver = ver
        attempts_log.append({"attempt": attempt, "raw_output": raw_out, "verification": ver, "step3_snapshot": s3_view})

        if ver["passed"] or attempt == max_attempts - 1:
            break

        parsed = extract_strict_json(raw_out) or {}
        action = parsed.get("repair_action") if isinstance(parsed.get("repair_action"), dict) else {}
        if any(e in ver["error_codes"] for e in ("ERR_WRONG_FLANK", "ERR_SIDE_COORD_MISMATCH", "ERR_POOR_BRIDGE_FOLD")):
            new_side = action.get("ncr_side") if action.get("ncr_side") in ("LE", "RE") else ("RE" if side == "LE" else "LE")
            side = new_side
            if s1.get("top_hmm_hits"):
                state["step3_rna_boundary"] = pick_best_window(item, side, use_ppo=use_ppo)

    final_s3 = state["step3_rna_boundary"]
    return {
        "locus_id": item["locus_id"],
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "n_attempts": len(attempts_log),
        "attempts": attempts_log,
        "attempt0_verification": attempts_log[0]["verification"],
        "final_verification": attempts_log[-1]["verification"],
        "final_raw_output": attempts_log[-1]["raw_output"],
        "tpn_metrics": final_s3.get("tpn_metrics") if isinstance(final_s3, dict) else None,
    }


def compute_v5_metrics(df_gold: pd.DataFrame, traces: list[dict[str, Any]]) -> dict[str, Any]:
    """使用 eval_metrics_v5.py 解耦版条件数值幻觉率 + 95% Bootstrap CI 计算全量指标。"""
    tmap = {t["locus_id"]: t for t in traces}
    y_true, y_pred = [], []
    valid_json = 0
    cond_halluc_n, cond_halluc_tot = 0, 0
    pos_ious, pos_e5, pos_e3 = [], [], []
    pol_ok, pos_tot = 0, 0
    neg_fp, neg_tot = 0, 0
    tnpb_ok, tnpb_tot = 0, 0
    tpn_tiers: dict[str, int] = {}
    cloud_calls = 0
    latencies, retries = [], []
    per_locus = []

    for _, r in df_gold.iterrows():
        lid = str(r["locus_id"])
        tr = tmap[lid]
        latencies.append(float(tr.get("elapsed_sec", 0.0)))
        retries.append(max(0, int(tr.get("n_attempts", 1)) - 1))
        if tr.get("brain_used") == "cloud_escalated":
            cloud_calls += 1

        ver = tr["final_verification"]
        parsed = ver.get("parsed")
        if parsed is not None:
            valid_json += 1

        h_flag = detect_conditional_numeric_hallucination(tr, use_attempt0=False)
        if h_flag is not None:
            cond_halluc_tot += 1
            if h_flag:
                cond_halluc_n += 1

        true_cls = str(r["subtype"]) if bool(r["is_valid_is"]) else "NEGATIVE"
        pred_cls = parsed.get("assigned_route", "NEGATIVE") if isinstance(parsed, dict) and parsed.get("is_valid_is") else "NEGATIVE"
        if pred_cls not in ("IS110", "IS1111", "NEGATIVE"):
            pred_cls = "NEGATIVE"
        y_true.append(true_cls)
        y_pred.append(pred_cls)

        if not bool(r["is_valid_is"]):
            neg_tot += 1
            if pred_cls != "NEGATIVE":
                neg_fp += 1
            if str(r.get("neg_category", "")) == "IS200_IS605_TnpB":
                tnpb_tot += 1
                if pred_cls == "NEGATIVE":
                    tnpb_ok += 1
        else:
            pos_tot += 1
            tm = tr.get("tpn_metrics") or {}
            tier = tm.get("edit_potential_tier", "UNKNOWN")
            tpn_tiers[tier] = tpn_tiers.get(tier, 0) + 1

            ts, te = int(r["rna_start"]), int(r["rna_end"])
            t_strand = str(r["strand"])
            t_side = str(r["ncr_side"])
            if isinstance(parsed, dict) and parsed.get("is_valid_is") and isinstance(parsed.get("rna_start"), int) and isinstance(parsed.get("rna_end"), int):
                ps, pe = int(parsed["rna_start"]), int(parsed["rna_end"])
                if parsed.get("ncr_side") == t_side:
                    pol_ok += 1
                inter = max(0, min(pe, te) - max(ps, ts))
                union = max(1, max(pe, te) - min(ps, ts))
                iou = inter / union
                e5 = abs(ps - ts) if t_strand == "+" else abs(pe - te)
                e3 = abs(pe - te) if t_strand == "+" else abs(ps - ts)
                pos_ious.append(iou)
                pos_e5.append(e5)
                pos_e3.append(e3)
                per_locus.append({"locus_id": lid, "subtype": true_cls, "iou": round(iou, 4), "err_5p_bp": int(e5), "err_3p_bp": int(e3)})
            else:
                pos_ious.append(0.0)
                per_locus.append({"locus_id": lid, "subtype": true_cls, "iou": 0.0, "err_5p_bp": None, "err_3p_bp": None})

    labels = ["NEGATIVE", "IS110", "IS1111"]
    per_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    macro_f1 = float(np.mean(per_f1))

    # 95% Bootstrap CI for Macro-F1 (resample indices) and Mean IoU
    rng = np.random.default_rng(42)
    n_tot = len(y_true)
    boot_f1s = []
    for _ in range(1000):
        idx = rng.integers(0, n_tot, size=n_tot)
        yt_b = [y_true[i] for i in idx]
        yp_b = [y_pred[i] for i in idx]
        boot_f1s.append(float(f1_score(yt_b, yp_b, labels=labels, average="macro", zero_division=0)))
    f1_lo, f1_hi = float(np.quantile(boot_f1s, 0.025)), float(np.quantile(boot_f1s, 0.975))
    iou_mean, iou_lo, iou_hi = bootstrap_ci(pos_ious, n_boot=2000)

    return {
        "n_total": n_tot,
        "macro_f1_3class": round(macro_f1, 4),
        "macro_f1_ci95": [round(f1_lo, 4), round(f1_hi, 4)],
        "per_class_f1": {lbl: round(float(per_f1[i]), 4) for i, lbl in enumerate(labels)},
        "hard_neg_fpr": round(neg_fp / max(1, neg_tot), 4),
        "hard_neg_fp_count": neg_fp,
        "is200_tnpb_blocked": f"{tnpb_ok}/{tnpb_tot}",
        "is200_tnpb_intercept_rate": round(tnpb_ok / max(1, tnpb_tot), 4),
        "polarity_accuracy_30pos": round(pol_ok / max(1, pos_tot), 4),
        "mean_iou": iou_mean,
        "mean_iou_ci95": [iou_lo, iou_hi],
        "median_iou": round(float(np.median(pos_ious)), 4) if pos_ious else 0.0,
        "iou_ge_0_8_rate": round(sum(x >= 0.8 for x in pos_ious) / max(1, pos_tot), 4),
        "iou_ge_0_9_rate": round(sum(x >= 0.9 for x in pos_ious) / max(1, pos_tot), 4),
        "mae_5p_bp": round(float(np.mean(pos_e5)), 2) if pos_e5 else None,
        "median_ae_5p_bp": round(float(np.median(pos_e5)), 2) if pos_e5 else None,
        "mae_3p_bp": round(float(np.mean(pos_e3)), 2) if pos_e3 else None,
        "median_ae_3p_bp": round(float(np.median(pos_e3)), 2) if pos_e3 else None,
        "valid_json_rate": round(valid_json / max(1, n_tot), 4),
        "conditional_numeric_hallucination_rate": round(cond_halluc_n / max(1, cond_halluc_tot), 4),
        "cloud_api_call_count": cloud_calls,
        "cloud_api_call_ratio": round(cloud_calls / max(1, n_tot), 4),
        "mean_latency_sec": round(float(np.mean(latencies)), 3),
        "mean_retries": round(float(np.mean(retries)), 3),
        "tpn_tier_counts": tpn_tiers,
        "per_locus_positive_boundary": per_locus,
    }


def evaluate_dataset(
    dataset_tag: str,
    tsv_path: Path,
    fa_path: Path,
    excl_map: dict[str, list[str]],
    v4_adapter: str,
    v5_adapter: str,
    cnn1d: BoundaryDilatedCNN1D,
    cnn2d: BPPMNet2D,
    ppo: PPOBoundaryRefiner,
    fusion: BayesianMultimodalFusion,
    device: str,
) -> dict[str, Any]:
    df = pd.read_csv(tsv_path, sep="\t")
    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(fa_path), "fasta")}
    lids = [str(r["locus_id"]) for _, r in df.iterrows()]
    ev = precompute_v5_evidence(dataset_tag, tsv_path, fa_path, excl_map, cnn1d, cnn2d, ppo, fusion, device)

    trace_dir = Path(f"results/v5_traces_{dataset_tag}")
    trace_dir.mkdir(parents=True, exist_ok=True)
    out_metrics: dict[str, Any] = {}

    def save_tr(name: str, trs: list[dict]):
        with (trace_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for t in trs:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")

    # 1) v4.0 Baseline
    print(f"\n=== [{dataset_tag}] 1/6 v4.0 Baseline ===")
    if dataset_tag == "layer3_50" and Path("results/stage4_blind_traces/ours_sft_dpo_7b.jsonl").exists():
        t_v4 = [json.loads(l) for l in open("results/stage4_blind_traces/ours_sft_dpo_7b.jsonl", encoding="utf-8") if l.strip()]
    else:
        # 在 Layer 3b 上按冻结 v4.0 流程（原始 ESM-2 + 经典 IR 回退 + dpo_e1_best）运行
        from scripts.run_stage4_blind_eval import compact_step2_for_prompt, compact_step3_for_prompt
        runner_v4 = Local7BRunner(v4_adapter)
        t_v4 = []
        for lid in lids:
            it = ev[lid]
            s1 = json.loads(json.dumps(it["step1"]))
            seq = seqs[it["contig_id"]]
            best_orf = s1.get("best_orf")
            # v4.0 旧行为：接受 <=2 mm IR 作为边界 + 直接用 raw ESM-2 top_lbl 覆写 prelim_route
            pr = s1["esm2_probs"]
            top_lbl = max(pr, key=pr.get)
            if s1.get("top_hmm_hits") and top_lbl in ("IS110", "IS1111"):
                s1["prelim_route"] = top_lbl
            if s1["prelim_route"] != "NEGATIVE" and best_orf:
                ir = scan_is1111_subterminal_ir(seq, best_orf["start"], best_orf["end"], strand=best_orf["strand"])
                s2_v4 = {"method": "subterminal_ir_fallback", "confidence": "subterminal_ir_fallback", "empty_site_hits": 0, "subterminal_ir": ir}
                if ir.get("found"):
                    s2_v4.update({"insert_start": ir["est_insert_start"], "insert_end": ir["est_insert_end"], "le_len": ir["le_len"], "re_len": ir["re_len"]})
                le_l, re_l = int(s2_v4.get("le_len", 0) or 0), int(s2_v4.get("re_len", 0) or 0)
                side = "RE" if re_l > le_l + 30 and re_l >= 100 else ("LE" if le_l > re_l + 30 and le_l >= 100 else ("RE" if s1["prelim_route"] == "IS1111" else "LE"))
                s3_v4 = extract_candidate_rna_window(it["input_fasta"], s1, s2_v4, ncr_side=side, search_window=260)
            else:
                s2_v4 = {"method": "skipped", "empty_site_hits": 0}
                s3_v4 = {"status": "not_applicable_negative"}
            t0 = time.perf_counter()
            msg = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "请综合以下工具证据做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决：\n"
                 + json.dumps({"attempt": 0, "step1_protein": s1, "step2_dna_boundary": compact_step2_for_prompt(s2_v4), "step3_rna_boundary": compact_step3_for_prompt(s3_v4)}, ensure_ascii=False, indent=2)},
            ]
            raw_out = runner_v4.generate(msg)
            ver = verify_online({"contig_seqs": {it["contig_id"]: seq}, "step1_protein": s1, "step2_dna_boundary": s2_v4, "step3_rna_boundary": s3_v4}, raw_out)
            t_v4.append({"locus_id": lid, "elapsed_sec": round(time.perf_counter() - t0, 4), "n_attempts": 1, "brain_used": "local_7b", "attempts": [{"attempt": 0, "raw_output": raw_out, "verification": ver, "step3_snapshot": compact_step3_for_prompt(s3_v4)}], "attempt0_verification": ver, "final_verification": ver, "final_raw_output": raw_out, "tpn_metrics": s3_v4.get("tpn_metrics") if isinstance(s3_v4, dict) else None})
        runner_v4.close()
    save_tr("v4_0_baseline", t_v4)
    out_metrics["v4_0_baseline"] = compute_v5_metrics(df, t_v4)
    print("  v4.0:", {k: v for k, v in out_metrics["v4_0_baseline"].items() if k != "per_locus_positive_boundary"})

    # 2) v4.5 No-LLM (Bayesian + 1D/2D CNN + TPN + PPO, 无 DeepSeek)
    print(f"\n=== [{dataset_tag}] 2/6 v4.5 No-LLM (Bayesian + CNN + TPN + PPO, No DeepSeek) ===")
    t_nollm = [run_v5_no_llm_locus(ev[lid], seqs[ev[lid]["contig_id"]], use_ppo=True) for lid in lids]
    save_tr("v4_5_no_llm", t_nollm)
    out_metrics["v4_5_no_llm"] = compute_v5_metrics(df, t_nollm)
    print("  v4.5 No-LLM:", {k: v for k, v in out_metrics["v4_5_no_llm"].items() if k != "per_locus_positive_boundary"})

    # 3) v4.5 Local 7B Only & 4) v4.5 Dual-Brain
    print(f"\n=== [{dataset_tag}] 3/6 v4.5 Local 7B Only ({v4_adapter}) ===")
    runner45 = Local7BRunner(v4_adapter)
    t_45_loc = [run_v5_llm_locus(ev[lid], seqs[ev[lid]["contig_id"]], runner45.generate, use_ppo=False, max_attempts=3) for lid in lids]
    for x in t_45_loc:
        x["brain_used"] = "local_7b"
    runner45.close()
    save_tr("v4_5_local_7b", t_45_loc)
    out_metrics["v4_5_local_7b"] = compute_v5_metrics(df, t_45_loc)
    print("  v4.5 Local 7B:", {k: v for k, v in out_metrics["v4_5_local_7b"].items() if k != "per_locus_positive_boundary"})

    print(f"\n=== [{dataset_tag}] 4/6 v4.5 Dual-Brain (7B + Cloud deepseek-pro Cascade) ===")
    cloud_fn = make_paced_cloud_api()
    loc45_map = {x["locus_id"]: x for x in t_45_loc}
    orch45 = DualBrainOrchestrator(
        local_runner=lambda pkt: loc45_map[pkt["locus_id"]],
        cloud_runner=lambda pkt: run_v5_llm_locus(ev[pkt["locus_id"]], seqs[ev[pkt["locus_id"]]["contig_id"]], cloud_fn, use_ppo=False, max_attempts=3),
        distill_log_path=f"logs/v5_distill_{dataset_tag}_v45.jsonl",
    )
    t_45_db = []
    for lid in lids:
        it = ev[lid]
        pkt = orch45.build_multi_hypothesis_packet(lid, it["step1"].get("top_orfs", []), it["bayesian_fusion"], it["le_candidates"], it["re_candidates"])
        t_45_db.append(orch45.run_locus(pkt))
    save_tr("v4_5_dual_brain", t_45_db)
    out_metrics["v4_5_dual_brain"] = compute_v5_metrics(df, t_45_db)
    print("  v4.5 Dual-Brain:", {k: v for k, v in out_metrics["v4_5_dual_brain"].items() if k != "per_locus_positive_boundary"})

    # 5) v5.1 Local 7B (+ RLVR / On-Policy DPO + PPO) & 6) v5.1 Dual-Brain
    print(f"\n=== [{dataset_tag}] 5/6 v5.1 Local 7B ({v5_adapter} + PPO) ===")
    runner51 = Local7BRunner(v5_adapter)
    t_51_loc = [run_v5_llm_locus(ev[lid], seqs[ev[lid]["contig_id"]], runner51.generate, use_ppo=True, max_attempts=3) for lid in lids]
    for x in t_51_loc:
        x["brain_used"] = "local_7b"
    runner51.close()
    save_tr("v5_1_local_7b", t_51_loc)
    out_metrics["v5_1_local_7b"] = compute_v5_metrics(df, t_51_loc)
    print("  v5.1 Local 7B:", {k: v for k, v in out_metrics["v5_1_local_7b"].items() if k != "per_locus_positive_boundary"})

    print(f"\n=== [{dataset_tag}] 6/6 v5.1 Dual-Brain (Full System) ===")
    loc51_map = {x["locus_id"]: x for x in t_51_loc}
    orch51 = DualBrainOrchestrator(
        local_runner=lambda pkt: loc51_map[pkt["locus_id"]],
        cloud_runner=lambda pkt: run_v5_llm_locus(ev[pkt["locus_id"]], seqs[ev[pkt["locus_id"]]["contig_id"]], cloud_fn, use_ppo=True, max_attempts=3),
        distill_log_path=f"logs/v5_distill_{dataset_tag}_v51.jsonl",
    )
    t_51_db = []
    for lid in lids:
        it = ev[lid]
        pkt = orch51.build_multi_hypothesis_packet(lid, it["step1"].get("top_orfs", []), it["bayesian_fusion"], it["le_candidates"], it["re_candidates"])
        t_51_db.append(orch51.run_locus(pkt))
    save_tr("v5_1_dual_brain", t_51_db)
    out_metrics["v5_1_dual_brain"] = compute_v5_metrics(df, t_51_db)
    print("  v5.1 Dual-Brain:", {k: v for k, v in out_metrics["v5_1_dual_brain"].items() if k != "per_locus_positive_boundary"})

    return out_metrics


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v5.1 6-Way Benchmark on Layer 3 (50) & Layer 3b (30)")
    parser.add_argument("--v4_adapter", default="models/deepseek_r1_7b_dpo_e1_best")
    parser.add_argument("--v5_adapter", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    temp_info = json.loads(Path("models/esm2_temp_scaler.json").read_text(encoding="utf-8"))
    emp_tables = json.loads(Path("models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    # OOD 温度下限保护（当 val_30 T* < 1.0 时避免对跨门远缘蛋白过度锐化，保持温和软化与经验似然融合）
    t_eff = max(float(temp_info["temperature"]), 1.6)
    # 设定双脑级联阈值（严格由不确定性与模态冲突决定，目标 API 调用率 ~20–30%）
    policy = EscalationPolicy(entropy_threshold=0.68, modal_kl_threshold=1.10, max_local_retries_before_escalate=2)
    fusion = BayesianMultimodalFusion(temperature=t_eff, policy=policy, empirical_tables=emp_tables)

    cnn1d = BoundaryDilatedCNN1D(in_channels=4, hidden=64, dilations=(1, 2, 4, 8, 16), extra_embed_dim=0).to(device)
    cnn1d.load_state_dict(torch.load("models/cnn1d_boundary_best.pt", map_location=device))
    cnn1d.eval()

    cnn2d = BPPMNet2D(num_classes=3, in_channels=1).to(device)
    cnn2d.load_state_dict(torch.load("models/cnn2d_bppm_best.pt", map_location=device))
    cnn2d.eval()

    ppo = PPOBoundaryRefiner(device=device)
    ppo.net.load_state_dict(torch.load("models/ppo_boundary_refiner_best.pt", map_location=device))
    ppo.net.eval()

    excl_map = json.loads(Path("data/layer2/ref_db_self_exclude.json").read_text(encoding="utf-8"))

    res_l3 = evaluate_dataset(
        "layer3_50", Path("data/gold_standard/gold_standard_50.tsv"), Path("data/gold_standard/gold_standard_50.fa"),
        excl_map, args.v4_adapter, args.v5_adapter, cnn1d, cnn2d, ppo, fusion, device,
    )
    res_l3b = evaluate_dataset(
        "layer3b_30", Path("data/gold_standard/layer3b_prospective_30.tsv"), Path("data/gold_standard/layer3b_prospective_30.fa"),
        {}, args.v4_adapter, args.v5_adapter, cnn1d, cnn2d, ppo, fusion, device,
    )

    summary = {
        "version": "v5.1",
        "v4_adapter": args.v4_adapter,
        "v5_adapter": args.v5_adapter,
        "val30_temperature_fitted": temp_info["temperature"],
        "effective_ood_temperature": t_eff,
        "layer3_50_iterative": res_l3,
        "layer3b_30_prospective_blind": res_l3b,
    }
    Path("results/v5_benchmark_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[DONE] Saved full v5.1 benchmark summary -> results/v5_benchmark_summary.json")


if __name__ == "__main__":
    main()
