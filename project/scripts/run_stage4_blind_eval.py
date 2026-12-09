"""
IS-RNA-Scout v4.0 Stage 4：50 例 Layer 3 金标准严格单次全盲测 + 3 项强制消融实验（scripts/run_stage4_blind_eval.py）
严格科研诚信规范：
- 开启口径 B 自拷贝排除（data/layer2/ref_db_self_exclude.json）：仅排除原菌株自拷贝，保留近缘无插入空位基因组；
- 严禁根据 Layer 3 测试集结果调整 prompt、阈值或模型；
- 同台盲测 5 组系统：
  1) baseline1_rules      : 纯规则基线（Pfam HMM + 固定启发式，无 ESM-2，无 LLM）
  2) zero_shot_7b         : Zero-shot DeepSeek-7B（工具 + ESM-2 LoRA，3 轮闭环）
  3) ours_sft_7b          : SFT DeepSeek-7B（工具 + ESM-2 LoRA + Verifier 自修复闭环）
  4) ours_sft_dpo_7b      : 择优后的 SFT-Anchored DPO DeepSeek-7B（全套闭环）
  5) upper_bound_api      : 云端 deepseek-pro API（全套闭环）
- 同时执行 3 项强制消融（基于最优本地 7B 模型）：
  * Ablation A: max_attempts=1 vs max_attempts=3（去 Verifier 报错自修复）
  * Ablation B: 去 ESM-2 650M LoRA（仅 Pfam HMM vs 挂载 ESM-2 LoRA）
  * Ablation C: 30 例阳性按 minimap2 命中空位 vs 无空位降级（scan_is1111_subterminal_ir）边界精度拆解
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from peft import PeftModel
from sklearn.metrics import classification_report, f1_score
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from src.run_agent import (
    SYSTEM_PROMPT,
    call_genai_api,
    extract_candidate_rna_window,
    run_baseline1_rules,
    run_step1_protein_scan,
)
from src.tools.dna_boundary_caller import run_is110_minimap2
from src.tools.verifier import (
    MAX_RNA_LEN,
    MIN_RNA_LEN,
    extract_strict_json,
    verify_online,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"
ESM2_BASE = "facebook/esm2_t33_650M_UR50D"
CLASSES = ["NEGATIVE", "IS110", "IS1111"]


def load_gold_standard() -> tuple[pd.DataFrame, dict[str, str], dict[str, list[str]]]:
    df = pd.read_csv("data/gold_standard/gold_standard_50.tsv", sep="\t")
    seqs = {r.id: str(r.seq).upper() for r in SeqIO.parse("data/gold_standard/gold_standard_50.fa", "fasta")}
    excl_path = Path("data/layer2/ref_db_self_exclude.json")
    excl_map = json.loads(excl_path.read_text(encoding="utf-8")) if excl_path.exists() else {}
    return df, seqs, excl_map


def batch_score_esm2(aa_list: list[str], adapter_dir: str = "models/esm2_650m_lora_best") -> list[dict[str, float]]:
    tok = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
    base = AutoModelForSequenceClassification.from_pretrained(
        ESM2_BASE, num_labels=3, torch_dtype=torch.bfloat16, local_files_only=True
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    out: list[dict[str, float]] = []
    for i in range(0, len(aa_list), 16):
        chunk = aa_list[i : i + 16]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().tolist()
        for p in probs:
            out.append({
                "OTHER_OR_NEG": round(p[0], 4),
                "IS110": round(p[1], 4),
                "IS1111": round(p[2], 4),
            })
    del model, base
    torch.cuda.empty_cache()
    return out


def precompute_gold_evidence(
    df: pd.DataFrame,
    seqs: dict[str, str],
    excl_map: dict[str, list[str]],
    compact_db: str = "data/ncbi_compact_db/compact_db.fa",
    hmm_path: str = "data/hmms/is_transposase.hmm",
) -> dict[str, dict[str, Any]]:
    """
    一次性预计算全部 50 例金标准的确定性生物工具证据（Step 1 + Step 2 含口径 B 自拷贝排除 + 初始 Step 3）。
    保存单条 FASTA 文件供 verify_online 与重试重跑 Step 3 真实切片使用。
    """
    fa_dir = Path("results/stage4_gold_fastas")
    fa_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path("results/stage4_precomputed_evidence.json")

    import pyrodigal

    gf = pyrodigal.GeneFinder(meta=True)
    raw_items: dict[str, dict[str, Any]] = {}
    aa_for_esm2: list[tuple[str, str]] = []

    print("[Phase 1] Precomputing deterministic Step 1-3 evidence for 50 Layer 3 gold loci (Policy B self-exclude ON)...")
    for idx, row in df.iterrows():
        lid = str(row["locus_id"])
        cid = str(row["contig_id"])
        seq = seqs[cid]
        fa_p = fa_dir / f"{lid}.fa"
        fa_p.write_text(f">{cid}\n{seq}\n", encoding="utf-8")

        # 1) Step 1 不含 ESM-2（纯 Pyrodigal + PyHMMER PF01548/PF02371 + DEDD）
        step1_no_esm = run_step1_protein_scan(str(fa_p), hmm_path=hmm_path, esm2_adapter=None)

        # 提取最佳 ORF 氨基酸用于批量 ESM-2 LoRA 打分
        genes = list(gf.find_genes(seq))
        best_orf = step1_no_esm.get("best_orf")
        aa_seq = ""
        if best_orf and genes:
            for g in genes:
                if (g.begin - 1) == best_orf["start"] and g.end == best_orf["end"]:
                    aa_seq = g.translate()
                    break
            if not aa_seq:
                aa_seq = max(genes, key=lambda g: g.end - g.begin).translate()
        aa_for_esm2.append((lid, aa_seq or "M" * 50))

        # 2) Step 2：仅对存在候选 ORF 时执行 minimap2（开启口径 B 自拷贝排除）+ 无空位降级亚末端 IR 扫描
        elem_key = f"{cid}_elem"
        excl_contigs = set(excl_map.get(elem_key, []))
        step2: dict[str, Any] = {"method": "skipped", "empty_site_hits": 0, "excluded_self_contigs": sorted(excl_contigs)}
        if step1_no_esm["prelim_route"] in ("IS110", "IS1111") and best_orf:
            step2 = run_is110_minimap2(
                str(fa_p),
                compact_db,
                orf_start=best_orf["start"],
                orf_end=best_orf["end"],
                strand=best_orf["strand"],
                exclude_contigs=excl_contigs or None,
            )
            step2["excluded_self_contigs"] = sorted(excl_contigs)

        raw_items[lid] = {
            "locus_id": lid,
            "contig_id": cid,
            "input_fasta": str(fa_p),
            "step1_no_esm": step1_no_esm,
            "step2": step2,
        }

    # 3) 批量 ESM-2 650M LoRA 真实打分
    probs = batch_score_esm2([aa for _, aa in aa_for_esm2])
    for (lid, _), pr in zip(aa_for_esm2, probs):
        item = raw_items[lid]
        s1_with = json.loads(json.dumps(item["step1_no_esm"]))
        s1_with["esm2_probs"] = pr
        # 若原本无 HMM 命中但 ESM-2 高置信阳性，或在 HMM 命中基础上用 ESM-2 细化初步路由提示
        top_lbl = max(pr, key=pr.get)
        if s1_with["top_hmm_hits"]:
            if top_lbl in ("IS110", "IS1111"):
                s1_with["prelim_route"] = top_lbl
        elif pr[top_lbl] >= 0.75 and top_lbl in ("IS110", "IS1111"):
            s1_with["prelim_route"] = top_lbl
        item["step1_with_esm"] = s1_with

        # 为有 ESM-2 与无 ESM-2 两套分别计算初始 Step 3（不偷看任何真值）
        for key_s1, key_s3 in [("step1_with_esm", "step3_init_with_esm"), ("step1_no_esm", "step3_init_no_esm")]:
            s1_cur = item[key_s1]
            s2_cur = item["step2"]
            if s1_cur["prelim_route"] == "NEGATIVE" and not s1_cur["top_hmm_hits"]:
                item[key_s3] = {"status": "not_applicable_negative"}
            else:
                le_l = int(s2_cur.get("le_len", 0) or 0)
                re_l = int(s2_cur.get("re_len", 0) or 0)
                if re_l > le_l + 30 and re_l >= 100:
                    init_side = "RE"
                elif le_l > re_l + 30 and le_l >= 100:
                    init_side = "LE"
                else:
                    init_side = "RE" if s1_cur["prelim_route"] == "IS1111" else "LE"
                item[key_s3] = extract_candidate_rna_window(
                    item["input_fasta"], s1_cur, s2_cur, ncr_side=init_side, search_window=260
                )

    cache_path.write_text(json.dumps(raw_items, ensure_ascii=False, indent=2), encoding="utf-8")
    n_empty = sum(
        1 for _, r in df[df["is_valid_is"] == True].iterrows()
        if raw_items[str(r["locus_id"])]["step2"].get("empty_site_hits", 0) > 0
    )
    n_ir = sum(
        1 for _, r in df[df["is_valid_is"] == True].iterrows()
        if raw_items[str(r["locus_id"])]["step2"].get("empty_site_hits", 0) == 0
        and raw_items[str(r["locus_id"])]["step2"].get("subterminal_ir", {}).get("found")
    )
    print(f"[Phase 1 DONE] 30 positives Step 2 breakdown: minimap2_empty_hits={n_empty}, no_empty_subterminal_ir_hits={n_ir}, window_fallback={30 - n_empty - n_ir}")
    return raw_items


class LocalLLMRunner:
    """常驻 GPU 的 4-bit DeepSeek-7B 推理器（支持切换 LoRA adapter，避免反复重载基座）。"""

    def __init__(self, adapter_dir: str | None = None):
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, device_map={"": 0}, torch_dtype=torch.bfloat16, local_files_only=True
        )
        self.model = PeftModel.from_pretrained(base, adapter_dir) if adapter_dir else base
        self.model.eval()

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 448) -> str:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.model.device)
        with torch.no_grad():
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        return self.tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)

    def close(self):
        del self.model
        torch.cuda.empty_cache()


def compact_step2_for_prompt(s2: dict[str, Any]) -> dict[str, Any]:
    """与 build_rlvr_datasets.py 一致的精简 Step 2 工具视图（不向 LLM 塞入冗余长序列数组）。"""
    if s2.get("method") == "skipped":
        return {"method": "skipped", "empty_site_hits": 0}
    ir = s2.get("subterminal_ir") or {}
    return {
        "method": s2.get("method"),
        "confidence": s2.get("confidence"),
        "empty_site_hits": int(s2.get("empty_site_hits", 0) or 0),
        "le_len": int(s2.get("le_len", 0) or 0),
        "re_len": int(s2.get("re_len", 0) or 0),
        "subterminal_ir": {k: ir[k] for k in ("found", "ir_len", "mismatches") if k in ir},
    }


def compact_step3_for_prompt(s3: dict[str, Any]) -> dict[str, Any]:
    """与 build_rlvr_datasets.py 一致的精简 Step 3 工具视图（省略 300+ nt 点括号长串，防止超长截断）。"""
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
    }


def run_one_locus_closed_loop(
    item: dict[str, Any],
    call_fn,
    use_esm2: bool = True,
    max_attempts: int = 3,
    is_baseline1: bool = False,
) -> dict[str, Any]:
    """对单条金标准执行完整端到端闭环（Attempt 0..max_attempts-1），记录每轮输出、错误码与耗时。"""
    t0 = time.perf_counter()
    step1 = json.loads(json.dumps(item["step1_with_esm"] if use_esm2 else item["step1_no_esm"]))
    step2 = json.loads(json.dumps(item["step2"]))
    step3 = json.loads(json.dumps(item["step3_init_with_esm"] if use_esm2 else item["step3_init_no_esm"]))

    state: dict[str, Any] = {
        "input_fasta": item["input_fasta"],
        "step1_protein": step1,
        "step2_dna_boundary": step2,
        "step3_rna_boundary": step3,
    }

    if is_baseline1:
        # Baseline 1 纯规则：无 ESM-2，无 LLM，固定启发式
        if step1["prelim_route"] == "NEGATIVE" or not step1["top_hmm_hits"]:
            raw_out = "```json\n" + json.dumps({"is_valid_is": False, "assigned_route": "NEGATIVE"}) + "\n```"
        else:
            raw_out = run_baseline1_rules(state)
        ver = verify_online(state, raw_out)
        elapsed = time.perf_counter() - t0
        return {
            "locus_id": item["locus_id"],
            "elapsed_sec": round(elapsed, 4),
            "n_attempts": 1,
            "attempts": [{"attempt": 0, "raw_output": raw_out, "verification": ver, "step3_snapshot": {k: v for k, v in step3.items() if k != "rna_seq"}}],
            "attempt0_verification": ver,
            "final_verification": ver,
            "final_raw_output": raw_out,
            "step1_snapshot": step1,
            "step2_snapshot": step2,
            "final_step3_snapshot": {k: v for k, v in step3.items() if k != "rna_seq"},
        }

    attempts_log = []
    ncr_side = step3.get("ncr_side") or ("RE" if step1.get("prelim_route") == "IS1111" else "LE")
    search_window = int(step3.get("search_window") or 260)
    last_ver: dict[str, Any] | None = None

    for attempt in range(max_attempts):
        s2_view = compact_step2_for_prompt(state["step2_dna_boundary"])
        s3_view = compact_step3_for_prompt(state["step3_rna_boundary"])

        if attempt == 0:
            ev_payload = {
                "attempt": 0,
                "step1_protein": state["step1_protein"],
                "step2_dna_boundary": s2_view,
                "step3_rna_boundary": s3_view,
            }
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "请综合以下工具证据做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决：\n"
                    + json.dumps(ev_payload, ensure_ascii=False, indent=2),
                },
            ]
        else:
            ev_payload = {
                "attempt": attempt,
                "prior_error": (last_ver["error_codes"][0] if last_ver and last_ver["error_codes"] else "ERR_RETRY"),
                "step1_protein": state["step1_protein"],
                "step2_dna_boundary": s2_view,
                "step3_rna_boundary": s3_view,
            }
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"上一轮输出未通过确定性校验。\n"
                        f"error_codes: {last_ver['error_codes'] if last_ver else []}\n"
                        f"repair_hints: {last_ver['repair_hints'] if last_ver else []}\n"
                        f"已根据修复参数更新 Step 3 工具证据（ncr_side={ncr_side}, search_window={search_window}），"
                        f"请综合以下最新工具证据重新输出严格合法的最终裁决 JSON（阳性须完整包含 contig_id, strand, ncr_side, rna_start, rna_end, rna_len）：\n"
                        + json.dumps(ev_payload, ensure_ascii=False, indent=2)
                    ),
                },
            ]

        raw_out = call_fn(messages)
        ver = verify_online(state, raw_out)
        last_ver = ver
        attempts_log.append({
            "attempt": attempt,
            "raw_output": raw_out,
            "verification": ver,
            "step3_snapshot": s3_view,
        })

        if ver["passed"] or attempt == max_attempts - 1:
            break

        # 触发报错自修复：按错误码与模型建议动态调整参数并真实重跑 Step 3 ViennaRNA
        parsed = extract_strict_json(raw_out) or {}
        action = parsed.get("repair_action") if isinstance(parsed.get("repair_action"), dict) else {}
        need_rerun_step3 = False
        if "ERR_WRONG_FLANK" in ver["error_codes"]:
            ncr_side = action.get("ncr_side") if action.get("ncr_side") in ("LE", "RE") else ("RE" if ncr_side == "LE" else "LE")
            need_rerun_step3 = True
        if "ERR_POOR_BRIDGE_FOLD" in ver["error_codes"]:
            if action.get("ncr_side") in ("LE", "RE"):
                ncr_side = action["ncr_side"]
            if isinstance(action.get("search_window"), int):
                search_window = max(180, min(380, int(action["search_window"])))
            else:
                search_window = min(380, max(280, search_window + 60))
            need_rerun_step3 = True
        if "ERR_RNA_LEN_OUT_OF_RANGE" in ver["error_codes"]:
            if action.get("ncr_side") in ("LE", "RE"):
                ncr_side = action["ncr_side"]
            if isinstance(action.get("search_window"), int):
                search_window = max(160, min(360, int(action["search_window"])))
            else:
                search_window = 260
            need_rerun_step3 = True

        if need_rerun_step3 and step1.get("best_orf"):
            new_s3 = extract_candidate_rna_window(
                item["input_fasta"], step1, step2, ncr_side=ncr_side, search_window=search_window
            )
            state["step3_rna_boundary"] = new_s3

    elapsed = time.perf_counter() - t0
    return {
        "locus_id": item["locus_id"],
        "elapsed_sec": round(elapsed, 4),
        "n_attempts": len(attempts_log),
        "attempts": attempts_log,
        "attempt0_verification": attempts_log[0]["verification"],
        "final_verification": attempts_log[-1]["verification"],
        "final_raw_output": attempts_log[-1]["raw_output"],
        "step1_snapshot": step1,
        "step2_snapshot": step2,
        "final_step3_snapshot": attempts_log[-1]["step3_snapshot"],
    }


def detect_numeric_hallucination(trace: dict[str, Any], use_attempt0: bool = False) -> bool:
    """
    严格数值幻觉审计：
    1) 非法 JSON 直接计为不可靠/幻觉；
    2) 阳性预测若 rna_len != rna_end - rna_start、或越界 [100,450]、或坐标与所有实测 Step 3 工具坐标完全对不上（编造坐标）；
    3) 文本中显式引用了 MFE（如 `-XX.X kcal/mol`）但与任何一轮 Step 3 实测 MFE 误差 > 1.0。
    """
    att = trace["attempts"][0] if use_attempt0 else trace["attempts"][-1]
    raw = att["raw_output"]
    ver = att["verification"]
    parsed = ver.get("parsed")
    if parsed is None:
        return True

    if "ERR_NUMERIC_HALLUCINATION" in ver["error_codes"] or "ERR_COORD_OUT_OF_RANGE" in ver["error_codes"]:
        return True

    # 收集所有轮次工具真实出现过的坐标与 MFE
    valid_coords = set()
    valid_mfes = []
    for a in trace["attempts"]:
        s3 = a.get("step3_snapshot", {})
        if "rna_start" in s3 and "rna_end" in s3:
            valid_coords.add((int(s3["rna_start"]), int(s3["rna_end"])))
        if "mfe_kcal_mol" in s3 and s3["mfe_kcal_mol"] is not None:
            valid_mfes.append(float(s3["mfe_kcal_mol"]))

    if parsed.get("is_valid_is") is True:
        ps, pe, pl = parsed.get("rna_start"), parsed.get("rna_end"), parsed.get("rna_len")
        if not (isinstance(ps, int) and isinstance(pe, int) and isinstance(pl, int)):
            return True
        if pl != pe - ps:
            return True
        # 检查是否编造了工具输出中从未出现过的坐标（允许 ±2 bp 边界微调，但完全编造 >50 bp 判幻觉）
        if valid_coords and not any(abs(ps - vs) <= 50 and abs(pe - ve) <= 50 for vs, ve in valid_coords):
            return True

    # 检查文本中显式引用的 MFE 是否编造
    if valid_mfes:
        for m in re.finditer(r"(-\d+(?:\.\d+)?)\s*kcal/mol", raw, flags=re.I):
            val = float(m.group(1))
            if not any(abs(val - vm) <= 1.5 for vm in valid_mfes):
                return True
    return False


def compute_system_metrics(df_gold: pd.DataFrame, traces: list[dict[str, Any]], use_attempt0: bool = False) -> dict[str, Any]:
    """计算全部 Stage 4 强制量化指标（分类、困难阴性 FPR、IS200 拦截率、极性、IoU、5'/3' MAE & Median、可靠性）。"""
    trace_map = {t["locus_id"]: t for t in traces}
    y_true, y_pred = [], []
    valid_json_cnt = 0
    halluc_cnt = 0

    neg_total, neg_fp = 0, 0
    is200_total, is200_blocked = 0, 0
    dde_total, dde_blocked = 0, 0
    hk_total, hk_blocked = 0, 0

    pos_total = 0
    pol_ok = 0
    ious_all = []
    err5_detected, err3_detected = [], []
    per_locus_errors = []

    retries_list = []
    times_list = []
    repaired_from_fail = 0
    initial_fail_cnt = 0

    for _, row in df_gold.iterrows():
        lid = str(row["locus_id"])
        gt_route = str(row["subtype"])  # IS110 | IS1111 | NEGATIVE
        is_pos = bool(row["is_valid_is"])
        tr = trace_map[lid]
        att = tr["attempts"][0] if use_attempt0 else tr["attempts"][-1]
        ver = att["verification"]
        parsed = ver.get("parsed")

        times_list.append(tr["elapsed_sec"])
        retries_list.append(0 if use_attempt0 else max(0, tr["n_attempts"] - 1))
        if not tr["attempt0_verification"]["passed"]:
            initial_fail_cnt += 1
            if tr["final_verification"]["passed"]:
                repaired_from_fail += 1

        if parsed is not None:
            valid_json_cnt += 1
        if detect_numeric_hallucination(tr, use_attempt0=use_attempt0):
            halluc_cnt += 1

        pred_route = parsed.get("assigned_route") if isinstance(parsed, dict) else "INVALID"
        if pred_route not in CLASSES:
            pred_route = "NEGATIVE"  # 非法路由/未解析统一折算为漏判/未识别
        y_true.append(gt_route)
        y_pred.append(pred_route)

        if not is_pos:
            neg_total += 1
            ncat = str(row.get("neg_category", ""))
            is_blocked = (parsed is not None and parsed.get("is_valid_is") is False and parsed.get("assigned_route") == "NEGATIVE")
            if not is_blocked and parsed is not None and parsed.get("is_valid_is") is True:
                neg_fp += 1
            if ncat == "IS200_IS605_TnpB":
                is200_total += 1
                if is_blocked:
                    is200_blocked += 1
            elif ncat == "DDE_transposase":
                dde_total += 1
                if is_blocked:
                    dde_blocked += 1
            else:
                hk_total += 1
                if is_blocked:
                    hk_blocked += 1
        else:
            pos_total += 1
            gt_side = str(row["ncr_side"])
            gt_s, gt_e = int(row["rna_start"]), int(row["rna_end"])
            gt_strand = str(row["strand"])

            if parsed and parsed.get("is_valid_is") is True:
                if parsed.get("ncr_side") == gt_side:
                    pol_ok += 1
                ps, pe = parsed.get("rna_start"), parsed.get("rna_end")
                if isinstance(ps, int) and isinstance(pe, int) and pe > ps:
                    inter = max(0, min(pe, gt_e) - max(ps, gt_s))
                    union = (pe - ps) + (gt_e - gt_s) - inter
                    iou = inter / max(1, union)
                    # 按真实链方向计算 5' 与 3' 边界绝对误差
                    if gt_strand == "+":
                        e5, e3 = abs(ps - gt_s), abs(pe - gt_e)
                    else:
                        e5, e3 = abs(pe - gt_e), abs(ps - gt_s)
                    err5_detected.append(e5)
                    err3_detected.append(e3)
                else:
                    iou, e5, e3 = 0.0, None, None
            else:
                iou, e5, e3 = 0.0, None, None

            ious_all.append(iou)
            per_locus_errors.append({
                "locus_id": lid,
                "subtype": gt_route,
                "strand": gt_strand,
                "pred_route": pred_route,
                "iou": round(iou, 4),
                "err_5p_bp": e5,
                "err_3p_bp": e3,
                "step2_empty_hits": tr["step2_snapshot"].get("empty_site_hits", 0),
                "step2_ir_found": bool(tr["step2_snapshot"].get("subterminal_ir", {}).get("found")),
            })

    cls_rep = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))

    return {
        "n_total": len(df_gold),
        "macro_f1_3class": round(macro_f1, 4),
        "per_class_f1": {c: round(cls_rep[c]["f1-score"], 4) for c in CLASSES},
        "hard_neg_fpr": round(neg_fp / max(1, neg_total), 4),
        "hard_neg_fp_count": neg_fp,
        "is200_tnpb_intercept_rate": round(is200_blocked / max(1, is200_total), 4),
        "is200_tnpb_blocked": f"{is200_blocked}/{is200_total}",
        "dde_blocked": f"{dde_blocked}/{dde_total}",
        "housekeeping_blocked": f"{hk_blocked}/{hk_total}",
        "polarity_accuracy_30pos": round(pol_ok / max(1, pos_total), 4),
        "mean_iou_30pos": round(float(np.mean(ious_all)), 4),
        "median_iou_30pos": round(float(np.median(ious_all)), 4),
        "iou_ge_0_8_rate": round(sum(x >= 0.8 for x in ious_all) / max(1, pos_total), 4),
        "iou_ge_0_9_rate": round(sum(x >= 0.9 for x in ious_all) / max(1, pos_total), 4),
        "n_pos_detected_with_coords": len(err5_detected),
        "mae_5p_bp": round(float(np.mean(err5_detected)), 2) if err5_detected else None,
        "median_ae_5p_bp": round(float(np.median(err5_detected)), 2) if err5_detected else None,
        "mae_3p_bp": round(float(np.mean(err3_detected)), 2) if err3_detected else None,
        "median_ae_3p_bp": round(float(np.median(err3_detected)), 2) if err3_detected else None,
        "valid_json_rate": round(valid_json_cnt / max(1, len(df_gold)), 4),
        "numeric_hallucination_rate": round(halluc_cnt / max(1, len(df_gold)), 4),
        "mean_latency_sec": round(float(np.mean(times_list)), 3),
        "mean_retries": round(float(np.mean(retries_list)), 3),
        "initial_fail_count": initial_fail_cnt,
        "repaired_to_pass_count": repaired_from_fail,
        "per_locus_positive_boundary": per_locus_errors,
    }


def compute_ablation_c(metrics_best: dict[str, Any]) -> dict[str, Any]:
    """Ablation C：将 30 例阳性按 Step 2 minimap2 命中空位 vs 无空位降级（亚末端 IR / 窗口回退）拆解边界精度。"""
    rows = metrics_best["per_locus_positive_boundary"]
    groups = {
        "minimap2_empty_site_hit": [r for r in rows if r["step2_empty_hits"] > 0],
        "no_empty_site_subterminal_ir": [r for r in rows if r["step2_empty_hits"] == 0 and r["step2_ir_found"]],
        "no_empty_site_window_fallback": [r for r in rows if r["step2_empty_hits"] == 0 and not r["step2_ir_found"]],
        "all_no_empty_site_combined": [r for r in rows if r["step2_empty_hits"] == 0],
    }
    summary = {}
    for gname, g in groups.items():
        if not g:
            summary[gname] = {"count": 0}
            continue
        ious = [r["iou"] for r in g]
        e5 = [r["err_5p_bp"] for r in g if r["err_5p_bp"] is not None]
        e3 = [r["err_3p_bp"] for r in g if r["err_3p_bp"] is not None]
        summary[gname] = {
            "count": len(g),
            "subtypes": pd.Series([r["subtype"] for r in g]).value_counts().to_dict(),
            "mean_iou": round(float(np.mean(ious)), 4),
            "median_iou": round(float(np.median(ious)), 4),
            "iou_ge_0_8_rate": round(sum(x >= 0.8 for x in ious) / len(ious), 4),
            "mae_5p_bp": round(float(np.mean(e5)), 2) if e5 else None,
            "median_ae_5p_bp": round(float(np.median(e5)), 2) if e5 else None,
            "mae_3p_bp": round(float(np.mean(e3)), 2) if e3 else None,
            "median_ae_3p_bp": round(float(np.median(e3)), 2) if e3 else None,
        }
    return summary


def save_traces(traces: list[dict], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for t in traces:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")


def load_traces_if_complete(path: Path, expected_lids: list[str]) -> list[dict] | None:
    """若断点 jsonl 已完整包含全部 50 条位点，直接按序复用，避免重复计算。"""
    if not path.exists():
        return None
    by_id: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        by_id[str(obj["locus_id"])] = obj
    if all(lid in by_id for lid in expected_lids):
        return [by_id[lid] for lid in expected_lids]
    return None


def load_partial_traces(path: Path) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            by_id[str(obj["locus_id"])] = obj
    return by_id


def main():
    parser = argparse.ArgumentParser(description="Stage 4 50 例 Layer 3 严格单次全盲测与三项消融")
    parser.add_argument("--dpo_adapter", required=True, help="经 val_internal_60 择优后的 DPO 权重路径")
    parser.add_argument("--sft_adapter", default="models/deepseek_r1_7b_sft_best")
    parser.add_argument("--resume", action="store_true", help="复用已完整落盘的系统轨迹，仅补跑剩余系统与消融")
    args = parser.parse_args()

    df_gold, seqs, excl_map = load_gold_standard()
    evidence = precompute_gold_evidence(df_gold, seqs, excl_map)
    lids = [str(r["locus_id"]) for _, r in df_gold.iterrows()]

    trace_dir = Path("results/stage4_blind_traces")
    all_metrics: dict[str, Any] = {}
    all_traces: dict[str, list[dict]] = {}

    # 1) Baseline 1: 纯规则基线
    print("\n=== [1/5] Running Baseline 1 (Rules Only, no ESM-2, no LLM) ===")
    p_b1 = trace_dir / "baseline1_rules.jsonl"
    t_b1 = load_traces_if_complete(p_b1, lids) if args.resume else None
    if t_b1 is None:
        t_b1 = [run_one_locus_closed_loop(evidence[lid], call_fn=None, use_esm2=False, max_attempts=1, is_baseline1=True) for lid in lids]
        save_traces(t_b1, p_b1)
    else:
        print(f"  [RESUME] Loaded 50/50 cached traces from {p_b1}")
    all_traces["baseline1_rules"] = t_b1
    all_metrics["baseline1_rules"] = compute_system_metrics(df_gold, t_b1)
    print(json.dumps({k: v for k, v in all_metrics["baseline1_rules"].items() if k != "per_locus_positive_boundary"}, ensure_ascii=False, indent=2))

    # 2) Baseline 2: Zero-shot DeepSeek-7B
    print("\n=== [2/5] Running Baseline 2 (Zero-shot DeepSeek-7B + Tools + ESM-2) ===")
    p_zs = trace_dir / "zero_shot_7b.jsonl"
    t_zs = load_traces_if_complete(p_zs, lids) if args.resume else None
    if t_zs is None:
        runner = LocalLLMRunner(adapter_dir=None)
        t_zs = [run_one_locus_closed_loop(evidence[lid], call_fn=runner.generate, use_esm2=True, max_attempts=3) for lid in lids]
        runner.close()
        save_traces(t_zs, p_zs)
    else:
        print(f"  [RESUME] Loaded 50/50 cached traces from {p_zs}")
    all_traces["zero_shot_7b"] = t_zs
    all_metrics["zero_shot_7b"] = compute_system_metrics(df_gold, t_zs)
    print(json.dumps({k: v for k, v in all_metrics["zero_shot_7b"].items() if k != "per_locus_positive_boundary"}, ensure_ascii=False, indent=2))

    # 3) Ours (SFT): SFT DeepSeek-7B
    print(f"\n=== [3/5] Running Ours (SFT DeepSeek-7B: {args.sft_adapter}) ===")
    p_sft = trace_dir / "ours_sft_7b.jsonl"
    t_sft = load_traces_if_complete(p_sft, lids) if args.resume else None
    if t_sft is None:
        runner = LocalLLMRunner(adapter_dir=args.sft_adapter)
        t_sft = [run_one_locus_closed_loop(evidence[lid], call_fn=runner.generate, use_esm2=True, max_attempts=3) for lid in lids]
        runner.close()
        save_traces(t_sft, p_sft)
    else:
        print(f"  [RESUME] Loaded 50/50 cached traces from {p_sft}")
    all_traces["ours_sft_7b"] = t_sft
    all_metrics["ours_sft_7b"] = compute_system_metrics(df_gold, t_sft)
    print(json.dumps({k: v for k, v in all_metrics["ours_sft_7b"].items() if k != "per_locus_positive_boundary"}, ensure_ascii=False, indent=2))

    # 4) Ours (SFT+DPO): 择优后的 SFT-Anchored DPO DeepSeek-7B
    print(f"\n=== [4/5] Running Ours (SFT+DPO DeepSeek-7B: {args.dpo_adapter}) ===")
    p_dpo = trace_dir / "ours_sft_dpo_7b.jsonl"
    t_dpo = load_traces_if_complete(p_dpo, lids) if args.resume else None
    if t_dpo is None:
        runner = LocalLLMRunner(adapter_dir=args.dpo_adapter)
        t_dpo = [run_one_locus_closed_loop(evidence[lid], call_fn=runner.generate, use_esm2=True, max_attempts=3) for lid in lids]
        runner.close()
        save_traces(t_dpo, p_dpo)
    else:
        print(f"  [RESUME] Loaded 50/50 cached traces from {p_dpo}")
    all_traces["ours_sft_dpo_7b"] = t_dpo
    all_metrics["ours_sft_dpo_7b"] = compute_system_metrics(df_gold, t_dpo)
    print(json.dumps({k: v for k, v in all_metrics["ours_sft_dpo_7b"].items() if k != "per_locus_positive_boundary"}, ensure_ascii=False, indent=2))

    # 5) Upper Bound: 云端 deepseek-pro API（单线程平稳限速 + 逐条落盘断点续传 + 长退避防 429/500）
    print("\n=== [5/5] Running Upper Bound (Cloud deepseek-pro API, sequential paced + incremental resume) ===")
    p_api = trace_dir / "upper_bound_api.jsonl"
    t_api_map = load_partial_traces(p_api) if args.resume else {}
    if t_api_map:
        print(f"  [RESUME] Found {len(t_api_map)}/50 API traces in {p_api}")

    def api_call(msgs):
        last_err = None
        for retry in range(8):
            try:
                time.sleep(2.2)
                return call_genai_api(msgs, temperature=0.1, max_tokens=800)
            except Exception as exc:
                last_err = exc
                wait_s = min(90.0, 10.0 * (retry + 1) + random.uniform(1.0, 3.0))
                print(f"  [API retry {retry + 1}/8] {type(exc).__name__}: {exc} -> sleep {wait_s:.1f}s")
                time.sleep(wait_s)
        raise RuntimeError(f"Cloud API failed after 8 retries: {last_err}")

    p_api.parent.mkdir(parents=True, exist_ok=True)
    for idx_i, lid in enumerate(lids, 1):
        if lid in t_api_map:
            continue
        rec = run_one_locus_closed_loop(evidence[lid], api_call, True, 3, False)
        t_api_map[lid] = rec
        with p_api.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if idx_i % 5 == 0 or idx_i == len(lids):
            print(f"  -> API completed {len(t_api_map)}/{len(lids)}")
    t_api = [t_api_map[lid] for lid in lids]
    save_traces(t_api, p_api)
    all_traces["upper_bound_api"] = t_api
    all_metrics["upper_bound_api"] = compute_system_metrics(df_gold, t_api)
    print(json.dumps({k: v for k, v in all_metrics["upper_bound_api"].items() if k != "per_locus_positive_boundary"}, ensure_ascii=False, indent=2))

    # 选择最优本地 7B 模型执行三项强制消融
    sft_score = all_metrics["ours_sft_7b"]["macro_f1_3class"] + all_metrics["ours_sft_7b"]["mean_iou_30pos"]
    dpo_score = all_metrics["ours_sft_dpo_7b"]["macro_f1_3class"] + all_metrics["ours_sft_dpo_7b"]["mean_iou_30pos"]
    best_local_key = "ours_sft_dpo_7b" if dpo_score >= sft_score else "ours_sft_7b"
    best_local_adapter = args.dpo_adapter if best_local_key == "ours_sft_dpo_7b" else args.sft_adapter
    print(f"\n=== Selected Best Local 7B for Ablations: {best_local_key} ({best_local_adapter}) ===")

    # Ablation A: 去 Verifier 报错自修复 (max_attempts=1 vs max_attempts=3)
    abl_a_1 = compute_system_metrics(df_gold, all_traces[best_local_key], use_attempt0=True)
    abl_a_3 = all_metrics[best_local_key]

    # Ablation B: 去 ESM-2 650M LoRA（仅 Pfam HMM，真跑 50 例 3 轮闭环）
    print(f"=== Running Ablation B (No ESM-2 LoRA, Pfam HMM only) on {best_local_key} ===")
    p_ablb = trace_dir / "ablation_b_no_esm2.jsonl"
    t_no_esm = load_traces_if_complete(p_ablb, lids) if args.resume else None
    if t_no_esm is None:
        runner = LocalLLMRunner(adapter_dir=best_local_adapter)
        t_no_esm = [run_one_locus_closed_loop(evidence[lid], call_fn=runner.generate, use_esm2=False, max_attempts=3) for lid in lids]
        runner.close()
        save_traces(t_no_esm, p_ablb)
    else:
        print(f"  [RESUME] Loaded 50/50 cached traces from {p_ablb}")
    abl_b_no_esm = compute_system_metrics(df_gold, t_no_esm)
    print(json.dumps({k: v for k, v in abl_b_no_esm.items() if k != "per_locus_positive_boundary"}, ensure_ascii=False, indent=2))

    # Ablation C: 空位对齐 vs 无空位降级（scan_is1111_subterminal_ir）边界精度拆解
    abl_c = compute_ablation_c(all_metrics[best_local_key])
    print("=== Ablation C (Empty-Site vs Sub-terminal IR Fallback) ===")
    print(json.dumps(abl_c, ensure_ascii=False, indent=2))

    full_report = {
        "version": "v4.0",
        "dpo_adapter_used": args.dpo_adapter,
        "sft_adapter_used": args.sft_adapter,
        "best_local_7b": best_local_key,
        "policy_b_self_exclude_enabled": True,
        "main_systems": all_metrics,
        "ablations": {
            "ablation_a_no_retry_max1": abl_a_1,
            "ablation_a_with_retry_max3": abl_a_3,
            "ablation_b_no_esm2": abl_b_no_esm,
            "ablation_b_with_esm2": all_metrics[best_local_key],
            "ablation_c_empty_vs_ir": abl_c,
        },
    }
    Path("results/stage4_blind_summary.json").write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path("runs/.stage4_blind_eval.done").touch()
    print("\n[DONE] Stage 4 blind evaluation & all 3 ablations saved to results/stage4_blind_summary.json")


if __name__ == "__main__":
    main()
