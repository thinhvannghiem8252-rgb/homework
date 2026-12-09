"""
IS-RNA-Scout v7.2 隔离升级编排脚本（P2-1a 约束解码 + P2-1b 零截断紧凑重训 + P2-2 val_60 严格 OOS 全系评测）。

核心原则与防污染红线：
1. 严格隔离：绝不覆盖任何已冻结的 `v7.1` 模型（`models/deepseek_r1_7b_v7_1_dpo`）、`results/v7_1_*` 与 `logs/v7_1_*`；
   全部新资产写入 `data/v7_2_*`、`models/deepseek_r1_7b_v7_2_*`、`logs/v7_2_*`、`results/v7_2_eval/` 与 `results/v7_2_phase3/`；
2. 三重零泄露（`0/0/0`）：构建 `v7.2` 蒸馏集时，使用 MMseqs2（蛋白 >=30% / 核酸 >=80%）同时强制隔离
   `Layer 3 (50)`、`Layer 3b (30)` 与 **`val_60` 严格 OOS (`41`)**，确保 `v7.2 Local 7B` 在 `val_60` 上也是绝对零泄露；
3. 零额外教师 API 费用：复用已落盘的 `v7_1_distill_sft_balanced.jsonl` 与 `v7_1_distill_dpo.jsonl` 教师离散动作，
   通过 `compact_prompt_v7_2` 压缩约 40% Prompt 体积，消除 15.8% 超 3072-token 截断；
4. 推理端启用 P2-1a 零依赖约束解码器（`ThinkBudgetLogitsProcessor` + `CounterfactualEnumLogitsProcessor`），
   彻底清零野生 OOD 中曾出现的 `ERR_INVALID_ROUTE`（`LE/RE` 漂移）与思考超时截断。

阶段列表：
- `build_data`: MMseqs2 0/0/0 过滤（L3 + L3b + val_60 OOS 41）+ 紧凑重渲染 + 截断率对比审计
- `train`: 独立 CUDA 子进程运行 3-epoch completion_only SFT + SFT-Anchored DPO
- `eval_benchmarks`: 在 Dev/Diagnostic Layer 3 (50) & Layer 3b (30) 上评测 `v7.2 Local 7B` 并输出 A/B 门控
- `eval_val60_oos`: P2-2 — 在 `val_60` 严格 OOS (`n=41`) 上运行 `v7.1 NoLLM` / `v7.2 Local 7B` / `v7.1 Full CF-BoN3`
- `eval_phase3_342`: 复用 `phase3_profiles_cache.jsonl` 在 342 条严格未见野生位点上运行 `v7.2 Local 7B` 并统计合法 JSON 与 Top 25 共识
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v5_datasets_and_layer3b import run_mmseqs_overlap
from scripts.run_v5_benchmark import compute_v5_metrics
from scripts.v7_1.calibrate_v7_1_layer2 import (
    DEFAULT_OUT as DEFAULT_CALIBRATION_PATH,
    _macro_f1_3class,
    load_layer2_calibration_sets,
)
from scripts.v7_1.run_v7_1_phase_a_and_gate import build_v7_1_fusion
from src.tools.verifier import extract_strict_json
from src.v6_scaling.eval_v6_final import Local7BV6Runner, count_schema_errors
from src.v6_scaling.evidence_v6 import (
    get_or_build_v6_gold_evidence,
    load_v6_models,
    load_val60_records_with_seq,
)
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl, load_done_ids
from src.v7_agent.compact_prompt_v7_2 import (
    COMPACT_SYSTEM_PROMPT_V7_2,
    build_compact_user_msg_v7_2,
    extract_selected_cand_ids_from_messages,
    recompress_v7_1_user_msg,
)
from src.v7_agent.counterfactual_judge import (
    build_counterfactual_packet,
    materialize_counterfactual_action,
    run_v7_1_locus,
)
from src.v7_agent.multi_orf_evidence import build_v7_1_multi_orf_profiles

V71_POOL_JSONL = ROOT / "data/v7_1_distill_pool.jsonl"
V71_SFT_BAL_JSONL = ROOT / "data/v7_1_distill_sft_balanced.jsonl"
V71_DPO_JSONL = ROOT / "data/v7_1_distill_dpo.jsonl"

V72_SFT_JSONL = ROOT / "data/v7_2_distill_sft.jsonl"
V72_DPO_JSONL = ROOT / "data/v7_2_distill_dpo.jsonl"
V72_SFT_DIR = str(ROOT / "models/deepseek_r1_7b_v7_2_sft")
V72_DPO_DIR = str(ROOT / "models/deepseek_r1_7b_v7_2_dpo")
V72_EVAL_DIR = ROOT / "results/v7_2_eval"
V72_P3_DIR = ROOT / "results/v7_2_phase3"
V72_AUDIT_JSON = ROOT / "logs/v7_2_zero_leak_audit.json"
V72_SFT_LOG = ROOT / "logs/v7_2_sft_metrics.jsonl"
V72_TRAIN_SUM = ROOT / "logs/v7_2_training_summary.json"


def _extract_val60_oos_sequences() -> tuple[set[str], dict[str, str], dict[str, str]]:
    """提取 val_60 严格 OOS (n=41) 的 ID 集合、蛋白序列（pyrodigal）与核酸序列，供 MMseqs2 0/0/0 硬隔离。"""
    import pyrodigal

    val60_oos_items, _, _ = load_layer2_calibration_sets(exclude_cnn2d_train=True)
    oos_ids = {lid for lid, _, _ in val60_oos_items}
    val_recs = load_val60_records_with_seq()
    rec_by_id = {str(r["locus_id"]): r for r in val_recs}

    finder = pyrodigal.GeneFinder(meta=True)
    v_prot: dict[str, str] = {}
    v_nuc: dict[str, str] = {}
    for lid, _, _ in val60_oos_items:
        rec = rec_by_id.get(lid)
        if not rec or not rec.get("seq"):
            continue
        seq_str = str(rec["seq"]).upper()
        v_nuc[lid] = seq_str
        best_aa = ""
        for g in finder.find_genes(seq_str.encode("ascii")):
            aa = g.translate(include_stop=False)
            if len(aa) > len(best_aa):
                best_aa = aa
        if len(best_aa) >= 50:
            v_prot[lid] = best_aa
    return oos_ids, v_prot, v_nuc


def _recompress_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """将完整多轮对话中的 System Prompt 与首轮 User Message 替换为 v7.2 紧凑版本。"""
    keep_cids = extract_selected_cand_ids_from_messages(messages)
    out: list[dict[str, str]] = []
    user_seen = False
    for m in messages:
        role = m["role"]
        cnt = m["content"]
        if role == "system":
            out.append({"role": "system", "content": COMPACT_SYSTEM_PROMPT_V7_2})
        elif role == "user" and not user_seen:
            user_seen = True
            out.append({"role": "user", "content": recompress_v7_1_user_msg(cnt, keep_cand_ids=keep_cids)})
        else:
            out.append({"role": role, "content": cnt})
    return out


def _write_fasta_dict(path: Path, seq_map: dict[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for k, v in seq_map.items():
            if v:
                fh.write(f">{k}\n{v}\n")
    return path


def build_v7_2_zero_leak_compact_data() -> dict[str, Any]:
    """
    构建 v7.2 三重零泄露（0/0/0 vs L3, L3b, val_60 OOS 41）紧凑 SFT/DPO 数据集，
    并用真实分词器对比压缩前后的 >3072 截断率。
    """
    from transformers import AutoTokenizer
    from src.v6_scaling.train_v6_1_hotfix import BASE_MODEL, _format_r1_completion

    V72_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / "data/_tmp_v72_audit"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pool_rows = [json.loads(l) for l in V71_POOL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    pool_by_id = {str(r["locus_id"]): r for r in pool_rows}

    # 1. 收集候选池蛋白/核酸序列（兼容 aa / aa_seq 键名）
    cand_prot: dict[str, str] = {}
    cand_nuc: dict[str, str] = {}
    for lid, r in pool_by_id.items():
        aa = str(r.get("aa") or r.get("aa_seq") or "").upper().strip("*")
        if len(aa) >= 30:
            cand_prot[lid] = aa
        if r.get("seq") and len(str(r["seq"])) >= 100:
            cand_nuc[lid] = str(r["seq"]).upper()

    cand_prot_fa = _write_fasta_dict(tmp_dir / "v72_cand.faa", cand_prot)
    cand_nuc_fa = _write_fasta_dict(tmp_dir / "v72_cand.fna", cand_nuc)

    # 2. 收集 val_60 strict OOS (41) 序列并执行 MMseqs2 硬隔离
    oos_ids, v60_prot, v60_nuc = _extract_val60_oos_sequences()
    v60_prot_fa = _write_fasta_dict(tmp_dir / "val60_oos41.faa", v60_prot)
    v60_nuc_fa = _write_fasta_dict(tmp_dir / "val60_oos41.fna", v60_nuc)

    drop_ids: set[str] = set(oos_ids)
    val60_prot_hits = run_mmseqs_overlap(cand_prot_fa, v60_prot_fa, "v72_vs_val60_p", 0.3, is_nuc=False) if v60_prot else set()
    val60_nuc_hits = run_mmseqs_overlap(cand_nuc_fa, v60_nuc_fa, "v72_vs_val60_n", 0.8, is_nuc=True) if v60_nuc else set()
    drop_ids |= val60_prot_hits | val60_nuc_hits

    # 3. 过滤并重渲染 SFT 与 DPO
    sft_raw = [json.loads(l) for l in V71_SFT_BAL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    dpo_raw = [json.loads(l) for l in V71_DPO_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)

    def _sft_tok_len(msgs: list[dict[str, str]]) -> int:
        ptxt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        ctxt = _format_r1_completion(msgs[-1]["content"], ptxt.endswith("<think>\n"))
        return len(tok.encode(ptxt + ctxt, add_special_tokens=False))

    v71_over = sum(1 for r in sft_raw if _sft_tok_len(r["messages"]) > 3040)

    sft_v72: list[dict[str, Any]] = []
    sft_dropped_val60 = 0
    v72_lens: list[int] = []
    for r in sft_raw:
        if str(r["locus_id"]) in drop_ids:
            sft_dropped_val60 += 1
            continue
        new_r = dict(r)
        new_r["messages"] = _recompress_messages(r["messages"])
        sft_v72.append(new_r)
        v72_lens.append(_sft_tok_len(new_r["messages"]))

    dpo_v72: list[dict[str, Any]] = []
    dpo_dropped_val60 = 0
    dpo_v72_over = 0
    for r in dpo_raw:
        lid = str(r.get("locus_id", ""))
        if lid in drop_ids:
            dpo_dropped_val60 += 1
            continue
        new_r = dict(r)
        keep_cids = extract_selected_cand_ids_from_messages(r["chosen"] + r["rejected"])
        new_prompt = []
        u_done = False
        for m in r["prompt"]:
            if m["role"] == "system":
                new_prompt.append({"role": "system", "content": COMPACT_SYSTEM_PROMPT_V7_2})
            elif m["role"] == "user" and not u_done:
                u_done = True
                new_prompt.append({"role": "user", "content": recompress_v7_1_user_msg(m["content"], keep_cand_ids=keep_cids)})
            else:
                new_prompt.append(m)
        new_r["prompt"] = new_prompt
        dpo_v72.append(new_r)

        ptxt = tok.apply_chat_template(new_prompt, tokenize=False, add_generation_prompt=True)
        c_txt = _format_r1_completion(r["chosen"][0]["content"], ptxt.endswith("<think>\n"))
        r_txt = _format_r1_completion(r["rejected"][0]["content"], ptxt.endswith("<think>\n"))
        max_pair_len = max(
            len(tok.encode(ptxt + c_txt, add_special_tokens=False)) + 1,
            len(tok.encode(ptxt + r_txt, add_special_tokens=False)) + 1,
        )
        if max_pair_len > 3072:
            dpo_v72_over += 1

    # 4. 二次复核：断言过滤后的最终训练 ID 与 L3 (50)、L3b (30)、val_60 OOS (41) 均为 0/0/0 蛋白+核酸重叠
    final_ids = {str(r["locus_id"]) for r in sft_v72} | {str(r.get("locus_id", "")) for r in dpo_v72}
    final_prot_fa = _write_fasta_dict(tmp_dir / "v72_final.faa", {lid: cand_prot[lid] for lid in final_ids if lid in cand_prot})
    final_nuc_fa = _write_fasta_dict(tmp_dir / "v72_final.fna", {lid: cand_nuc[lid] for lid in final_ids if lid in cand_nuc})

    post_check: dict[str, int] = {}
    targets = [
        ("val60_oos41", v60_prot_fa, v60_nuc_fa),
        ("l3_50", ROOT / "data/gold_standard/gold_standard_proteins.faa", ROOT / "data/gold_standard/gold_standard_elements.fna"),
        ("l3b_30", ROOT / "data/gold_standard/layer3b_prospective_30_proteins.faa", ROOT / "data/gold_standard/layer3b_prospective_30_elements.fna"),
    ]
    for tag, t_prot, t_nuc in targets:
        lp = len(run_mmseqs_overlap(final_prot_fa, t_prot, f"v72post_{tag}_p", 0.3, is_nuc=False))
        ln = len(run_mmseqs_overlap(final_nuc_fa, t_nuc, f"v72post_{tag}_n", 0.8, is_nuc=True))
        post_check[f"final_vs_{tag}_prot_ge30"] = lp
        post_check[f"final_vs_{tag}_nuc_ge80"] = ln
        assert lp == 0 and ln == 0, f"ZERO-LEAKAGE VIOLATION vs {tag}: prot={lp}, nuc={ln}"

    V72_SFT_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_v72) + "\n", encoding="utf-8")
    V72_DPO_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_v72) + "\n", encoding="utf-8")

    v72_over = sum(1 for ln in v72_lens if ln > 3040)
    v72_lens_sorted = sorted(v72_lens)
    audit = {
        "version": "v7.2_compact_triple_zero_leak",
        "val60_oos_n": len(oos_ids),
        "val60_prot_seqs": len(v60_prot),
        "val60_nuc_seqs": len(v60_nuc),
        "dropped_pool_ids_vs_val60_prot_ge30": len(val60_prot_hits),
        "dropped_pool_ids_vs_val60_nuc_ge80": len(val60_nuc_hits),
        "sft_before_n": len(sft_raw),
        "sft_dropped_val60_overlap": sft_dropped_val60,
        "sft_after_n": len(sft_v72),
        "sft_v7_1_over_3040_count": v71_over,
        "sft_v7_1_over_3040_rate": round(v71_over / max(len(sft_raw), 1), 4),
        "sft_v7_2_over_3040_count": v72_over,
        "sft_v7_2_over_3040_rate": round(v72_over / max(len(sft_v72), 1), 4),
        "sft_v7_2_tok_min": v72_lens_sorted[0] if v72_lens_sorted else 0,
        "sft_v7_2_tok_p50": v72_lens_sorted[len(v72_lens_sorted) // 2] if v72_lens_sorted else 0,
        "sft_v7_2_tok_p95": v72_lens_sorted[int(len(v72_lens_sorted) * 0.95)] if v72_lens_sorted else 0,
        "sft_v7_2_tok_max": v72_lens_sorted[-1] if v72_lens_sorted else 0,
        "dpo_before_n": len(dpo_raw),
        "dpo_dropped_val60_overlap": dpo_dropped_val60,
        "dpo_after_n": len(dpo_v72),
        "dpo_v7_2_over_3072_count": dpo_v72_over,
        "post_zero_leak_assertions": post_check,
        "sft_class_counts": dict(Counter(str(r.get("gt_subtype", "NEGATIVE")).upper() for r in sft_v72)),
    }
    V72_AUDIT_JSON.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[v7.2 DATA AUDIT]", json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    return audit


def _run_v7_2_sft_exec() -> None:
    """独立 CUDA 子进程：v7.2 3-epoch completion_only_loss=True SFT（max_length=3072，近零截断）。"""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    from src.v6_scaling.train_v6_1_hotfix import BASE_MODEL, _format_r1_completion

    rows = [json.loads(l) for l in V72_SFT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    recs, skipped = [], 0
    for r in rows:
        msgs = r["messages"]
        ptxt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        ctxt = _format_r1_completion(msgs[-1]["content"], ptxt.endswith("<think>\n"))
        if len(tok.encode(ptxt + ctxt, add_special_tokens=False)) > 3040:
            skipped += 1
            continue
        recs.append({"prompt": ptxt, "completion": ctxt})
    print(f"[v7.2 SFT] records={len(recs)} skipped_long={skipped}", flush=True)

    ds = Dataset.from_list(recs)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map={"": 0}, dtype=torch.bfloat16, local_files_only=True
    )
    base.config.use_cache = False
    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    cfg = SFTConfig(
        output_dir=V72_SFT_DIR, num_train_epochs=3, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=1.2e-4, warmup_steps=5,
        lr_scheduler_type="cosine", max_length=3072, packing=False, completion_only_loss=True,
        optim="adamw_8bit", bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=5,
        save_strategy="no", report_to="none", seed=42,
    )
    tr = SFTTrainer(model=base, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    tr.train()
    tr.save_model(V72_SFT_DIR)
    tok.save_pretrained(V72_SFT_DIR)
    V72_SFT_LOG.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in tr.state.log_history if "loss" in x) + "\n",
        encoding="utf-8",
    )
    print(f"[v7.2 SFT DONE] saved -> {V72_SFT_DIR}", flush=True)


def _run_v7_2_dpo_exec() -> None:
    """独立 CUDA 子进程：v7.2 精确逐序列前向 SFT-Anchored DPO（max_length=3072, eval=15%）。"""
    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.v6_scaling.train_v6_1_hotfix import BASE_MODEL, _format_r1_completion

    dpo_max_len = 3072
    beta = 0.1
    grad_accum = 8
    lr = 2e-5

    rows = [json.loads(l) for l in V72_DPO_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(V72_SFT_DIR, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    recs, skipped = [], 0
    for r in rows:
        ptxt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        chosen = _format_r1_completion(r["chosen"][0]["content"], ptxt.endswith("<think>\n"))
        rejected = _format_r1_completion(r["rejected"][0]["content"], ptxt.endswith("<think>\n"))
        p_ids = tok.encode(ptxt, add_special_tokens=False)
        c_ids = tok.encode(chosen, add_special_tokens=False) + [tok.eos_token_id]
        r_ids = tok.encode(rejected, add_special_tokens=False) + [tok.eos_token_id]
        if max(len(p_ids) + len(c_ids), len(p_ids) + len(r_ids)) > dpo_max_len:
            skipped += 1
            continue
        recs.append({"p_ids": p_ids, "c_ids": c_ids, "r_ids": r_ids})

    rng = random.Random(42)
    rng.shuffle(recs)
    n_eval = max(2, int(round(len(recs) * 0.15))) if len(recs) >= 10 else 0
    eval_recs = recs[:n_eval]
    train_recs = recs[n_eval:]
    print(f"[v7.2 DPO] train={len(train_recs)} eval={len(eval_recs)} skipped_long={skipped}", flush=True)

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map={"": 0}, dtype=torch.bfloat16, local_files_only=True,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, V72_SFT_DIR, is_trainable=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _seq_completion_logp(m: Any, p_ids: list[int], comp_ids: list[int], requires_grad: bool) -> torch.Tensor:
        full = torch.tensor([p_ids + comp_ids], dtype=torch.long, device="cuda")
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        with ctx:
            logits = m(input_ids=full).logits[0, len(p_ids) - 1 : -1, :]
            target = full[0, len(p_ids) :]
            chunk = 256
            total_lp = torch.zeros((), device="cuda", dtype=torch.float32)
            for st in range(0, len(comp_ids), chunk):
                ed = min(st + chunk, len(comp_ids))
                lp = F.log_softmax(logits[st:ed].float(), dim=-1)
                total_lp = total_lp + lp.gather(-1, target[st:ed].unsqueeze(-1)).squeeze(-1).sum()
            return total_lp

    model.eval()
    for rec in train_recs + eval_recs:
        rec["ref_c"] = float(_seq_completion_logp(model, rec["p_ids"], rec["c_ids"], requires_grad=False).item())
        rec["ref_r"] = float(_seq_completion_logp(model, rec["p_ids"], rec["r_ids"], requires_grad=False).item())
    torch.cuda.empty_cache()

    def _eval_split(split_recs: list[dict[str, Any]]) -> dict[str, float]:
        if not split_recs:
            return {}
        model.eval()
        losses, margins, accs = [], [], []
        for rec in split_recs:
            pi_c = _seq_completion_logp(model, rec["p_ids"], rec["c_ids"], requires_grad=False).item()
            pi_r = _seq_completion_logp(model, rec["p_ids"], rec["r_ids"], requires_grad=False).item()
            margin = beta * ((pi_c - rec["ref_c"]) - (pi_r - rec["ref_r"]))
            losses.append(-F.logsigmoid(torch.tensor(margin)).item())
            margins.append(margin)
            accs.append(1.0 if margin > 0 else 0.0)
        return {
            "eval_loss": round(float(sum(losses) / len(losses)), 4),
            "eval_reward_margin": round(float(sum(margins) / len(margins)), 4),
            "eval_reward_accuracy": round(float(sum(accs) / len(accs)), 4),
        }

    pre_eval = _eval_split(eval_recs)
    print("[v7.2 DPO Pre-Eval]", json.dumps(pre_eval, ensure_ascii=False), flush=True)

    opt = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    opt.zero_grad()
    log_hist: list[dict[str, Any]] = []
    rl, rm, ra, sn = 0.0, 0.0, 0.0, 0
    for idx, rec in enumerate(train_recs, 1):
        pi_c = _seq_completion_logp(model, rec["p_ids"], rec["c_ids"], requires_grad=True)
        pi_r = _seq_completion_logp(model, rec["p_ids"], rec["r_ids"], requires_grad=True)
        margin = beta * ((pi_c - rec["ref_c"]) - (pi_r - rec["ref_r"]))
        loss = -F.logsigmoid(margin) / grad_accum
        loss.backward()
        rl += float((-F.logsigmoid(margin)).item())
        rm += float(margin.item())
        ra += 1.0 if float(margin.item()) > 0 else 0.0
        sn += 1
        if idx % grad_accum == 0 or idx == len(train_recs):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            entry = {"step": len(log_hist) + 1, "loss": round(rl / sn, 4), "margin": round(rm / sn, 4), "acc": round(ra / sn, 4)}
            log_hist.append(entry)
            print(f"  [v7.2 DPO step {entry['step']}] {entry}", flush=True)
            rl, rm, ra, sn = 0.0, 0.0, 0.0, 0

    post_eval = _eval_split(eval_recs)
    print("[v7.2 DPO Post-Eval]", json.dumps(post_eval, ensure_ascii=False), flush=True)

    Path(V72_DPO_DIR).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(V72_DPO_DIR)
    tok.save_pretrained(V72_DPO_DIR)
    rep = {
        "version": "v7.2_dpo",
        "n_train": len(train_recs),
        "n_eval": len(eval_recs),
        "skipped_long": skipped,
        "max_length": dpo_max_len,
        "beta": beta,
        "pre_eval_metrics": pre_eval,
        "eval_metrics": post_eval,
        "log_history": log_hist,
    }
    V72_TRAIN_SUM.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[v7.2 DPO DONE] saved ->", V72_DPO_DIR, flush=True)


def run_v7_2_train_isolated() -> None:
    subprocess.run([sys.executable, __file__, "--stage", "_exec_sft"], cwd=str(ROOT), check=True)
    dpo_rows = [ln for ln in V72_DPO_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(dpo_rows) < 6:
        if Path(V72_DPO_DIR).exists():
            shutil.rmtree(V72_DPO_DIR)
        shutil.copytree(V72_SFT_DIR, V72_DPO_DIR)
        return
    subprocess.run([sys.executable, __file__, "--stage", "_exec_dpo"], cwd=str(ROOT), check=True)


def _infer_single_locus_v7_2(
    runner: Local7BV6Runner,
    locus_id: str,
    contig_id: str,
    seq: str,
    input_fasta: str,
    profiles: list[dict[str, Any]],
    models: dict[str, Any],
) -> dict[str, Any]:
    """使用 v7.2 紧凑提示词 + P2-1a 约束解码器执行单基因座推理（最多 2 轮自修复）。"""
    packet, cand_lookup = build_counterfactual_packet(locus_id, contig_id, len(seq), profiles)
    user_msg = build_compact_user_msg_v7_2(packet)
    msgs = [
        {"role": "system", "content": COMPACT_SYSTEM_PROMPT_V7_2},
        {"role": "user", "content": user_msg},
    ]
    t0 = time.perf_counter()
    attempts = []
    last_o_idx = 0
    for att in range(2):
        raw_txt = runner.generate(msgs, max_new_tokens=900, use_constrained_decoding=True, max_think_tokens=280)
        parsed = extract_strict_json(raw_txt)
        o_idx, _, ver, _ = materialize_counterfactual_action(
            seq=seq, contig_id=contig_id, input_fasta=input_fasta,
            profiles=profiles, cand_lookup=cand_lookup, parsed=parsed,
            raw_output=raw_txt, cnn2d=models["cnn2d"], device=models["device"],
        )
        last_o_idx = o_idx
        attempts.append({"attempt": att, "raw_output": raw_txt, "verification": ver})
        if ver.get("passed"):
            break
        msgs.append({"role": "assistant", "content": raw_txt})
        msgs.append({
            "role": "user",
            "content": (
                f"[VERIFIER_OR_GUARDRAIL_FAILED] error_codes={ver.get('error_codes')} "
                f"hints={ver.get('repair_hints')}。请修正后重新输出完整 JSON。"
            ),
        })
    fin_ver = attempts[-1]["verification"]
    return {
        "locus_id": locus_id,
        "brain_used": "v7_2_local_7b_constrained",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_attempts": len(attempts),
        "orf_idx_used": last_o_idx,
        "final_verification": fin_ver,
        "attempts": attempts,
    }


def eval_v7_2_benchmarks(calib_path: Path = DEFAULT_CALIBRATION_PATH) -> dict[str, Any]:
    """在 Dev / Diagnostic Layer 3 (50) & Layer 3b (30) 上评测 v7.2 Local 7B 并对照 v7.1。"""
    V72_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    models = load_v6_models()
    emp_tables = json.loads((ROOT / "models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    fusion = build_v7_1_fusion(emp_tables=emp_tables, calib_path=calib_path)
    runner = Local7BV6Runner(V72_DPO_DIR, default_max_new_tokens=900)

    out_summary: dict[str, Any] = {
        "version": "v7.2_local_7b_compact_constrained",
        "eval_split_status": "Dev / Diagnostic",
        "adapter": V72_DPO_DIR,
        "datasets": {},
    }

    for tag, tsv_p, fa_p in [
        ("layer3_50", ROOT / "data/gold_standard/gold_standard_50.tsv", ROOT / "data/gold_standard/gold_standard_50.fa"),
        ("layer3b_30", ROOT / "data/gold_standard/layer3b_prospective_30.tsv", ROOT / "data/gold_standard/layer3b_prospective_30.fa"),
    ]:
        df = pd.read_csv(tsv_p, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence(tag, tsv_p, fa_p, models)
        prof_p = ROOT / "results/v7_1_eval" / f"v7_1_profiles_{tag}.json"
        if prof_p.exists():
            profiles_map = json.loads(prof_p.read_text(encoding="utf-8"))
        else:
            profiles_map = {
                str(r["locus_id"]): build_v7_1_multi_orf_profiles(
                    ev[str(r["locus_id"])], seqs[ev[str(r["locus_id"])]["contig_id"]],
                    models["cnn1d"], models["cnn2d"], models["ppo"], fusion, models["device"], max_orfs=3,
                )
                for _, r in df.iterrows()
            }

        recs = []
        for _, row in df.iterrows():
            lid = str(row["locus_id"])
            it = ev[lid]
            cid = it["contig_id"]
            rec = _infer_single_locus_v7_2(
                runner=runner, locus_id=lid, contig_id=cid, seq=seqs[cid],
                input_fasta=it["input_fasta"], profiles=profiles_map[lid], models=models,
            )
            rec["dataset"] = tag
            recs.append(rec)

        (V72_EVAL_DIR / f"v7_2_local_7b_{tag}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
        )
        m = compute_v5_metrics(df, recs)
        m["schema_error_counts"] = count_schema_errors(recs)
        out_summary["datasets"][tag] = {
            "v7_2_local_7b": {k: v for k, v in m.items() if k != "per_locus_positive_boundary"}
        }

    runner.close()

    # A/B 门控对比冻结 v7.1
    v71_pb = json.loads((ROOT / "results/v7_1_eval/v7_1_phase_b_summary.json").read_text(encoding="utf-8"))
    l3_71 = v71_pb["datasets"]["layer3_50"]["v7_1_local_7b"]
    l3b_71 = v71_pb["datasets"]["layer3b_30"]["v7_1_local_7b"]
    l3_72 = out_summary["datasets"]["layer3_50"]["v7_2_local_7b"]
    l3b_72 = out_summary["datasets"]["layer3b_30"]["v7_2_local_7b"]
    out_summary["ab_comparison_vs_v7_1"] = {
        "l3_macro_f1_delta": round(l3_72["macro_f1_3class"] - l3_71["macro_f1_3class"], 4),
        "l3_mean_iou_delta": round(l3_72["mean_iou"] - l3_71["mean_iou"], 4),
        "l3b_macro_f1_delta": round(l3b_72["macro_f1_3class"] - l3b_71["macro_f1_3class"], 4),
        "l3b_mean_iou_delta": round(l3b_72["mean_iou"] - l3b_71["mean_iou"], 4),
        "mean_f1_v7_1": round((l3_71["macro_f1_3class"] + l3b_71["macro_f1_3class"]) / 2.0, 4),
        "mean_f1_v7_2": round((l3_72["macro_f1_3class"] + l3b_72["macro_f1_3class"]) / 2.0, 4),
        "mean_iou_v7_1": round((l3_71["mean_iou"] + l3b_71["mean_iou"]) / 2.0, 4),
        "mean_iou_v7_2": round((l3_72["mean_iou"] + l3b_72["mean_iou"]) / 2.0, 4),
        "zero_hallucination_preserved": (
            l3_72["conditional_numeric_hallucination_rate"] == 0.0
            and l3b_72["conditional_numeric_hallucination_rate"] == 0.0
        ),
    }

    out_p = V72_EVAL_DIR / "v7_2_benchmark_summary.json"
    out_p.write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[v7.2 BENCHMARKS]", json.dumps(out_summary["ab_comparison_vs_v7_1"], ensure_ascii=False, indent=2), flush=True)
    return out_summary


def _compute_val60_metrics(gt_rows: list[dict[str, Any]], pred_recs: list[dict[str, Any]], n_boot: int = 5000) -> dict[str, Any]:
    """计算 val_60 严格 OOS (n=41) 完整指标（含 95% Bootstrap CI、极性准确率与零幻觉统计）。"""
    pred_map = {str(r["locus_id"]): r for r in pred_recs}
    y_true, y_pred = [], []
    pol_ok, pol_tot = 0, 0
    valid_json_n, pass_n, hall_n, pos_valid_n = 0, 0, 0, 0
    latencies: list[float] = []

    for g in gt_rows:
        lid = str(g["locus_id"])
        gt_cls = str(g["gt_subtype"]).upper()
        gt_side = str(g.get("gt_side") or "").upper()
        rec = pred_map[lid]
        ver = rec["final_verification"]
        parsed = ver.get("parsed") or ver.get("parsed_json") or {}
        route = str(parsed.get("assigned_route") or "NEGATIVE").upper()
        if route not in ("IS110", "IS1111", "NEGATIVE"):
            route = "NEGATIVE"
        y_true.append(gt_cls)
        y_pred.append(route)
        is_valid_json = bool(ver.get("valid_json", parsed != {}))
        if is_valid_json:
            valid_json_n += 1
        if ver.get("passed"):
            pass_n += 1
        if parsed.get("is_valid_is") is True and is_valid_json:
            pos_valid_n += 1
            if ver.get("numeric_hallucination"):
                hall_n += 1
        if gt_cls in ("IS110", "IS1111") and gt_side in ("LE", "RE"):
            pol_tot += 1
            if str(parsed.get("ncr_side") or "").upper() == gt_side:
                pol_ok += 1
        latencies.append(float(rec.get("elapsed_sec", 0.0)))

    macro, per_cls, fpr = _macro_f1_3class(y_true, y_pred)
    rng = np.random.default_rng(42)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        mf, _, _ = _macro_f1_3class([y_true[i] for i in idx], [y_pred[i] for i in idx])
        boots.append(mf)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    return {
        "n": n,
        "macro_f1_3class": round(macro, 4),
        "macro_f1_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "per_class_f1": {k: round(v, 4) for k, v in per_cls.items()},
        "hard_neg_fpr": round(fpr, 4),
        "polarity_acc": round(pol_ok / max(pol_tot, 1), 4),
        "valid_json_rate": round(valid_json_n / max(n, 1), 4),
        "verifier_pass_rate": round(pass_n / max(n, 1), 4),
        "conditional_numeric_hallucination_rate": round(hall_n / max(pos_valid_n, 1), 4),
        "mean_latency_sec": round(float(np.mean(latencies)), 3),
        "note_boundary": "val_60 lacks single-base RNA ground-truth coordinates; IoU is N/A.",
    }


def eval_p2_2_val60_oos(calib_path: Path = DEFAULT_CALIBRATION_PATH) -> dict[str, Any]:
    """P2-2：在 val_60 严格 OOS (n=41) 上补齐 v7.1 NoLLM / v7.2 Local 7B / v7.1 Full CF-BoN3 三层帕累托对照。"""
    V72_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    val60_oos_items, _, oos_meta = load_layer2_calibration_sets(exclude_cnn2d_train=True)
    val_recs = load_val60_records_with_seq()
    rec_by_id = {str(r["locus_id"]): r for r in val_recs}

    models = load_v6_models()
    emp_tables = json.loads((ROOT / "models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    fusion = build_v7_1_fusion(emp_tables=emp_tables, calib_path=calib_path)

    # 1. 构建/缓存 val_60 OOS (41) 的多拷贝特征包
    prof_cache_p = V72_EVAL_DIR / "val60_oos41_profiles.json"
    gt_rows: list[dict[str, Any]] = []
    profiles_map: dict[str, list[dict[str, Any]]] = json.loads(prof_cache_p.read_text(encoding="utf-8")) if prof_cache_p.exists() else {}

    val60_fa_dir = V72_EVAL_DIR / "val60_loci_fa"
    val60_fa_dir.mkdir(parents=True, exist_ok=True)
    for lid, gt_cls, item in val60_oos_items:
        rec = rec_by_id[lid]
        cid = str(item.get("contig_id") or rec.get("contig_id") or lid)
        fa_p = Path(str(item.get("input_fasta") or ""))
        if not fa_p.exists():
            fa_p = val60_fa_dir / f"{lid}.fa"
            if not fa_p.exists():
                fa_p.write_text(f">{cid}\n{rec['seq']}\n", encoding="utf-8")
        gt_side = str(rec.get("gt_side") or ("LE" if gt_cls == "IS110" else ("RE" if gt_cls == "IS1111" else ""))).upper()
        gt_rows.append({"locus_id": lid, "gt_subtype": gt_cls, "gt_side": gt_side, "seq": rec["seq"], "input_fasta": str(fa_p), "contig_id": cid})
        if lid not in profiles_map:
            profiles_map[lid] = build_v7_1_multi_orf_profiles(
                item, rec["seq"], models["cnn1d"], models["cnn2d"], models["ppo"], fusion, models["device"], max_orfs=3
            )
    prof_cache_p.write_text(json.dumps(profiles_map, ensure_ascii=False), encoding="utf-8")

    # 2. Tier 1: v7.1 NoLLM
    nollm_recs = [
        run_v7_1_locus(
            locus_id=g["locus_id"], contig_id=g["contig_id"], seq=g["seq"], input_fasta=g["input_fasta"],
            profiles=profiles_map[g["locus_id"]], cnn2d=models["cnn2d"], device=models["device"],
            client=None, cloud_mode="none", n_bon=1,
        )
        for g in gt_rows
    ]
    (V72_EVAL_DIR / "val60_oos41_nollm.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in nollm_recs) + "\n", encoding="utf-8")

    # 3. Tier 2: v7.2 Local 7B (绝对零泄露 0/0/0 vs val_60 + P2-1a 约束解码)
    loc_p = V72_EVAL_DIR / "val60_oos41_v7_2_local_7b.jsonl"
    done_loc = load_done_ids(loc_p)
    if len(done_loc) < len(gt_rows):
        runner = Local7BV6Runner(V72_DPO_DIR, default_max_new_tokens=900)
        for g in gt_rows:
            if g["locus_id"] in done_loc:
                continue
            r = _infer_single_locus_v7_2(
                runner=runner, locus_id=g["locus_id"], contig_id=g["contig_id"], seq=g["seq"],
                input_fasta=g["input_fasta"], profiles=profiles_map[g["locus_id"]], models=models,
            )
            append_jsonl(loc_p, r)
        runner.close()
    loc_recs = [json.loads(l) for l in loc_p.read_text(encoding="utf-8").splitlines() if l.strip()]

    # 4. Tier 3: v7.1 Full CF-BoN3 (云端天花板，增量断点续传)
    cld_p = V72_EVAL_DIR / "val60_oos41_full_cf_bon3.jsonl"
    done_cld = load_done_ids(cld_p)
    if len(done_cld) < len(gt_rows):
        client = SafeDeepSeekClient(min_interval=0.5, timeout=90.0, max_retries=6)
        for g in gt_rows:
            if g["locus_id"] in done_cld:
                continue
            r = run_v7_1_locus(
                locus_id=g["locus_id"], contig_id=g["contig_id"], seq=g["seq"], input_fasta=g["input_fasta"],
                profiles=profiles_map[g["locus_id"]], cnn2d=models["cnn2d"], device=models["device"],
                client=client, cloud_mode="all", n_bon=3,
            )
            append_jsonl(cld_p, r)
    cld_recs = [json.loads(l) for l in cld_p.read_text(encoding="utf-8").splitlines() if l.strip()]

    summary = {
        "version": "v7.2_p2_2_val60_strict_oos_full_pareto",
        "eval_split_status": "Strict OOS (Zero-Peeking, 0/0/0 MMseqs2 vs v7.2 distill pool)",
        "oos_meta": oos_meta,
        "systems": {
            "v7_1_nollm": _compute_val60_metrics(gt_rows, nollm_recs),
            "v7_2_local_7b": _compute_val60_metrics(gt_rows, loc_recs),
            "v7_1_full_cf_bon3": _compute_val60_metrics(gt_rows, cld_recs),
        },
    }
    out_p = V72_EVAL_DIR / "val60_oos_full_pareto.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[P2-2 val_60 OOS FULL PARETO]", json.dumps(summary["systems"], ensure_ascii=False, indent=2), flush=True)
    return summary


def _interval_iou(a: tuple[int, int] | None, b: tuple[int, int] | None) -> float:
    if not a or not b:
        return 0.0
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def eval_v7_2_phase3_342() -> dict[str, Any]:
    """复用缓存 phase3_profiles_cache.jsonl，在 342 条严格未见野生位点上运行 v7.2 Local 7B（支持断点续传）。"""
    from Bio import SeqIO

    V72_P3_DIR.mkdir(parents=True, exist_ok=True)
    models = load_v6_models()

    # 读取 342 条严格未见位点列表、原始序列与缓存特征
    s1_rows = [json.loads(l) for l in (ROOT / "results/v7_1_phase3/phase3_stage1_nollm.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    unseen_rows = [r for r in s1_rows if r.get("is_strict_unseen")]
    unseen_ids = [str(r["locus_id"]) for r in unseen_rows]
    s1_by_id = {str(r["locus_id"]): r for r in unseen_rows}

    seqs_raw = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(ROOT / "data/layer2/l2_candidates_raw.fna"), "fasta")}
    locus_fa_dir = ROOT / "results/v7_1_phase3/locus_fa"
    if not locus_fa_dir.exists():
        locus_fa_dir = V72_P3_DIR / "locus_fa"
        locus_fa_dir.mkdir(parents=True, exist_ok=True)

    prof_cache: dict[str, list[dict[str, Any]]] = {}
    for ln in (ROOT / "results/v7_1_phase3/phase3_profiles_cache.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        o = json.loads(ln)
        lid = str(o["locus_id"])
        if lid in s1_by_id:
            prof_cache[lid] = o["profiles"]

    out_jsonl = V72_P3_DIR / "phase3_stage2_local7b_v7_2.jsonl"
    done_ids = load_done_ids(out_jsonl)
    print(f"[v7.2 Phase 3] strict_unseen={len(unseen_ids)}, cached_profiles={len(prof_cache)}, already_done={len(done_ids)}", flush=True)

    if len(done_ids) < len(unseen_ids):
        runner = Local7BV6Runner(V72_DPO_DIR, default_max_new_tokens=900)
        for idx, lid in enumerate(unseen_ids, 1):
            if lid in done_ids or lid not in prof_cache or lid not in seqs_raw:
                continue
            seq = seqs_raw[lid]
            fa_p = locus_fa_dir / f"{lid}.fa"
            if not fa_p.exists():
                fa_p.write_text(f">{lid}\n{seq}\n", encoding="utf-8")
            rec = _infer_single_locus_v7_2(
                runner=runner, locus_id=lid, contig_id=lid, seq=seq,
                input_fasta=str(fa_p), profiles=prof_cache[lid], models=models,
            )
            fin_ver = rec["final_verification"]
            parsed = fin_ver.get("parsed") or {}
            compact_out = {
                "locus_id": lid,
                "is_strict_unseen": True,
                "brain_used": "v7_2_local_7b_constrained",
                "elapsed_sec": rec["elapsed_sec"],
                "n_attempts": rec["n_attempts"],
                "orf_idx_used": rec["orf_idx_used"],
                "assigned_route": parsed.get("assigned_route"),
                "is_valid_is": parsed.get("is_valid_is"),
                "ncr_side": parsed.get("ncr_side"),
                "rna_start": parsed.get("rna_start"),
                "rna_end": parsed.get("rna_end"),
                "verifier_passed": bool(fin_ver.get("passed")),
                "valid_json": bool(fin_ver.get("valid_json", parsed != {})),
                "numeric_hallucination": bool(fin_ver.get("numeric_hallucination")),
                "error_codes": fin_ver.get("error_codes") or [],
            }
            append_jsonl(out_jsonl, compact_out)
            if idx % 20 == 0 or idx == len(unseen_ids):
                print(f"  [v7.2 Phase 3] progress {idx}/{len(unseen_ids)} ({lid}, {rec['elapsed_sec']}s, ok={compact_out['verifier_passed']})", flush=True)
        runner.close()

    # 汇总 342 条与 Top 25 共识
    recs = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    r_by_id = {str(r["locus_id"]): r for r in recs}
    n = len(recs)
    valid_json_n = sum(1 for r in recs if r.get("valid_json"))
    pass_n = sum(1 for r in recs if r.get("verifier_passed"))
    pos_valid = [r for r in recs if r.get("valid_json") and r.get("is_valid_is") is True]
    hall_n = sum(1 for r in pos_valid if r.get("numeric_hallucination"))
    route_counts = Counter(str(r.get("assigned_route")) for r in recs)
    drift_n = sum(cnt for rt, cnt in route_counts.items() if rt not in ("IS110", "IS1111", "NEGATIVE"))

    def _get_iv(rec_obj: dict[str, Any]) -> tuple[int, int] | None:
        if rec_obj.get("rna_start") is not None and rec_obj.get("rna_end") is not None:
            return (int(rec_obj["rna_start"]), int(rec_obj["rna_end"]))
        s3 = rec_obj.get("s3_summary") or {}
        if s3.get("rna_start") is not None and s3.get("rna_end") is not None:
            return (int(s3["rna_start"]), int(s3["rna_end"]))
        parsed = (rec_obj.get("final_verification") or {}).get("parsed") or {}
        if parsed.get("rna_start") is not None and parsed.get("rna_end") is not None:
            return (int(parsed["rna_start"]), int(parsed["rna_end"]))
        return None

    # Top 25 对比（复用冻结的 Cloud Top 25 与 NoLLM）
    top25_cld = [json.loads(l) for l in (ROOT / "results/v7_1_phase3/phase3_stage2_top25_cloud.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    agree_3, agree_7b_cld = 0, 0
    ious_7b_cld, ious_nl_7b = [], []
    for c_rec in top25_cld:
        lid = str(c_rec["locus_id"])
        nl = s1_by_id[lid]
        l7 = r_by_id.get(lid)
        if not l7:
            continue
        c_rt = str(c_rec.get("assigned_route") or "")
        n_rt = str(nl.get("assigned_route") or "")
        l_rt = str(l7.get("assigned_route") or "")
        if c_rt == n_rt == l_rt:
            agree_3 += 1
        if l_rt == c_rt:
            agree_7b_cld += 1
        ious_7b_cld.append(_interval_iou(_get_iv(l7), _get_iv(c_rec)))
        ious_nl_7b.append(_interval_iou(_get_iv(nl), _get_iv(l7)))

    summary = {
        "version": "v7.2_phase3_strict_unseen_342",
        "n_evaluated": n,
        "valid_json_rate": round(valid_json_n / max(n, 1), 4),
        "verifier_pass_rate": round(pass_n / max(n, 1), 4),
        "conditional_numeric_hallucination_rate": round(hall_n / max(len(pos_valid), 1), 4),
        "route_drift_count": drift_n,
        "route_distribution": dict(route_counts),
        "mean_latency_sec": round(float(np.mean([r["elapsed_sec"] for r in recs])), 3) if recs else 0.0,
        "top25_consensus": {
            "n_top25": len(ious_7b_cld),
            "three_model_subtype_agreement": round(agree_3 / max(len(ious_7b_cld), 1), 4),
            "local7b_vs_cloud_subtype_agreement": round(agree_7b_cld / max(len(ious_7b_cld), 1), 4),
            "local7b_vs_cloud_mean_iou": round(float(np.mean(ious_7b_cld)), 4) if ious_7b_cld else 0.0,
            "nollm_vs_local7b_mean_iou": round(float(np.mean(ious_nl_7b)), 4) if ious_nl_7b else 0.0,
        },
    }
    out_sum = V72_P3_DIR / "phase3_v7_2_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[v7.2 PHASE 3 SUMMARY]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v7.2 隔离升级编排脚本")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["build_data", "train", "_exec_sft", "_exec_dpo", "eval_benchmarks", "eval_val60_oos", "eval_phase3_342", "all"],
    )
    args = parser.parse_args()

    if args.stage == "build_data":
        build_v7_2_zero_leak_compact_data()
    elif args.stage == "train":
        run_v7_2_train_isolated()
    elif args.stage == "_exec_sft":
        _run_v7_2_sft_exec()
    elif args.stage == "_exec_dpo":
        _run_v7_2_dpo_exec()
    elif args.stage == "eval_benchmarks":
        eval_v7_2_benchmarks()
    elif args.stage == "eval_val60_oos":
        eval_p2_2_val60_oos()
    elif args.stage == "eval_phase3_342":
        eval_v7_2_phase3_342()
    elif args.stage == "all":
        build_v7_2_zero_leak_compact_data()
        run_v7_2_train_isolated()
        eval_v7_2_benchmarks()
        eval_p2_2_val60_oos()
        eval_v7_2_phase3_342()


if __name__ == "__main__":
    main()
