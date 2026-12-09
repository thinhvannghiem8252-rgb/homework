"""
IS-RNA-Scout v6.1 靶向热修训练脚本（0 新增 RFT 蒸馏 API 调用，16 GiB VRAM 安全分进程执行）：
- --stage sft: 复用 data/v6_rft_sft.jsonl（213 条温和均衡集），基于纯净 4-bit 底座执行
  3 epochs + completion_only_loss=True（严格 prompt/completion 分离，100% 梯度聚焦助手输出，
  彻底消除复读 top2_orfs/step1_protein 并压住 R1 原生长 CoT 习惯），保存至 models/deepseek_r1_7b_v6_1_rft_sft；
- --stage dpo: 在独立干净 CUDA 进程中加载 models/deepseek_r1_7b_v6_1_rft_sft，复用 41 对 1:1 混合偏好集
  data/v6_rft_dpo.jsonl 执行温和版 SFT-Anchored DPO（lr=5e-6, beta=0.2, loss_weights=[1.0, 0.5]），
  保存至 models/deepseek_r1_7b_v6_1_rft_dpo。
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"
SFT_OUT = "models/deepseek_r1_7b_v6_1_rft_sft"
DPO_OUT = "models/deepseek_r1_7b_v6_1_rft_dpo"


def _format_r1_completion(asst_text: str, prompt_ends_with_think: bool) -> str:
    """对齐 DeepSeek-R1 聊天模板（add_generation_prompt=True 末尾自带 <think>\\n）。"""
    s = asst_text.strip()
    if prompt_ends_with_think:
        if s.startswith("<think>"):
            s = s[len("<think>") :].lstrip("\n")
        elif "</think>" not in s:
            s = f"综合工具证据完成裁决。\n</think>\n{s}"
    return s


def run_v6_1_sft(sft_jsonl: Path, epochs: int = 3) -> dict[str, Any]:
    """3-epoch completion_only_loss=True 靶向 SFT，100% 梯度聚焦助手输出。"""
    t0 = time.perf_counter()
    raw_rows = [json.loads(l) for l in sft_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(42)

    # 严格沿用 v6.0 213 条温和类别均衡配比（IS110 69 : IS1111 69 : NEG 75）
    pos_110_direct = [r for r in raw_rows if r.get("gt_subtype") == "IS110" and not r.get("is_repair_turn")]
    pos_110_rep = [r for r in raw_rows if r.get("gt_subtype") == "IS110" and r.get("is_repair_turn")]
    pos_1111 = [r for r in raw_rows if r.get("gt_subtype") == "IS1111"]
    neg_rows = [r for r in raw_rows if r.get("gt_subtype") == "NEGATIVE"]
    rng.shuffle(neg_rows)
    neg_sel = neg_rows[: min(len(neg_rows), max(75, len(pos_1111)))]
    extra_110 = pos_110_direct[: max(0, len(pos_1111) - (len(pos_110_direct) + len(pos_110_rep)))]
    balanced_rows = pos_110_direct + extra_110 + pos_110_rep + pos_1111 + neg_sel
    rng.shuffle(balanced_rows)
    print(
        f"[v6.1 SFT Balance] raw={len(raw_rows)} -> balanced={len(balanced_rows)} "
        f"(IS110={len(pos_110_direct)+len(extra_110)+len(pos_110_rep)}, IS1111={len(pos_1111)}, NEG={len(neg_sel)})"
    )

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    # 严格构建 prompt + completion 双列（v7.0 同时兼容单轮与多轮自修复轨迹：messages[:-1] 作为 prompt，messages[-1] 作为 completion）
    records = []
    skipped_long = 0
    comp_lens = []
    for r in balanced_rows:
        msgs = r["messages"]
        if len(msgs) < 3 or msgs[-1].get("role") != "assistant":
            continue
        prompt_txt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        comp_txt = _format_r1_completion(msgs[-1]["content"], prompt_txt.endswith("<think>\n"))
        full_len = len(tok.encode(prompt_txt + comp_txt, add_special_tokens=False))
        if full_len > 3040:
            skipped_long += 1
            continue
        comp_lens.append(len(tok.encode(comp_txt, add_special_tokens=False)))
        records.append({"prompt": prompt_txt, "completion": comp_txt})

    print(
        f"[v6.1 SFT Dataset] n={len(records)} (skipped_long={skipped_long}), "
        f"completion_tokens min/med/max={min(comp_lens)}/{sorted(comp_lens)[len(comp_lens)//2]}/{max(comp_lens)}"
    )
    ds = Dataset.from_list(records)

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map={"": 0},
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    base.config.use_cache = False

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    cfg = SFTConfig(
        output_dir=SFT_OUT,
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1.5e-4,
        warmup_steps=5,
        lr_scheduler_type="cosine",
        max_length=3072,
        packing=False,
        completion_only_loss=True,
        optim="adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=base,
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    trainer.train()
    trainer.save_model(SFT_OUT)
    tok.save_pretrained(SFT_OUT)

    logs = [x for x in trainer.state.log_history if "loss" in x]
    Path("logs/v6_1_rft_sft_metrics.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in logs) + "\n", encoding="utf-8"
    )
    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "n_samples": len(records),
        "epochs": epochs,
        "completion_only_loss": True,
        "elapsed_sec": elapsed,
        "first_loss": logs[0].get("loss") if logs else None,
        "last_loss": logs[-1].get("loss") if logs else None,
        "last_token_acc": logs[-1].get("mean_token_accuracy") if logs else None,
    }
    print(f"[v6.1 SFT DONE] Saved -> {SFT_OUT} in {elapsed}s | {json.dumps(summary, ensure_ascii=False)}")
    del trainer, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def run_v6_1_dpo(dpo_jsonl: Path, max_length: int = 3072, eval_ratio: float = 0.15) -> dict[str, Any]:
    """在独立干净 CUDA 进程中加载 SFT 权重，跑温和版 SFT-Anchored DPO（v7.0 修复 max_length=3072 防截断并增加验证集监控）。"""
    t0 = time.perf_counter()
    rows = [json.loads(l) for l in dpo_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(42)
    rng.shuffle(rows)
    if len(rows) >= 20 and eval_ratio > 0:
        n_val = max(2, int(round(len(rows) * eval_ratio)))
        val_rows, tr_rows = rows[:n_val], rows[n_val:]
        ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in tr_rows])
        eval_ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in val_rows])
    else:
        ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows])
        eval_ds = None

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map={"": 0}, dtype=torch.bfloat16, local_files_only=True
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, SFT_OUT, is_trainable=True)

    cfg = DPOConfig(
        output_dir=DPO_OUT,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5e-6,
        beta=0.2,
        loss_type=["sigmoid", "sft"],
        loss_weights=[1.0, 0.5],
        max_length=int(max_length),
        precompute_ref_log_probs=True,
        precompute_ref_batch_size=1,
        optim="adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        eval_strategy="epoch" if eval_ds is not None else "no",
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = DPOTrainer(model=model, args=cfg, processing_class=tok, train_dataset=ds, eval_dataset=eval_ds)
    trainer.train()
    trainer.save_model(DPO_OUT)
    tok.save_pretrained(DPO_OUT)

    logs = [x for x in trainer.state.log_history if "loss" in x]
    Path("logs/v6_1_rft_dpo_metrics.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in logs) + "\n", encoding="utf-8"
    )
    sft_logs = [
        json.loads(l) for l in Path("logs/v6_1_rft_sft_metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    elapsed = round(time.perf_counter() - t0, 1)
    report = {
        "version": "v6.1_completion_only_sft_dpo",
        "base_model": BASE_MODEL,
        "sft_adapter": SFT_OUT,
        "final_adapter": DPO_OUT,
        "sft_last_log": sft_logs[-1] if sft_logs else {},
        "dpo_n_pairs": len(rows),
        "dpo_elapsed_sec": elapsed,
        "dpo_last_log": logs[-1] if logs else {},
    }
    Path("logs/v6_1_training_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v6.1 DPO DONE] Saved -> {DPO_OUT} in {elapsed}s")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v6.1 Hotfix Training (completion_only_loss SFT + Gentle DPO)")
    parser.add_argument("--stage", choices=["sft", "dpo"], required=True)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    if args.stage == "sft":
        run_v6_1_sft(Path("data/v6_rft_sft.jsonl"), epochs=args.epochs)
    else:
        run_v6_1_dpo(Path("data/v6_rft_dpo.jsonl"))


if __name__ == "__main__":
    main()
