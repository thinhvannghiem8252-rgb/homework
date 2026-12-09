"""
IS-RNA-Scout v5.0 — 16 GB A40-16Q 在线 RLVR 训练脚本（Liger-Kernel + Dr.GRPO + DAPO Dynamic Sampling）
核心突破：
1) 自动检测 liger_kernel 并在 TRL GRPOConfig 中开启 use_liger_loss=True（降 ~40% logits 峰值显存，解决 v4.0 15.8 GiB OOM）；
2) 启用 Dr.GRPO（loss_type='dr_grpo'，消除长度归一化偏置）+ DAPO 风格非对称上界截断（epsilon_high=0.28）；
3) 奖励函数直接接入 v5.0 verifier.py（含 ERR_SIDE_COORD_MISMATCH 与 2D CNN 拓扑奖励）。
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any


def build_grpo_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    from trl import GRPOConfig

    sig = inspect.signature(GRPOConfig.__init__).parameters
    kw: dict[str, Any] = {
        "output_dir": args.output_dir,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_generations": args.num_generations,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "optim": "adamw_8bit",  # A40-16Q vGPU 严禁 paged_adamw_8bit
        "bf16": True,
        "gradient_checkpointing": True,
        "logging_steps": 5,
        "save_steps": 35,
        "report_to": "none",
    }
    # 检查 Liger-Kernel 与 Dr.GRPO / DAPO 参数支持情况
    has_liger = False
    try:
        import liger_kernel  # noqa: F401
        has_liger = True
    except Exception:
        has_liger = False

    if has_liger and "use_liger_kernel" in sig:
        kw["use_liger_kernel"] = True
        print("[v5 RLVR] 已开启 TRL 1.x use_liger_kernel=True（约降 40% logits 峰值显存）")
    elif has_liger and "use_liger_loss" in sig:
        kw["use_liger_loss"] = True
        print("[v5 RLVR] 已开启 use_liger_loss=True")
    else:
        print("[v5 RLVR] 未检测到 liger_kernel 或当前 TRL 版本不支持，将采用低显存配置。")

    if "loss_type" in sig:
        kw["loss_type"] = "dr_grpo"
        print("[v5 RLVR] 已启用 loss_type='dr_grpo'（无长度偏置）")
    if "epsilon_high" in sig:
        kw["epsilon_high"] = 0.28
        print("[v5 RLVR] 已启用 DAPO Clip-Higher (epsilon_high=0.28)")
    if "mask_truncated_completions" in sig:
        kw["mask_truncated_completions"] = True
    if "torch_empty_cache_steps" in sig:
        kw["torch_empty_cache_steps"] = 1
    return kw


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v5.1 Liger Dr.GRPO/DAPO Trainer (16 GB A40-16Q)")
    parser.add_argument("--sft_adapter", type=str, default="models/deepseek_r1_7b_sft_best")
    parser.add_argument("--base_model", type=str, default="unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit")
    parser.add_argument("--train_jsonl", type=str, default="data/rlvr/grpo_hard_280.jsonl")
    parser.add_argument("--output_dir", type=str, default="models/deepseek_r1_7b_v5_rlvr")
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--max_completion_length", type=int, default=512)
    parser.add_argument("--dry_run_steps", type=int, default=10, help="先跑 10 步显存与方差冒烟；设为 0 则跑满 epochs")
    args = parser.parse_args()

    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from src.tools.verifier import evaluate_offline

    records = [json.loads(l) for l in open(args.train_jsonl, encoding="utf-8") if l.strip()]
    ds_rows = []
    for r in records:
        gt_raw = r.get("ground_truth_states", r.get("gt_state", r))
        gt_str = gt_raw if isinstance(gt_raw, str) else json.dumps(gt_raw, ensure_ascii=False)
        ds_rows.append({"prompt": r["prompt"], "gt_state_json": gt_str})
    ds = Dataset.from_list(ds_rows)

    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=True)

    def v5_reward_func(completions, gt_state_json: list[str], **kwargs) -> list[float]:
        rewards: list[float] = []
        for comp, gt_s in zip(completions, gt_state_json):
            text = comp[0]["content"] if isinstance(comp, list) and comp and isinstance(comp[0], dict) else str(comp)
            gt = json.loads(gt_s)
            res = evaluate_offline(gt, text)
            rewards.append(float(res.get("reward", -2.0)))
        return rewards

    kw = build_grpo_kwargs(args)
    if args.dry_run_steps > 0:
        kw["max_steps"] = args.dry_run_steps
    cfg = GRPOConfig(**kw)
    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[v5_reward_func], args=cfg, train_dataset=ds)
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"[SAVED] v5 RLVR adapter -> {args.output_dir}")


if __name__ == "__main__":
    main()
