"""
两阶段 4-bit QLoRA RLVR 训练 DeepSeek-R1-Distill-Qwen-7B（v4.0 —— 聚焦 IS110 / IS1111）：
- 路由收敛为 IS110 / IS1111 / NEGATIVE（彻底移除 ROUTE_A_IS200_605 与 five_prime_type）
- Stage 1 (SFT 冷启动)：默认 1 epoch 保留采样多样性，教会精炼 <think> + 合法 JSON
- Stage 2 (GRPO 强化学习)：
  * 复用 v4.0 verifier.evaluate_offline，专攻 IS110 vs IS1111 vs 阴性仲裁、LE vs RE 极性消歧、
    Bridge/seekRNA 边界精度、零数值幻觉与 ERR_WRONG_FLANK / ERR_POOR_BRIDGE_FOLD 报错自修复
  * 显式 torch_dtype=torch.bfloat16 + paged_adamw_8bit，适配 16 GB A40-16Q
  * 实时并最终导出 trainer.state.log_history 至 logs/grpo_metrics.jsonl
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainerCallback
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer, GRPOConfig, GRPOTrainer

from src.tools.verifier import VALID_ROUTES, extract_strict_json, evaluate_offline

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 预量化 4-bit 权重，磁盘仅 ~5.5 GB（严禁下载全精度权重）
BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"


def _to_text(completion) -> str:
    """兼容 TRL 字符串输出与 conversational messages 列表输出。"""
    if isinstance(completion, list) and completion:
        return completion[-1].get("content", "")
    return str(completion)


class JsonlMetricsCallback(TrainerCallback):
    """实时将每步训练指标（Reward / frac_reward_zero_std / loss）追加写入 JSONL 文件。"""

    def __init__(self, out_path: str):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        record = {"step": state.global_step, "epoch": state.epoch, **logs}
        with self.out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def dump_log_history(trainer, out_path: str) -> None:
    """训练结束后全量写出 trainer.state.log_history，保证指标文件完整无缺。"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in trainer.state.log_history:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def strict_schema_reward(completions, **kwargs) -> list[float]:
    """
    奖励 1（格式与思维链完整性，防非法 JSON 与非法路由）：
    - 合法 <think>...</think> (+0.3 / -0.3)
    - 可被严格提取并解析的 JSON dict，且含 is_valid_is 及合法 v4.0 assigned_route (IS110/IS1111/NEGATIVE) (+0.7 / -1.5)
    """
    scores: list[float] = []
    for comp in completions:
        text = _to_text(comp)
        r = 0.3 if ("<think>" in text and "</think>" in text) else -0.3
        parsed = extract_strict_json(text)
        if parsed is None:
            scores.append(round(r - 1.5, 2))
            continue
        if "is_valid_is" in parsed and parsed.get("assigned_route") in VALID_ROUTES:
            r += 0.7
        else:
            r -= 1.0
        scores.append(round(r, 2))
    return scores


def bio_decision_and_repair_reward(completions, ground_truth_states, **kwargs) -> list[float]:
    """
    奖励 2（调用 v4.0 verifier.evaluate_offline）：
    - 评估 IS110/IS1111/NEGATIVE 仲裁、LE vs RE 极性、Bridge/seekRNA 双端边界精度、
      零数值幻觉与 prior_error (ERR_WRONG_FLANK / ERR_POOR_BRIDGE_FOLD) 修复动作。
    """
    scores: list[float] = []
    for comp, gt_item in zip(completions, ground_truth_states):
        gt = json.loads(gt_item) if isinstance(gt_item, str) else gt_item
        res = evaluate_offline(gt, _to_text(comp))
        scores.append(float(res["reward"]))
    return scores


def _strip_leading_think(text: str) -> str:
    """DeepSeek-R1-Distill chat template 末尾已自带 <think>\\n，剥离回复开头重复的 <think> 标签。"""
    t = text.lstrip()
    if t.startswith("<think>"):
        t = t[len("<think>") :].lstrip("\r\n")
    return t


def run_sft_coldstart(
    sft_jsonl: str,
    out_dir: str,
    sft_epochs: int = 1,
    max_steps: int = -1,
    batch_size: int = 1,
    grad_accum: int = 8,
    metrics_log: str = "logs/sft_metrics.jsonl",
):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    raw_ds = load_dataset("json", data_files=sft_jsonl, split="train")
    # 显式按 DeepSeek-R1-Distill 单 <think> 模板格式化为 prompt + completion，杜绝双重 <think>
    def fmt_sft(example):
        msgs = example["messages"]
        prompt_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        comp_txt = _strip_leading_think(msgs[-1]["content"]) + tokenizer.eos_token
        return {"prompt": prompt_txt, "completion": comp_txt}

    ds = raw_ds.map(fmt_sft, remove_columns=raw_ds.column_names)
    sft_args = SFTConfig(
        output_dir=out_dir,
        learning_rate=2.0e-4,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=sft_epochs,
        max_steps=max_steps,
        max_length=1536,
        completion_only_loss=True,
        bf16=True,
        optim="adamw_8bit",
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,
        seed=42,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_args,
        train_dataset=ds,
        peft_config=peft_cfg,
        callbacks=[JsonlMetricsCallback(metrics_log)],
    )
    trainer.train()
    dump_log_history(trainer, metrics_log)
    trainer.save_model(f"{out_dir}_best")
    print(f"[DONE] v4.0 Stage 1 SFT cold-start ({sft_epochs} epoch) saved to {out_dir}_best")


def run_grpo(
    grpo_jsonl: str,
    sft_adapter_dir: str,
    out_dir: str,
    grpo_epochs: int = 1,
    max_steps: int = -1,
    learning_rate: float = 1e-5,
    temperature: float = 0.8,
    max_prompt_length: int = 1024,
    max_completion_length: int = 480,
    beta: float = 0.0,
    per_device_train_batch_size: int = 4,
    num_generations: int = 4,
    grad_accum: int = 2,
    metrics_log: str = "logs/grpo_metrics.jsonl",
):
    if per_device_train_batch_size % num_generations != 0:
        raise ValueError(
            f"per_device_train_batch_size ({per_device_train_batch_size}) 必须能被 num_generations ({num_generations}) 整除"
        )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base, sft_adapter_dir, is_trainable=True)

    ds = load_dataset("json", data_files=grpo_jsonl, split="train")
    keep_cols = [c for c in ("prompt", "ground_truth_states") if c in ds.column_names]
    if keep_cols:
        ds = ds.select_columns(keep_cols)
    grpo_sig = inspect.signature(GRPOConfig.__init__).parameters
    grpo_kwargs = dict(
        output_dir=out_dir,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=grad_accum,
        num_generations=num_generations,
        temperature=temperature,
        beta=beta,
        max_completion_length=max_completion_length,
        num_train_epochs=grpo_epochs,
        max_steps=max_steps,
        bf16=True,
        optim="adamw_8bit",
        gradient_checkpointing=True,
        logging_steps=1 if max_steps > 0 and max_steps <= 20 else 5,
        save_strategy="steps" if max_steps <= 0 or max_steps > 20 else "no",
        save_steps=35,
        save_total_limit=1,
        save_only_model=True,
        seed=42,
        report_to="none",
    )
    if "max_prompt_length" in grpo_sig:
        grpo_kwargs["max_prompt_length"] = max_prompt_length
    grpo_args = GRPOConfig(**grpo_kwargs)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[strict_schema_reward, bio_decision_and_repair_reward],
        args=grpo_args,
        train_dataset=ds,
        callbacks=[JsonlMetricsCallback(metrics_log)],
    )
    trainer.train()
    dump_log_history(trainer, metrics_log)
    if max_steps <= 0 or max_steps > 20:
        trainer.save_model(f"{out_dir}_best")
        print(f"[DONE] v4.0 Stage 2 GRPO RLVR saved to {out_dir}_best; metrics -> {metrics_log}")
    else:
        print(f"[DONE] v4.0 GRPO Dry-Run ({max_steps} steps) finished; metrics -> {metrics_log}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v4.0 两阶段 SFT + GRPO 训练脚本")
    parser.add_argument("--stage", choices=["sft", "grpo", "all"], default="all")
    parser.add_argument("--sft_jsonl", default="data/rlvr/sft_coldstart_180.jsonl")
    parser.add_argument("--grpo_jsonl", default="data/rlvr/grpo_hard_280.jsonl")
    parser.add_argument("--sft_out", default="models/deepseek_r1_7b_sft")
    parser.add_argument("--grpo_out", default="models/deepseek_r1_7b_grpo")
    parser.add_argument("--sft_epochs", type=int, default=1)
    parser.add_argument("--grpo_epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--max_completion_length", type=int, default=480)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--metrics_log", default="logs/grpo_metrics.jsonl")
    args = parser.parse_args()

    if args.stage in ("sft", "all"):
        run_sft_coldstart(
            sft_jsonl=args.sft_jsonl,
            out_dir=args.sft_out,
            sft_epochs=args.sft_epochs,
            max_steps=args.max_steps,
        )
    if args.stage in ("grpo", "all"):
        run_grpo(
            grpo_jsonl=args.grpo_jsonl,
            sft_adapter_dir=f"{args.sft_out}_best",
            out_dir=args.grpo_out,
            grpo_epochs=args.grpo_epochs,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            temperature=args.temperature,
            max_prompt_length=args.max_prompt_length,
            max_completion_length=args.max_completion_length,
            beta=args.beta,
            per_device_train_batch_size=args.per_device_train_batch_size,
            num_generations=args.num_generations,
            grad_accum=args.grad_accum,
            metrics_log=args.metrics_log,
        )
