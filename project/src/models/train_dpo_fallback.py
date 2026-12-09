"""
16 GB VRAM 安全兜底方案（src/models/train_dpo_fallback.py）：
严格遵守用户止损约定：当 Stage 3b GRPO (num_generations=4) 10 步 Dry-Run 触发 16 GB OOM 或零方差/步速止损时，
不降 num_generations=2 硬撑，立即基于 Stage 3a SFT 模型 + 确定性离线校验器自动构造高质量 (prompt, chosen, rejected)
偏好对并启动 DPOTrainer 强化对齐。
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer

from src.tools.verifier import evaluate_offline

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"


class JsonlMetricsCallback(TrainerCallback):
    def __init__(self, out_path: str):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        with self.out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": state.global_step, "epoch": state.epoch, **logs}, ensure_ascii=False) + "\n")


def build_verified_dpo_pairs(grpo_jsonl: str, out_dpo_jsonl: str) -> str:
    """
    基于 grpo_hard_280.jsonl 构造经 evaluate_offline 严格校验的 (prompt, chosen, rejected) 偏好对：
    - chosen: 严格通过 offline verifier 满分的精炼 <think> + JSON
    - rejected: 针对每类核心错误（IS110/IS1111 路由错判、LE/RE 极性颠倒、数值长度幻觉、越界 >450 nt、修复动作缺失或错端）构造高仿真负样本
    """
    rng = random.Random(42)
    rows = [json.loads(ln) for ln in Path(grpo_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    dpo_rows = []

    for idx, r in enumerate(rows):
        gt = json.loads(r["ground_truth_states"])
        tj = r["target_json"]

        # 构造 chosen
        if not gt["is_valid_is"]:
            chosen_think = "PyHMMER 未检出显著 IS110/IS1111 核心域且 ESM-2 判为 OTHER_OR_NEG，排除 IS110/IS1111 假阳性，归为 NEGATIVE。"
            # 典型误报 rejected（把 IS200/605 或 DDE 误判为 IS110）
            rej_obj = {
                "is_valid_is": True,
                "assigned_route": "IS110",
                "contig_id": r["locus_id"],
                "strand": "+",
                "ncr_side": "LE",
                "rna_start": 100,
                "rna_end": 350,
                "rna_len": 250,
            }
            rej_think = "窗口内存在转座酶 ORF，按默认规则归为 IS110。"
        elif gt.get("prior_error"):
            perr = gt["prior_error"]
            chosen_think = f"收到确定性校验错误 {perr}，结合 ESM-2 与侧翼极性确认为 {gt['assigned_route']}，输出正确 repair_action 调参重试。"
            if perr == "ERR_WRONG_FLANK":
                wrong_side = "LE" if gt["expected_fix_ncr_side"] == "RE" else "RE"
                rej_obj = {"is_valid_is": True, "assigned_route": gt["assigned_route"], "repair_action": {"ncr_side": wrong_side}}
                rej_think = "保持原侧翼方向不变。"
            elif perr == "ERR_POOR_BRIDGE_FOLD":
                rej_obj = {"is_valid_is": True, "assigned_route": gt["assigned_route"], "repair_action": {"search_window": 90}}
                rej_think = "进一步缩小窗口至 90 nt。"
            else:
                rej_obj = {"is_valid_is": True, "assigned_route": gt["assigned_route"], "repair_action": {"search_window": 520}}
                rej_think = "保持 520 nt 长窗口。"
        else:
            route = gt["assigned_route"]
            side = gt["ncr_side"]
            chosen_think = (
                f"综合 PF01548/PF02371、ESM-2 亚型概率、{side} 非编码侧翼及有效 ViennaRNA 茎环/内环结构，"
                f"裁决为 {route} ({tj['strand']})，区间 [{tj['rna_start']}, {tj['rna_end']}) 长度 {tj['rna_len']} nt 满足 [100,450] 门控。"
            )
            # 轮换 4 类典型硬错误作为 rejected：路由错判 / 极性颠倒 / 数值长度幻觉 / 超 450 nt 越界
            err_mode = idx % 4
            rej_obj = dict(tj)
            if err_mode == 0:
                rej_obj["assigned_route"] = "IS110" if route == "IS1111" else "IS1111"
                rej_think = f"直接沿用 Pfam 初步路由判为 {rej_obj['assigned_route']}。"
            elif err_mode == 1:
                rej_obj["ncr_side"] = "LE" if side == "RE" else "RE"
                rej_think = f"选取 {rej_obj['ncr_side']} 侧作为非编码区。"
            elif err_mode == 2:
                rej_obj["rna_len"] = tj["rna_len"] + 37  # 长度算术幻觉
                rej_think = "估算非编码 RNA 长度。"
            else:
                rej_obj["rna_end"] = tj["rna_start"] + 510
                rej_obj["rna_len"] = 510
                rej_think = "取宽范围 510 nt 非编码区。"

        # DeepSeek-R1-Distill chat template 末尾已自带 <think>\n，此处不再重复添加开头 <think>
        chosen_text = f"{chosen_think}\n</think>\n```json\n{json.dumps(tj, ensure_ascii=False, indent=2)}\n```"
        rejected_text = f"{rej_think}\n</think>\n```json\n{json.dumps(rej_obj, ensure_ascii=False, indent=2)}\n```"

        c_ev = evaluate_offline(gt, "<think>\n" + chosen_text)
        r_ev = evaluate_offline(gt, "<think>\n" + rejected_text)
        assert c_ev["reward"] > r_ev["reward"], f"Invalid DPO pair at idx={idx}: chosen={c_ev}, rejected={r_ev}"

        dpo_rows.append({
            "prompt": r["prompt"],
            "chosen": [{"role": "assistant", "content": chosen_text}],
            "rejected": [{"role": "assistant", "content": rejected_text}],
            "class_label": r["class_label"],
            "variant": r["variant"],
            "chosen_reward": c_ev["reward"],
            "rejected_reward": r_ev["reward"],
        })

    rng.shuffle(dpo_rows)
    out_p = Path(out_dpo_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for row in dpo_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[OK] Built {len(dpo_rows)} verified DPO preference pairs -> {out_p}")
    return str(out_p)


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v4.0 16 GB 显存 DPOTrainer 兜底训练脚本")
    parser.add_argument("--grpo_jsonl", default="data/rlvr/grpo_hard_280.jsonl")
    parser.add_argument("--dpo_jsonl", default="data/rlvr/dpo_pairs_280.jsonl")
    parser.add_argument("--sft_adapter", default="models/deepseek_r1_7b_sft_best")
    parser.add_argument("--output_dir", default="models/deepseek_r1_7b_dpo")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1.5e-5)
    parser.add_argument("--beta", type=float, default=0.15)
    parser.add_argument("--metrics_log", default="logs/dpo_metrics.jsonl")
    args = parser.parse_args()

    dpo_path = build_verified_dpo_pairs(args.grpo_jsonl, args.dpo_jsonl)
    rows = [json.loads(ln) for ln in Path(dpo_path).read_text(encoding="utf-8").splitlines() if ln.strip()]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    formatted = []
    for r in rows:
        p_txt = tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        formatted.append({
            "prompt": p_txt,
            "chosen": r["chosen"][0]["content"] + tokenizer.eos_token,
            "rejected": r["rejected"][0]["content"] + tokenizer.eos_token,
        })
    ds = Dataset.from_list(formatted)

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map={"": 0}, torch_dtype=torch.bfloat16, local_files_only=True
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=True)

    # SFT-anchored DPO (loss_type=["sigmoid", "sft"], loss_weights=[1.0, 0.5]) 兼顾 16 GB 显存安全与防似然坍缩
    dpo_args = DPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=args.epochs,
        beta=args.beta,
        loss_type=["sigmoid", "sft"],
        loss_weights=[1.0, 0.5],
        max_length=1024,
        truncation_mode="keep_end",
        precompute_ref_log_probs=True,
        precompute_ref_batch_size=1,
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
    # 传入 ref_model=None，TRL 自动以禁用 adapter 方式复用 4-bit 基座，零额外显存拷贝
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=ds,
        processing_class=tokenizer,
        callbacks=[JsonlMetricsCallback(args.metrics_log)],
    )
    trainer.train()
    Path(args.metrics_log).write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in trainer.state.log_history) + "\n",
        encoding="utf-8",
    )
    trainer.save_model(f"{args.output_dir}_best")
    print(f"[DONE] Saved v4.0 DPO fallback adapter to {args.output_dir}_best")


if __name__ == "__main__":
    main()
