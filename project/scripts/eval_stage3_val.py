"""
Stage 3 内部验证集评测脚本（scripts/eval_stage3_val.py）：
在完全独立于 SFT/GRPO 且与 Layer 3 金标准 0 重叠的内部验证集（data/rlvr/val_internal_60.jsonl，20:20:20）上，
批量评测本地 4-bit DeepSeek-7B（SFT / GRPO / DPO LoRA）的：
- JSON 合法率（valid_json_rate）
- 数值幻觉率（numeric_hallucination_rate，含 rna_len != rna_end - rna_start 或越界 [100,450]）
- 三分类路由准确率（route_acc：IS110 / IS1111 / NEGATIVE）
- LE vs RE 极性准确率（ncr_acc）
- 报错修复命中率（repair_acc）
- 平均离线校验奖励（mean_reward）
结果落盘至 logs/stage3_val_eval.json。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.tools.verifier import MAX_RNA_LEN, MIN_RNA_LEN, evaluate_offline, extract_strict_json

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"


def eval_adapter(adapter_dir: str | None, val_jsonl: str, tag: str, max_new_tokens: int = 448) -> dict:
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map={"": 0}, torch_dtype=torch.bfloat16, local_files_only=True
    )
    if adapter_dir and Path(adapter_dir).exists():
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    rows = [json.loads(ln) for ln in Path(val_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = len(rows)
    valid_json = 0
    hallucinations = 0
    pos_final_total = 0
    route_ok = 0
    ncr_ok = 0
    ncr_total = 0
    repair_ok = 0
    repair_total = 0
    rewards = []

    batch_size = 4
    for i in range(0, n, batch_size):
        batch = rows[i : i + batch_size]
        prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        for j, r in enumerate(batch):
            text = tok.decode(gen[j][in_len:], skip_special_tokens=True)
            gt = json.loads(r["ground_truth_states"])
            ev = evaluate_offline(gt, text)
            rewards.append(float(ev["reward"]))
            parsed = extract_strict_json(text)
            if parsed is not None:
                valid_json += 1
                if ev["details"].get("route_match"):
                    route_ok += 1
                if gt.get("prior_error"):
                    repair_total += 1
                    if ev["details"].get("repair_match"):
                        repair_ok += 1
                elif gt["is_valid_is"]:
                    pos_final_total += 1
                    ncr_total += 1
                    if ev["details"].get("ncr_match"):
                        ncr_ok += 1
                    # 数值幻觉判定：长度算术不等或越出 [100,450]
                    ps, pe, pl = parsed.get("rna_start"), parsed.get("rna_end"), parsed.get("rna_len")
                    if not (isinstance(ps, int) and isinstance(pe, int) and isinstance(pl, int) and pl == pe - ps and MIN_RNA_LEN <= pl <= MAX_RNA_LEN):
                        hallucinations += 1
            else:
                if gt.get("prior_error"):
                    repair_total += 1
                elif gt["is_valid_is"]:
                    pos_final_total += 1
                    ncr_total += 1
                    hallucinations += 1

    del model
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "adapter_dir": adapter_dir,
        "n_samples": n,
        "valid_json_rate": round(valid_json / max(1, n), 4),
        "numeric_hallucination_rate": round(hallucinations / max(1, pos_final_total), 4),
        "route_accuracy": round(route_ok / max(1, n), 4),
        "ncr_polarity_accuracy": round(ncr_ok / max(1, ncr_total), 4),
        "repair_accuracy": round(repair_ok / max(1, repair_total), 4),
        "mean_offline_reward": round(sum(rewards) / max(1, len(rewards)), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_jsonl", default="data/rlvr/val_internal_60.jsonl")
    parser.add_argument("--adapters", nargs="+", required=True, help="格式 tag=path，如 sft=models/deepseek_r1_7b_sft_best")
    parser.add_argument("--out_json", default="logs/stage3_val_eval.json")
    args = parser.parse_args()

    out = {}
    for spec in args.adapters:
        tag, path = spec.split("=", 1)
        path_val = None if path == "NONE" else path
        print(f"=== Evaluating {tag} ({path_val}) on {args.val_jsonl} ===")
        res = eval_adapter(path_val, args.val_jsonl, tag=tag)
        out[tag] = res
        print(json.dumps(res, ensure_ascii=False, indent=2))

    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
