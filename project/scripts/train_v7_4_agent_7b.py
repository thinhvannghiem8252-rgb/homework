#!/usr/bin/env python3
"""
v7.4-Agent-7B 单卡 A40-16Q (15.80 GiB VRAM) OOM 免疫双阶段训练脚本（修复 #2）：

针对原脚本 4 处必踩坑的彻底修复：
1. 默认基座锁定为服务器本地缓存的 4-bit 量化权重 `unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit`
   （`local_files_only=True`，零网络下载、零磁盘爆满）；
2. 序列上限严格锁定为 `max_length=3072`（与 `Local7BV6Runner` 100% 一致），跳过超 `max_length - 32` 极端长尾；
3. Phase A SFT 采用已在 v7.1/v7.2/v7.3 验证稳跑的显式 `{"prompt": ptxt, "completion": ctxt}` + `completion_only_loss=True`
   （兼容单轮反事实与多轮 ReAct 按轮拆分的 `(prefix, next_assistant_turn)`，绝不触发 DeepSeek-R1 聊天模板缺少 `{% generation %}` 报错）；
4. Phase A (SFT) 与 Phase B (逐序列分块精确前向 SFT-Anchored DPO) 严格运行于**两个独立 CUDA 子进程**，
   彻底杜绝 4-bit 显存碎片与 TRL DPOTrainer 同批前向导致的 OOM！

隔离红线：
- 默认输出目录 `models/deepseek_r1_7b_v7_4_agent/`，绝不触碰任何冻结的 `v7.1` / `v7.2` / `v7.3` 权重。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# 确保 conda bin 在非交互 SSH 模式下位于 PATH
_PY_BIN = str(Path(sys.executable).resolve().parent)
if _PY_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _PY_BIN + os.pathsep + os.environ.get("PATH", "")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train v7.4-Agent-7B (Isolated SFT + Chunked SFT-Anchored DPO) on A40-16Q"
    )
    p.add_argument("--phase", choices=["all", "_exec_sft", "_exec_dpo"], default="all")
    p.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    p.add_argument(
        "--sft-jsonl",
        type=Path,
        default=Path("results/v7_4_daemon/exports/v7_4_multiturn_sft.jsonl"),
    )
    p.add_argument(
        "--dpo-jsonl",
        type=Path,
        default=Path("results/v7_4_daemon/exports/v7_4_balanced_step_dpo.jsonl"),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/deepseek_r1_7b_v7_4_agent"),
    )
    p.add_argument("--max-seq-len", type=int, default=3072)
    p.add_argument("--sft-epochs", type=int, default=3)
    p.add_argument("--sft-lr", type=float, default=1.2e-4)
    p.add_argument("--dpo-epochs", type=int, default=1)
    p.add_argument("--dpo-lr", type=float, default=2e-5)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _format_completion(raw_content: str, prompt_ends_with_think: bool) -> str:
    """对齐 DeepSeek-R1 聊天模板 `<think>\\n` 尾部，避免双重 `<think>`。"""
    s = str(raw_content or "").strip()
    if prompt_ends_with_think:
        if s.startswith("<think>\n"):
            s = s[len("<think>\n") :]
        elif s.startswith("<think>"):
            s = s[len("<think>") :].lstrip("\n")
    return s


def _exec_sft(args: argparse.Namespace) -> None:
    """独立 CUDA 子进程：3-epoch completion_only_loss=True QLoRA SFT。"""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    sft_dir = args.output_dir / "sft_adapter"
    sft_dir.mkdir(parents=True, exist_ok=True)
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        json.loads(ln)
        for ln in args.sft_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    max_allowed = int(args.max_seq_len) - 32
    recs: list[dict[str, str]] = []
    skipped = 0
    track_counts: Counter[str] = Counter()
    lens: list[int] = []

    for r in rows:
        msgs = r.get("messages") or []
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            skipped += 1
            continue
        ptxt = tok.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True
        )
        ctxt = _format_completion(
            msgs[-1]["content"], ptxt.endswith("<think>\n")
        )
        n_tok = len(tok.encode(ptxt + ctxt, add_special_tokens=False))
        if n_tok > max_allowed:
            skipped += 1
            continue
        recs.append({"prompt": ptxt, "completion": ctxt})
        lens.append(n_tok)
        track_counts[str(r.get("track", "unknown"))] += 1

    if not recs:
        raise RuntimeError(f"无合法 SFT 样本（input={len(rows)}, skipped={skipped}）")

    rng = random.Random(args.seed)
    rng.shuffle(recs)
    lens.sort()
    print(
        f"[v7.4 SFT] records={len(recs)} skipped={skipped} "
        f"tracks={dict(track_counts)} tok_p50={lens[len(lens)//2]} tok_p95={lens[int(len(lens)*0.95)]} tok_max={lens[-1]}",
        flush=True,
    )

    ds = Dataset.from_list(recs)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map={"": 0},
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    base.config.use_cache = False

    peft_cfg = LoraConfig(
        r=int(args.lora_r),
        lora_alpha=int(args.lora_r) * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    sft_cfg = SFTConfig(
        output_dir=str(sft_dir),
        num_train_epochs=int(args.sft_epochs),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=int(args.grad_accum),
        learning_rate=float(args.sft_lr),
        warmup_steps=10,
        lr_scheduler_type="cosine",
        max_length=int(args.max_seq_len),
        packing=False,
        completion_only_loss=True,
        optim="adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=int(args.seed),
    )

    trainer = SFTTrainer(
        model=base,
        args=sft_cfg,
        train_dataset=ds,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    trainer.train()
    trainer.save_model(str(sft_dir))
    tok.save_pretrained(str(sft_dir))

    sft_metrics_path = log_dir / "v7_4_sft_metrics.jsonl"
    sft_metrics_path.write_text(
        "\n".join(
            json.dumps(x, ensure_ascii=False)
            for x in trainer.state.log_history
            if "loss" in x
        )
        + "\n",
        encoding="utf-8",
    )
    meta_sft = {
        "records": len(recs),
        "skipped": skipped,
        "tracks": dict(track_counts),
        "tok_p50": lens[len(lens) // 2],
        "tok_p95": lens[int(len(lens) * 0.95)],
        "tok_max": lens[-1],
        "final_loss": next(
            (x["loss"] for x in reversed(trainer.state.log_history) if "loss" in x),
            None,
        ),
    }
    (args.output_dir / "sft_meta.json").write_text(
        json.dumps(meta_sft, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[v7.4 SFT DONE] saved -> {sft_dir} | {meta_sft}", flush=True)


def _exec_dpo(args: argparse.Namespace) -> None:
    """独立 CUDA 子进程：精确逐序列分块前向 SFT-Anchored DPO（16 GB VRAM 绝对防 OOM）。"""
    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sft_dir = args.output_dir / "sft_adapter"
    dpo_dir = args.output_dir / "dpo_adapter"
    dpo_dir.mkdir(parents=True, exist_ok=True)
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        json.loads(ln)
        for ln in args.dpo_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tok = AutoTokenizer.from_pretrained(str(sft_dir), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dpo_max_len = int(args.max_seq_len)
    beta = float(args.dpo_beta)
    grad_accum = int(args.grad_accum)
    lr = float(args.dpo_lr)

    recs: list[dict[str, Any]] = []
    skipped = 0
    route_counts: Counter[str] = Counter()

    for r in rows:
        prompt_msgs = r.get("prompt") or []
        chosen_arr = r.get("chosen") or []
        rejected_arr = r.get("rejected") or []
        if not prompt_msgs or not chosen_arr or not rejected_arr:
            skipped += 1
            continue
        ptxt = tok.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        c_txt = _format_completion(
            chosen_arr[0]["content"] if isinstance(chosen_arr[0], dict) else str(chosen_arr[0]),
            ptxt.endswith("<think>\n"),
        )
        r_txt = _format_completion(
            rejected_arr[0]["content"] if isinstance(rejected_arr[0], dict) else str(rejected_arr[0]),
            ptxt.endswith("<think>\n"),
        )
        if c_txt == r_txt:
            skipped += 1
            continue
        p_ids = tok.encode(ptxt, add_special_tokens=False)
        c_ids = tok.encode(c_txt, add_special_tokens=False) + [tok.eos_token_id]
        r_ids = tok.encode(r_txt, add_special_tokens=False) + [tok.eos_token_id]
        if max(len(p_ids) + len(c_ids), len(p_ids) + len(r_ids)) > dpo_max_len:
            skipped += 1
            continue
        recs.append(
            {
                "p_ids": p_ids,
                "c_ids": c_ids,
                "r_ids": r_ids,
                "route": str(r.get("route") or r.get("gt_subtype") or "UNKNOWN"),
            }
        )
        route_counts[recs[-1]["route"]] += 1

    rng = random.Random(args.seed)
    rng.shuffle(recs)
    n_eval = (
        max(6, int(round(len(recs) * 0.15)))
        if len(recs) >= 20
        else (2 if len(recs) >= 10 else 0)
    )
    eval_recs, train_recs = recs[:n_eval], recs[n_eval:]
    print(
        f"[v7.4 DPO] train={len(train_recs)} eval={len(eval_recs)} skipped={skipped} routes={dict(route_counts)}",
        flush=True,
    )

    if len(train_recs) < 4:
        print("[v7.4 DPO] 有效偏好对不足 4 条，直接复制 SFT 权重为最终输出。", flush=True)
        shutil.copytree(sft_dir, dpo_dir, dirs_exist_ok=True)
        return

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map={"": 0},
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(sft_dir), is_trainable=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    def _seq_logp(
        m: Any, p_ids: list[int], comp_ids: list[int], requires_grad: bool
    ) -> torch.Tensor:
        full = torch.tensor([p_ids + comp_ids], dtype=torch.long, device="cuda")
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        with ctx:
            logits = m(input_ids=full).logits[0, len(p_ids) - 1 : -1, :]
            target = full[0, len(p_ids) :]
            total_lp = torch.zeros((), device="cuda", dtype=torch.float32)
            for st in range(0, len(comp_ids), 256):
                ed = min(st + 256, len(comp_ids))
                lp = F.log_softmax(logits[st:ed].float(), dim=-1)
                total_lp = (
                    total_lp
                    + lp.gather(-1, target[st:ed].unsqueeze(-1)).squeeze(-1).sum()
                )
            return total_lp

    # 预先缓存参考策略（SFT-Anchored）log-prob，节省 50% 前向显存
    model.eval()
    for rec in train_recs + eval_recs:
        rec["ref_c"] = float(_seq_logp(model, rec["p_ids"], rec["c_ids"], False).item())
        rec["ref_r"] = float(_seq_logp(model, rec["p_ids"], rec["r_ids"], False).item())
    torch.cuda.empty_cache()

    def _eval_split(split_recs: list[dict[str, Any]]) -> dict[str, float]:
        if not split_recs:
            return {}
        model.eval()
        losses, margins, accs = [], [], []
        for rec in split_recs:
            pi_c = _seq_logp(model, rec["p_ids"], rec["c_ids"], False).item()
            pi_r = _seq_logp(model, rec["p_ids"], rec["r_ids"], False).item()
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
    print("[v7.4 DPO Pre-Eval]", json.dumps(pre_eval, ensure_ascii=False), flush=True)

    opt = bnb.optim.AdamW8bit(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    log_hist: list[dict[str, Any]] = []
    global_idx = 0

    for ep in range(1, int(args.dpo_epochs) + 1):
        rng_ep = random.Random(args.seed + ep)
        ep_recs = list(train_recs)
        rng_ep.shuffle(ep_recs)
        model.train()
        opt.zero_grad()
        rl, rm, ra, sn = 0.0, 0.0, 0.0, 0
        for idx, rec in enumerate(ep_recs, 1):
            global_idx += 1
            pi_c = _seq_logp(model, rec["p_ids"], rec["c_ids"], True)
            pi_r = _seq_logp(model, rec["p_ids"], rec["r_ids"], True)
            margin = beta * ((pi_c - rec["ref_c"]) - (pi_r - rec["ref_r"]))
            (-F.logsigmoid(margin) / grad_accum).backward()
            rl += float((-F.logsigmoid(margin)).item())
            rm += float(margin.item())
            ra += 1.0 if float(margin.item()) > 0 else 0.0
            sn += 1
            if idx % grad_accum == 0 or idx == len(ep_recs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                entry = {
                    "epoch": ep,
                    "step": len(log_hist) + 1,
                    "loss": round(rl / sn, 4),
                    "margin": round(rm / sn, 4),
                    "acc": round(ra / sn, 4),
                }
                log_hist.append(entry)
                print(f"  [v7.4 DPO ep{ep} step {entry['step']}] {entry}", flush=True)
                rl, rm, ra, sn = 0.0, 0.0, 0.0, 0

    post_eval = _eval_split(eval_recs)
    print("[v7.4 DPO Post-Eval]", json.dumps(post_eval, ensure_ascii=False), flush=True)

    model.save_pretrained(str(dpo_dir))
    tok.save_pretrained(str(dpo_dir))

    sft_meta_path = args.output_dir / "sft_meta.json"
    sft_meta = (
        json.loads(sft_meta_path.read_text(encoding="utf-8"))
        if sft_meta_path.exists()
        else {}
    )
    summary = {
        "version": "v7.4_agent_7b_dual_capability",
        "base_model": args.base_model,
        "max_length": dpo_max_len,
        "sft": sft_meta,
        "dpo": {
            "n_train": len(train_recs),
            "n_eval": len(eval_recs),
            "skipped_long_or_invalid": skipped,
            "route_counts": dict(route_counts),
            "beta": beta,
            "lr": lr,
            "epochs": int(args.dpo_epochs),
            "pre_eval_metrics": pre_eval,
            "eval_metrics": post_eval,
            "log_history": log_hist,
        },
        "sft_adapter_dir": str(sft_dir),
        "dpo_adapter_dir": str(dpo_dir),
    }
    (log_dir / "v7_4_training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[v7.4-Agent-7B DONE] 最终权重保存于: {dpo_dir}", flush=True)


def main() -> None:
    args = parse_args()
    if args.phase == "_exec_sft":
        _exec_sft(args)
        return
    if args.phase == "_exec_dpo":
        _exec_dpo(args)
        return

    # 默认 phase == "all"：以两个独立 CUDA 子进程串行执行 SFT -> DPO，100% 释放显存防 OOM
    common = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--base-model",
        args.base_model,
        "--sft-jsonl",
        str(args.sft_jsonl),
        "--dpo-jsonl",
        str(args.dpo_jsonl),
        "--output-dir",
        str(args.output_dir),
        "--max-seq-len",
        str(args.max_seq_len),
        "--sft-epochs",
        str(args.sft_epochs),
        "--sft-lr",
        str(args.sft_lr),
        "--dpo-epochs",
        str(args.dpo_epochs),
        "--dpo-lr",
        str(args.dpo_lr),
        "--dpo-beta",
        str(args.dpo_beta),
        "--grad-accum",
        str(args.grad_accum),
        "--lora-r",
        str(args.lora_r),
        "--seed",
        str(args.seed),
    ]
    print("[v7.4 Train] 启动独立子进程 Phase A: Dual-Track Completion-Only SFT ...", flush=True)
    subprocess.run(common + ["--phase", "_exec_sft"], cwd=str(REPO_ROOT), check=True)

    dpo_rows = (
        [
            ln
            for ln in args.dpo_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if args.dpo_jsonl.exists()
        else []
    )
    if len(dpo_rows) < 6:
        print("[v7.4 Train] DPO 样本不足 6 条，跳过 Phase B，直接复用 SFT 权重。", flush=True)
        dpo_dir = args.output_dir / "dpo_adapter"
        shutil.copytree(args.output_dir / "sft_adapter", dpo_dir, dirs_exist_ok=True)
        return

    print("[v7.4 Train] 启动独立子进程 Phase B: Chunked SFT-Anchored DPO ...", flush=True)
    subprocess.run(common + ["--phase", "_exec_dpo"], cwd=str(REPO_ROOT), check=True)


if __name__ == "__main__":
    main()
