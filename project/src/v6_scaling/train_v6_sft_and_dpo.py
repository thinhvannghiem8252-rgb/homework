"""
IS-RNA-Scout v6.0 Phase 2 本地 7B 重训流水线（16 GiB VRAM 安全配置）：
Stage A: 从纯净 4-bit 底座 unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit 执行 1-epoch 全真 SFT
         (max_length=3072, adamw_8bit, gradient_checkpointing=True)，彻底对齐 v5.1/v6.0 输入输出 Schema；
Stage B: 用新 SFT 7B 在 Layer 2 零泄露池上执行真实 On-Policy 错题抽样，与 Teacher RFT 拒绝采样错题按
         1:1 混合构建 data/v6_rft_dpo.jsonl；
Stage C: 温和版 SFT-Anchored DPO (lr=5e-6, beta=0.2, loss_type=["sigmoid","sft"], loss_weights=[1.0, 0.5])，
         保存最终模型至 models/deepseek_r1_7b_v6_rft_dpo。
"""
from __future__ import annotations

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

from src.run_agent import SYSTEM_PROMPT
from src.tools.verifier import verify_online
from src.v6_scaling.evidence_v6 import (
    align_state_for_verification,
    build_v6_payload_and_state,
)
from src.v6_scaling.run_rft_distill import _clip_think_tokens, judge_rft_trajectory

BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"
SFT_OUT = "models/deepseek_r1_7b_v6_rft_sft"
DPO_OUT = "models/deepseek_r1_7b_v6_rft_dpo"


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _format_r1_completion(asst_text: str, prompt_ends_with_think: bool) -> str:
    """对齐 DeepSeek-R1 聊天模板（add_generation_prompt=True 末尾自带 <think>\\n，避免双 <think> 或模板剥离）。"""
    s = asst_text.strip()
    if prompt_ends_with_think:
        if s.startswith("<think>"):
            s = s[len("<think>") :].lstrip("\n")
        elif "</think>" not in s:
            s = f"综合工具证据完成裁决。\n</think>\n{s}"
    return s


def run_stage_a_sft(sft_jsonl: Path) -> dict[str, Any]:
    """Stage A: 纯净 4-bit 底座 + 新建 LoRA 1-epoch 全真 SFT（max_length=3072，严格对齐 R1 <think> 模板）。"""
    t0 = time.perf_counter()
    raw_rows = [json.loads(l) for l in sft_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(42)
    # 类别温和均衡（避免 NEGATIVE 100 vs IS110 47 造成保守偏置）：
    # 保留全部阳性（并对直出 IS110 轻度补齐至与 IS1111 接近），阴性取 75 条（优先涵盖 TnpB 与多样阴性）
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
        f"[Stage A SFT Balance] raw={len(raw_rows)} -> balanced={len(balanced_rows)} "
        f"(IS110={len(pos_110_direct)+len(extra_110)+len(pos_110_rep)}, IS1111={len(pos_1111)}, NEG={len(neg_sel)})"
    )
    raw_rows = balanced_rows

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    texts = []
    skipped_long = 0
    for r in raw_rows:
        prompt_txt = tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True)
        comp = _format_r1_completion(r["messages"][2]["content"], prompt_txt.endswith("<think>\n"))
        txt = prompt_txt + comp + (tok.eos_token or "")
        n_tok = len(tok.encode(txt, add_special_tokens=False))
        if n_tok > 3040:
            skipped_long += 1
            continue
        texts.append({"text": txt})

    print(f"[Stage A SFT] Loaded {len(texts)} samples (skipped_over_3040_tok={skipped_long})")
    ds = Dataset.from_list(texts)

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
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1.5e-4,
        warmup_steps=2,
        lr_scheduler_type="cosine",
        dataset_text_field="text",
        max_length=3072,
        packing=False,
        optim="adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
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
    Path("logs/v6_rft_sft_metrics.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in logs) + "\n", encoding="utf-8"
    )
    elapsed = round(time.perf_counter() - t0, 1)
    last_loss = logs[-1].get("loss") if logs else None
    print(f"[Stage A SFT DONE] Saved -> {SFT_OUT} in {elapsed}s | last_loss={last_loss}")

    del trainer, base
    _clear_cuda()
    return {"n_samples": len(texts), "skipped_long": skipped_long, "elapsed_sec": elapsed, "last_loss": last_loss}


def run_stage_b_hybrid_onpolicy_pairs(
    sft_jsonl: Path,
    teacher_dpo_jsonl: Path,
    pool_jsonl: Path,
    ev_cache_path: Path,
    out_dpo_jsonl: Path,
) -> dict[str, Any]:
    """
    Stage B: 使用新 SFT 7B 在 Layer 2 零泄露池上做真实 On-Policy Rollout 抽错题，
    与 Teacher RFT 拒绝采样错题按 1:1 混合导出 data/v6_rft_dpo.jsonl。
    """
    t0 = time.perf_counter()
    sft_rows = [json.loads(l) for l in sft_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    chosen_by_id: dict[str, tuple[str, str]] = {}
    for r in sft_rows:
        if not r.get("is_repair_turn"):
            lid = str(r["locus_id"])
            user_msg = r["messages"][1]["content"]
            asst_msg = r["messages"][2]["content"]
            chosen_by_id[lid] = (user_msg, asst_msg)

    teacher_pairs = [
        json.loads(l) for l in teacher_dpo_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    pool = [json.loads(l) for l in pool_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = json.loads(ev_cache_path.read_text(encoding="utf-8"))
    seqs = {str(r["contig_id"]): str(r["seq"]).upper() for r in pool}

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map={"": 0}, dtype=torch.bfloat16, local_files_only=True
    )
    model = PeftModel.from_pretrained(base, SFT_OUT)
    model.eval()

    target_student = max(60, min(140, len(teacher_pairs)))
    student_pairs: list[dict[str, Any]] = []
    n_scanned = 0
    n_student_ok = 0

    # 优先覆盖所有有 verified chosen 的位点
    scan_pool = [r for r in pool if str(r["locus_id"]) in chosen_by_id]
    print(f"[Stage B Rollout] Scanning up to {len(scan_pool)} loci for Student On-Policy mistakes (target={target_student})...")

    for meta in scan_pool:
        if len(student_pairs) >= target_student:
            break
        lid = str(meta["locus_id"])
        item = ev[lid]
        seq = seqs[item["contig_id"]]
        user_msg, chosen_asst = chosen_by_id[lid]

        bayes = item["bayesian_fusion"]
        init_side = "RE" if bayes["recommended_route"] == "IS1111" else "LE"
        _, base_state = build_v6_payload_and_state(item, seq, side=init_side, use_ppo=True, attempt=0)

        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt_str, return_tensors="pt", truncation=True, max_length=2560).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.65,
                top_p=0.92,
                pad_token_id=tok.eos_token_id,
            )
        raw_out = tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        eval_state = align_state_for_verification(item, base_state, raw_out)
        ver = verify_online(eval_state, raw_out)
        jd = judge_rft_trajectory(item, meta, ver, raw_out)
        n_scanned += 1

        if jd["strict_passed"]:
            n_student_ok += 1
        else:
            student_pairs.append({
                "locus_id": lid,
                "gt_subtype": meta["gt_subtype"],
                "source": "student_sft_onpolicy_mistake",
                "prompt": msgs,
                "chosen": [{"role": "assistant", "content": chosen_asst}],
                "rejected": [{"role": "assistant", "content": _clip_think_tokens(raw_out)}],
                "reject_reason": jd["reason"],
            })

        if n_scanned % 25 == 0:
            print(
                f"  [Rollout {n_scanned}/{len(scan_pool)}] student_ok={n_student_ok}, mistakes_collected={len(student_pairs)}",
                flush=True,
            )

    del model, base
    _clear_cuda()

    # 按接近 1:1 比例混合 Teacher RFT 拒绝采样错题 与 Student On-Policy 错题
    rng = random.Random(42)
    rng.shuffle(teacher_pairs)
    rng.shuffle(student_pairs)
    if teacher_pairs and student_pairs:
        cap_s = max(len(teacher_pairs), min(len(student_pairs), max(35, int(len(teacher_pairs) * 1.5))))
        t_sel = teacher_pairs
        s_sel = student_pairs[:cap_s]
    else:
        t_sel = teacher_pairs
        s_sel = student_pairs

    hybrid = t_sel + s_sel
    rng.shuffle(hybrid)

    # 转为 TRL DPOTrainer 兼容字符串格式（避免 tokenizer 长度过长溢出 16 GiB 显存）
    formatted = []
    skipped_dpo_long = 0
    for r in hybrid:
        p_txt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        ends_think = p_txt.endswith("<think>\n")
        c_txt = _format_r1_completion(r["chosen"][0]["content"], ends_think)
        rej_txt = _format_r1_completion(r["rejected"][0]["content"], ends_think)
        max_tok = max(
            len(tok.encode(p_txt + c_txt, add_special_tokens=False)),
            len(tok.encode(p_txt + rej_txt, add_special_tokens=False)),
        )
        if max_tok > 2520:
            skipped_dpo_long += 1
            continue
        formatted.append({
            "locus_id": r["locus_id"],
            "source": r["source"],
            "reject_reason": r.get("reject_reason", ""),
            "prompt": p_txt,
            "chosen": c_txt,
            "rejected": rej_txt,
        })

    out_dpo_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_dpo_jsonl.open("w", encoding="utf-8") as f:
        for row in formatted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    info = {
        "n_scanned": n_scanned,
        "student_rollout_pass_rate": round(n_student_ok / max(n_scanned, 1), 4),
        "n_teacher_raw": len(teacher_pairs),
        "n_student_raw": len(student_pairs),
        "n_teacher_used": sum(1 for x in formatted if x["source"] == "teacher_rft_rejection"),
        "n_student_used": sum(1 for x in formatted if x["source"] == "student_sft_onpolicy_mistake"),
        "n_hybrid_total": len(formatted),
        "skipped_dpo_long": skipped_dpo_long,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[Stage B DONE] Saved hybrid On-Policy DPO -> {out_dpo_jsonl}")
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return info


def run_stage_c_dpo(dpo_jsonl: Path) -> dict[str, Any]:
    """Stage C: 温和版 SFT-Anchored DPO（lr=5e-6, beta=0.2, loss_weights=[1.0, 0.5]）。"""
    t0 = time.perf_counter()
    rows = [json.loads(l) for l in dpo_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) < 8:
        raise RuntimeError(f"DPO 偏好对过少 ({len(rows)})，中止 DPO 防止退化。")
    ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows])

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
        max_length=1920,
        precompute_ref_log_probs=True,
        precompute_ref_batch_size=1,
        optim="adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = DPOTrainer(model=model, args=cfg, processing_class=tok, train_dataset=ds)
    trainer.train()
    trainer.save_model(DPO_OUT)
    tok.save_pretrained(DPO_OUT)

    logs = [x for x in trainer.state.log_history if "loss" in x]
    Path("logs/v6_rft_dpo_metrics.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in logs) + "\n", encoding="utf-8"
    )
    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "n_pairs": len(rows),
        "elapsed_sec": elapsed,
        "last_log": logs[-1] if logs else {},
    }
    print(f"[Stage C DPO DONE] Saved -> {DPO_OUT} in {elapsed}s")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    del trainer, model, base
    _clear_cuda()
    return summary


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "c_only"], default="all")
    args = parser.parse_args()

    sft_jsonl = Path("data/v6_rft_sft.jsonl")
    teacher_dpo_jsonl = Path("data/v6_rft_teacher_dpo.jsonl")
    pool_jsonl = Path("data/v6_rft_pool_300.jsonl")
    ev_cache = Path("results/v6_cache/v6_evidence_rft_pool_300.json")
    hybrid_dpo_jsonl = Path("data/v6_rft_dpo.jsonl")

    if args.stage == "all":
        sft_info = run_stage_a_sft(sft_jsonl)
        rollout_info = run_stage_b_hybrid_onpolicy_pairs(sft_jsonl, teacher_dpo_jsonl, pool_jsonl, ev_cache, hybrid_dpo_jsonl)
    else:
        sft_logs = [json.loads(l) for l in Path("logs/v6_rft_sft_metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        sft_info = {"reused_saved_adapter": SFT_OUT, "last_loss": sft_logs[-1].get("loss") if sft_logs else None}
        dpo_rows = [json.loads(l) for l in hybrid_dpo_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        rollout_info = {
            "reused_saved_pairs": str(hybrid_dpo_jsonl),
            "n_hybrid_total": len(dpo_rows),
            "n_teacher_used": sum(1 for x in dpo_rows if x.get("source") == "teacher_rft_rejection"),
            "n_student_used": sum(1 for x in dpo_rows if x.get("source") == "student_sft_onpolicy_mistake"),
        }
    dpo_info = run_stage_c_dpo(hybrid_dpo_jsonl)

    report = {
        "version": "v6.0_rft_sft_dpo",
        "base_model": BASE_MODEL,
        "sft_adapter": SFT_OUT,
        "final_adapter": DPO_OUT,
        "stage_a_sft": sft_info,
        "stage_b_hybrid_rollout": rollout_info,
        "stage_c_dpo": dpo_info,
    }
    Path("logs/v6_training_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[ALL TRAINING DONE] Saved logs/v6_training_summary.json")


if __name__ == "__main__":
    main()
