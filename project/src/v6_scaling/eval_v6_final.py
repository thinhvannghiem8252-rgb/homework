"""
IS-RNA-Scout v6.0 最终冻结全量评测（Phase 2 验收）：
1. 严格仅在 val_internal_60 上校准 Dual-Brain 级联阈值（entropy_threshold / modal_kl_threshold），
   使云端 API 占比精准落入 20–30% 区间（绝不触碰 Layer 3 / Layer 3b 调参）；
2. 锁定全部权重与阈值后，在冻结的 Layer 3（50 例）与 Layer 3b（30 例）上一次性评测：
   - v6_0_no_llm（含 Phase 0 亚型条件 2-mm IR 门控，剥离 LLM 归因）
   - v6_0_local_7b（models/deepseek_r1_7b_v6_rft_dpo，单机零 API）
   - v6_0_dual_brain（本地 7B + SafeDeepSeekClient 按锁定阈值级联）
3. 统一采用 scripts/eval_metrics_v5.py 口径（95% Bootstrap CI + 解耦条件数值幻觉率），
   额外精准统计 ERR_INVALID_JSON / ERR_MISSING_FIELDS 频次，输出 results/v6_final_benchmark_summary.json。
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v5_benchmark import compute_v5_metrics
from src.run_agent import SYSTEM_PROMPT
from src.tools.verifier import extract_strict_json, verify_online
from src.v6_scaling.evidence_v6 import (
    align_state_for_verification,
    build_v6_payload_and_state,
    get_or_build_v6_gold_evidence,
    load_v6_models,
    load_val60_records_with_seq,
    pick_best_window_v6,
    precompute_v6_evidence_from_records,
)
from src.v6_scaling.safe_client import SafeDeepSeekClient

BASE_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"


class Local7BV6Runner:
    """v6.0/v6.1 本地 7B 推理器（max_length=3072 防截断，默认 max_new_tokens 可调至 768）。"""

    def __init__(self, adapter_dir: str, default_max_new_tokens: int = 512):
        self.default_max_new_tokens = int(default_max_new_tokens)
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, device_map={"": 0}, dtype=torch.bfloat16, local_files_only=True
        )
        self.model = PeftModel.from_pretrained(base, adapter_dir)
        self.model.eval()

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int | None = None,
        use_constrained_decoding: bool = False,
        max_think_tokens: int = 280,
    ) -> str:
        n_tok = self.default_max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=3072).to(self.model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": n_tok,
            "do_sample": False,
            "pad_token_id": self.tok.eos_token_id,
        }
        if use_constrained_decoding:
            from src.v7_agent.constrained_decoding import build_v7_2_logits_processors

            gen_kwargs["logits_processor"] = build_v7_2_logits_processors(
                self.tok,
                prompt_len=int(enc["input_ids"].shape[1]),
                max_think_tokens=max_think_tokens,
            )
        with torch.no_grad():
            out = self.model.generate(**enc, **gen_kwargs)
        return self.tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def close(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_v6_no_llm_locus(item: dict[str, Any], seq: str) -> dict[str, Any]:
    """v6.0 No-LLM（含 Phase 0 亚型条件 2-mm IR 门控 + Bayesian + 1D/2D CNN + PPO）。"""
    t0 = time.perf_counter()
    bayes = item["bayesian_fusion"]
    route = bayes["recommended_route"]
    s1 = item["step1"]
    if route == "NEGATIVE" or not s1.get("top_hmm_hits"):
        raw = json.dumps({"is_valid_is": False, "assigned_route": "NEGATIVE"}, ensure_ascii=False)
        side = "LE"
    else:
        side = "RE" if route == "IS1111" else "LE"
        w = pick_best_window_v6(item, side, use_ppo=True)
        if w.get("status") == "not_applicable_negative":
            raw = json.dumps({"is_valid_is": False, "assigned_route": "NEGATIVE"}, ensure_ascii=False)
        else:
            raw = json.dumps({
                "is_valid_is": True,
                "assigned_route": route,
                "contig_id": w["contig_id"],
                "strand": w["strand"],
                "ncr_side": w["ncr_side"],
                "rna_start": int(w["rna_start"]),
                "rna_end": int(w["rna_end"]),
                "rna_len": int(w["rna_len"]),
            }, ensure_ascii=False)
    _, base_state = build_v6_payload_and_state(item, seq, side=side, use_ppo=True, attempt=0)
    eval_state = align_state_for_verification(item, base_state, raw)
    ver = verify_online(eval_state, raw)
    return {
        "locus_id": item["locus_id"],
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "n_attempts": 1,
        "attempts": [{"attempt": 0, "raw_output": raw, "verification": ver}],
        "attempt0_verification": ver,
        "final_verification": ver,
        "final_raw_output": raw,
        "tpn_metrics": (eval_state.get("step3_rna_boundary") or {}).get("tpn_metrics"),
        "brain_used": "no_llm",
    }


def run_v6_llm_locus(
    item: dict[str, Any],
    seq: str,
    call_fn,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """执行 v6.0 闭环 LLM 裁决（含 alt_flank 对齐校验 + 报错同步切换侧翼重审）。"""
    t0 = time.perf_counter()
    bayes = item["bayesian_fusion"]
    side = "RE" if bayes["recommended_route"] == "IS1111" else "LE"
    attempts_log = []
    last_ver = None
    final_s3 = None

    for attempt in range(max_attempts):
        payload, base_state = build_v6_payload_and_state(item, seq, side=side, use_ppo=True, attempt=attempt)
        p_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if attempt == 0:
            user_msg = (
                "请综合以下工具证据与层次贝叶斯多模态后验做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决：\n"
                + p_str
            )
        else:
            user_msg = (
                f"上一轮输出未通过确定性校验。\n"
                f"error_codes: {last_ver['error_codes'] if last_ver else []}\n"
                f"repair_hints: {last_ver['repair_hints'] if last_ver else []}\n"
                f"已更新当前推荐侧翼为 ncr_side={side}，请重新输出严格合法的最终裁决 JSON：\n"
                + p_str
            )
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
        raw_out = call_fn(msgs)
        eval_state = align_state_for_verification(item, base_state, raw_out)
        ver = verify_online(eval_state, raw_out)
        last_ver = ver
        final_s3 = eval_state.get("step3_rna_boundary")
        attempts_log.append({"attempt": attempt, "raw_output": raw_out, "verification": ver})

        if ver["passed"] or attempt == max_attempts - 1:
            break

        parsed = extract_strict_json(raw_out) or {}
        action = parsed.get("repair_action") if isinstance(parsed.get("repair_action"), dict) else {}
        if any(e in ver["error_codes"] for e in ("ERR_WRONG_FLANK", "ERR_SIDE_COORD_MISMATCH", "ERR_POOR_BRIDGE_FOLD")):
            side = action.get("ncr_side") if action.get("ncr_side") in ("LE", "RE") else ("RE" if side == "LE" else "LE")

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


def calibrate_dual_brain_thresholds_on_val60(
    local_runner: Local7BV6Runner,
    models: dict[str, Any],
    tag: str = "v6",
) -> dict[str, Any]:
    """
    严格仅在 val_internal_60 上校准 Dual-Brain 熵/KL 升级阈值，使总 API 触发率落在 20–30%（目标 ~25%）。
    """
    val_recs = load_val60_records_with_seq()
    ev, seqs = precompute_v6_evidence_from_records("val60_full", val_recs, models, run_minimap2=True)

    rows = []
    err_counter: Counter = Counter()
    correct = 0
    for r in val_recs:
        lid = str(r["locus_id"])
        item = ev[lid]
        seq = seqs[item["contig_id"]]
        tr = run_v6_llm_locus(item, seq, local_runner.generate, max_attempts=2)
        bf = item["bayesian_fusion"]
        passed = bool(tr["final_verification"]["passed"])
        pred = (tr["final_verification"].get("parsed") or {}).get("assigned_route")
        if pred == r["gt_subtype"]:
            correct += 1
        for ec in tr["attempt0_verification"].get("error_codes", []):
            err_counter[f"att0_{ec}"] += 1
        for ec in tr["final_verification"].get("error_codes", []):
            err_counter[f"final_{ec}"] += 1
        rows.append({
            "locus_id": lid,
            "entropy": float(bf["entropy_total"]),
            "modal_kl": float(bf["modal_kl"]),
            "local_failed": not passed,
            "is_error": pred != r["gt_subtype"],
        })

    # 在网格上寻找让 val60 升级率最接近 25%（且严格在 [20%, 30%] 内）且错误捕获率最高的阈值对
    best = None
    for ent_th in [0.55, 0.65, 0.72, 0.78, 0.85, 0.92, 1.00]:
        for kl_th in [0.90, 1.15, 1.40, 1.75, 2.20, 2.80, 3.50]:
            esc = [
                (x["local_failed"] or x["entropy"] >= ent_th or x["modal_kl"] >= kl_th)
                for x in rows
            ]
            rate = sum(esc) / max(len(rows), 1)
            err_cov = sum(e and x["is_error"] for e, x in zip(esc, rows)) / max(sum(x["is_error"] for x in rows), 1)
            in_band = 0.20 <= rate <= 0.30
            score = (10.0 if in_band else -abs(rate - 0.25) * 20.0) + err_cov * 3.0 - abs(rate - 0.25) * 2.0
            cand = {
                "entropy_threshold": ent_th,
                "modal_kl_threshold": kl_th,
                "val60_escalation_rate": round(rate, 4),
                "val60_error_capture_rate": round(err_cov, 4),
                "score": round(score, 4),
            }
            if best is None or cand["score"] > best["score"]:
                best = cand

    cal = {
        "n_val60": len(rows),
        "val60_local7b_acc": round(correct / max(len(rows), 1), 4),
        "val60_local7b_fail_rate": round(sum(x["local_failed"] for x in rows) / max(len(rows), 1), 4),
        "val60_error_counts": dict(err_counter),
        "selected_policy": best,
    }
    Path(f"logs/{tag}_val60_threshold_calibration.json").write_text(
        json.dumps(cal, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[{tag} Val60 Calibration]", json.dumps(cal, ensure_ascii=False, indent=2))
    return cal


def count_schema_errors(traces: list[dict[str, Any]]) -> dict[str, int]:
    c: Counter = Counter()
    for t in traces:
        for ec in (t.get("attempt0_verification") or {}).get("error_codes", []):
            if ec in ("ERR_INVALID_JSON", "ERR_MISSING_FIELDS"):
                c[f"att0_{ec}"] += 1
        for ec in (t.get("final_verification") or {}).get("error_codes", []):
            if ec in ("ERR_INVALID_JSON", "ERR_MISSING_FIELDS"):
                c[f"final_{ec}"] += 1
    return {
        "att0_ERR_INVALID_JSON": int(c["att0_ERR_INVALID_JSON"]),
        "att0_ERR_MISSING_FIELDS": int(c["att0_ERR_MISSING_FIELDS"]),
        "final_ERR_INVALID_JSON": int(c["final_ERR_INVALID_JSON"]),
        "final_ERR_MISSING_FIELDS": int(c["final_ERR_MISSING_FIELDS"]),
    }


def evaluate_frozen_dataset(
    dataset_tag: str,
    tsv_path: Path,
    fa_path: Path,
    models: dict[str, Any],
    local_runner: Local7BV6Runner,
    cloud_client: SafeDeepSeekClient,
    ent_th: float,
    kl_th: float,
    tag: str = "v6",
) -> dict[str, Any]:
    df = pd.read_csv(tsv_path, sep="\t")
    ev, seqs = get_or_build_v6_gold_evidence(dataset_tag, tsv_path, fa_path, models)
    tr_dir = Path(f"results/{tag}_traces_{dataset_tag}")
    tr_dir.mkdir(parents=True, exist_ok=True)

    def save_tr(name: str, trs: list[dict[str, Any]]) -> None:
        with (tr_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for t in trs:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")

    # 1) v6.0 No-LLM
    trs_nollm = []
    for _, row in df.iterrows():
        lid = str(row["locus_id"])
        item = ev[lid]
        trs_nollm.append(run_v6_no_llm_locus(item, seqs[item["contig_id"]]))
    save_tr("v6_0_no_llm", trs_nollm)

    # 2) v6.0 Local 7B Only
    trs_local = []
    for idx, (_, row) in enumerate(df.iterrows(), 1):
        lid = str(row["locus_id"])
        item = ev[lid]
        tr = run_v6_llm_locus(item, seqs[item["contig_id"]], local_runner.generate, max_attempts=3)
        tr["brain_used"] = "local_7b"
        trs_local.append(tr)
        if idx % 10 == 0 or idx == len(df):
            print(f"  [{dataset_tag} v6 Local 7B] {idx}/{len(df)}", flush=True)
    save_tr("v6_0_local_7b", trs_local)

    # 3) v6.0 Dual-Brain (严格使用 val60 锁定的 ent_th / kl_th)
    def cloud_call(msgs: list[dict[str, str]]) -> str:
        return cloud_client.chat(msgs, temperature=0.1, max_tokens=900)

    trs_dual = []
    n_api = 0
    for tr_loc, (_, row) in zip(trs_local, df.iterrows()):
        lid = str(row["locus_id"])
        item = ev[lid]
        bf = item["bayesian_fusion"]
        should_escalate = (
            (not tr_loc["final_verification"]["passed"])
            or float(bf["entropy_total"]) >= ent_th
            or float(bf["modal_kl"]) >= kl_th
        )
        if should_escalate:
            n_api += 1
            tr_c = run_v6_llm_locus(item, seqs[item["contig_id"]], cloud_call, max_attempts=2)
            tr_c["brain_used"] = "cloud_escalated"
            trs_dual.append(tr_c)
        else:
            tr_copy = dict(tr_loc)
            tr_copy["brain_used"] = "local_7b"
            trs_dual.append(tr_copy)
    save_tr("v6_0_dual_brain", trs_dual)
    print(f"  [{dataset_tag} v6 Dual-Brain] API escalated={n_api}/{len(df)} ({n_api/len(df):.1%})")

    res = {}
    for name, trs in [("v6_0_no_llm", trs_nollm), ("v6_0_local_7b", trs_local), ("v6_0_dual_brain", trs_dual)]:
        m = compute_v5_metrics(df, trs)
        m["schema_error_counts"] = count_schema_errors(trs)
        res[name] = m
    return res


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v6.0/v6.1 Frozen Evaluation on Layer 3 & Layer 3b")
    parser.add_argument("--adapter", default="models/deepseek_r1_7b_v6_rft_dpo")
    parser.add_argument("--min_interval", type=float, default=3.0)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--tag", default="v6")
    args = parser.parse_args()

    models = load_v6_models()
    local_runner = Local7BV6Runner(args.adapter, default_max_new_tokens=args.max_new_tokens)
    cloud_client = SafeDeepSeekClient(min_interval=args.min_interval, timeout=90.0, max_retries=6)

    cal = calibrate_dual_brain_thresholds_on_val60(local_runner, models, tag=args.tag)
    ent_th = float(cal["selected_policy"]["entropy_threshold"])
    kl_th = float(cal["selected_policy"]["modal_kl_threshold"])

    res_l3 = evaluate_frozen_dataset(
        "layer3_50",
        Path("data/gold_standard/gold_standard_50.tsv"),
        Path("data/gold_standard/gold_standard_50.fa"),
        models,
        local_runner,
        cloud_client,
        ent_th,
        kl_th,
        tag=args.tag,
    )
    res_l3b = evaluate_frozen_dataset(
        "layer3b_30",
        Path("data/gold_standard/layer3b_prospective_30.tsv"),
        Path("data/gold_standard/layer3b_prospective_30.fa"),
        models,
        local_runner,
        cloud_client,
        ent_th,
        kl_th,
        tag=args.tag,
    )
    local_runner.close()

    out = {
        "version": args.tag,
        "adapter": args.adapter,
        "max_new_tokens": args.max_new_tokens,
        "val60_calibration": cal,
        "layer3_50_iterative": res_l3,
        "layer3b_30_prospective_blind": res_l3b,
        "cloud_client_stats": cloud_client.stats(),
    }
    out_p = Path(f"results/{args.tag}_final_benchmark_summary.json")
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {args.tag} final benchmark summary -> {out_p}")


if __name__ == "__main__":
    main()
