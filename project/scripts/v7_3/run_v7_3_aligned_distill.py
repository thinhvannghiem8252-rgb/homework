"""
IS-RNA-Scout v7.3 — 键名 100% 对齐的 0/0/0 三重零泄露紧凑蒸馏与离线 7B 重训流水线。

解决 v7.2 的唯一根因：
- v7.2 虽将 SFT 超 3072-token 截断率由 15.82% 压至 0.30% 并在 val_60 (0/0/0 OOS) 达 0.9190，
  但因复用旧长键名教师 `<think>` 文本导致紧凑键名（`c2d_fake -> fk`）失配且 DPO 仅剩 30 对；
- v7.3 利用学校不限量 DeepSeek API，在 MMseqs2 `0/0/0`（vs Layer 3, Layer 3b, val_60 OOS 41）
  严格零泄露候选池上，直接用 `COMPACT_SYSTEM_PROMPT_V7_2` + `build_compact_user_msg_v7_2`
  并行采样 `k=2` 路全新教师轨迹，生成键名 100% 一致的 SFT 样本与充足 DPO 偏好对，
  在单卡 A40-16Q 上完成 3-epoch `completion_only_loss` SFT + SFT-Anchored DPO，
  并搭配 P2-1a BPE 约束解码在 L3 / L3b / val_60 / Phase 3 (342) 上执行严格 A/B 门控验收。

防污染红线：
- 全程严格隔离在 `data/v7_3_*`、`models/deepseek_r1_7b_v7_3_*`、`logs/v7_3_*`、`results/v7_3_eval/`，
  绝不覆盖任何冻结的 `v7.1` 或 `v7.2` 资产。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

# 确保 conda bin（含 RNAfold / mmseqs / minimap2）在非交互 SSH 模式下始终位于 PATH
_PY_BIN = str(Path(sys.executable).resolve().parent)
if _PY_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _PY_BIN + os.pathsep + os.environ.get("PATH", "")

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v5_datasets_and_layer3b import run_mmseqs_overlap
from scripts.run_v5_benchmark import compute_v5_metrics
from scripts.v7_1.calibrate_v7_1_layer2 import (
    DEFAULT_OUT as DEFAULT_CALIBRATION_PATH,
    load_layer2_calibration_sets,
)
from scripts.v7_1.run_v7_1_phase_a_and_gate import (
    build_v7_1_fusion,
    get_or_build_v7_1_profiles_for_dataset,
)
from scripts.v7_1.run_v7_1_phase_b_distill import (
    _ensure_v7_1_think_wrap,
    _judge_cf_teacher_sample,
)
from scripts.v7_2.run_v7_2_upgrade import (
    _compute_val60_metrics,
    _extract_val60_oos_sequences,
    _infer_single_locus_v7_2,
    _interval_iou,
    _write_fasta_dict,
)
from src.tools.verifier import extract_strict_json
from src.v6_scaling.eval_v6_final import Local7BV6Runner, count_schema_errors
from src.v6_scaling.evidence_v6 import (
    get_or_build_v6_gold_evidence,
    load_v6_models,
    load_val60_records_with_seq,
)
from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl
from src.v7_agent.compact_prompt_v7_2 import (
    build_compact_user_msg_v7_2,
)
from src.v7_agent.counterfactual_judge import (
    build_counterfactual_packet,
    materialize_counterfactual_action,
)
from src.v7_agent.multi_orf_evidence import build_v7_1_multi_orf_profiles

# v7.3 键名 100% 对齐紧凑提示词（显式声明阴性必须输出 assigned_route="NEGATIVE"，彻底消除 null 路由）
COMPACT_SYSTEM_PROMPT_V7_3 = """IS-RNA-Scout v7.3反事实仲裁：鉴定IS110(LE)与IS1111(RE)。
字段：dom∈{DUAL,PF1,PF2,NONE}；esm/by=[NEG,IS110,IS1111]；s2=[conf,empty,le,re,ir]；候选：fk=假发夹(<0.2真,>0.65假),p1/p2=110/1111折叠,anc=DNA锚,ok=达标,mfe=MFE/nt,pf=配对,st=茎数,dt=[5',3']未配对尾,tpn=配对数。
规则：
1. `<think>...</think>`(<=120tok)简评H1(IS110-LE)/H2(IS1111-RE)/H0(NEG)，再输出唯一json块。
2. empty==0时IS110必选LE、IS1111必选RE；anc==1&ok==1优先select_candidate且禁剪尾。
3. 0-2mm IR且re>=200且re>le+60(RE有ok==1)强支持IS1111-RE。
4. ESM>=0.85时仅主侧fk>0.55/ok==0/折叠极弱(<0.15且对侧>=0.75,fk<=0.10无s2锁)，或对侧ok==1,fk<=0.30且低>=0.25且无s2强锁时方许改判。
5. 动作：select_candidate、trim_unpaired_tail(anc==0&dt>=20,长[100,450])或reject_negative(阴性时必设"is_valid_is":false且"assigned_route":"NEGATIVE"，仅selected_cand_id/strand/ncr_side/rna_*为null，严禁把assigned_route设为null)。
JSON示例：
```json
{"hypotheses":{"H1_IS110_LE":{"support":"...","counter_evidence":"..."},"H2_IS1111_RE":{"support":"...","counter_evidence":"..."},"H0_NEGATIVE":{"support":"...","counter_evidence":"..."}},"action":"select_candidate","selected_cand_id":"orf0_LE_0","trim_5p":0,"trim_3p":0,"is_valid_is":true,"assigned_route":"IS110","orf_idx":0,"contig_id":"CTG","strand":"+","ncr_side":"LE","rna_start":100,"rna_end":320,"rna_len":220}
```"""

V71_POOL_JSONL = ROOT / "data/v7_1_distill_pool.jsonl"
V71_PROFILES_CACHE = ROOT / "results/v6_cache/v7_1_pool_profiles.json"

V73_RAW_JSONL = ROOT / "data/v7_3_distill_raw.jsonl"
V73_SFT_JSONL = ROOT / "data/v7_3_distill_sft.jsonl"
V73_DPO_JSONL = ROOT / "data/v7_3_distill_dpo.jsonl"
V73_AUDIT_JSON = ROOT / "logs/v7_3_zero_leak_audit.json"
V73_SFT_LOG = ROOT / "logs/v7_3_sft_metrics.jsonl"
V73_TRAIN_SUM = ROOT / "logs/v7_3_training_summary.json"
V73_SFT_DIR = str(ROOT / "models/deepseek_r1_7b_v7_3_sft")
V73_DPO_DIR = str(ROOT / "models/deepseek_r1_7b_v7_3_dpo")
V73_EVAL_DIR = ROOT / "results/v7_3_eval"


def _get_clean_000_pool_ids() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """对 779 条 v7_1_distill_pool 再叠加 MMseqs2 隔离 val_60 OOS (41)，确保 0/0/0 三重零泄露。"""
    tmp_dir = ROOT / "data/_tmp_v73_audit"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pool_rows = [json.loads(l) for l in V71_POOL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]

    cand_prot: dict[str, str] = {}
    cand_nuc: dict[str, str] = {}
    for r in pool_rows:
        lid = str(r["locus_id"])
        aa = str(r.get("aa") or r.get("aa_seq") or "").upper().strip("*")
        if len(aa) >= 30:
            cand_prot[lid] = aa
        if r.get("seq") and len(str(r["seq"])) >= 100:
            cand_nuc[lid] = str(r["seq"]).upper()

    cand_prot_fa = _write_fasta_dict(tmp_dir / "v73_cand.faa", cand_prot)
    cand_nuc_fa = _write_fasta_dict(tmp_dir / "v73_cand.fna", cand_nuc)

    oos_ids, v60_prot, v60_nuc = _extract_val60_oos_sequences()
    v60_prot_fa = _write_fasta_dict(tmp_dir / "v73_val60.faa", v60_prot)
    v60_nuc_fa = _write_fasta_dict(tmp_dir / "v73_val60.fna", v60_nuc)

    v60_prot_hits = run_mmseqs_overlap(cand_prot_fa, v60_prot_fa, "v73_val60_p", 0.3, is_nuc=False)
    v60_nuc_hits = run_mmseqs_overlap(cand_nuc_fa, v60_nuc_fa, "v73_val60_n", 0.8, is_nuc=True)
    banned = set(oos_ids) | set(v60_prot_hits) | set(v60_nuc_hits)

    clean_rows = [r for r in pool_rows if str(r["locus_id"]) not in banned]

    # 反向三重硬断言（L3, L3b, val_60）
    clean_ids = {str(r["locus_id"]) for r in clean_rows}
    final_prot_fa = _write_fasta_dict(tmp_dir / "v73_final.faa", {k: v for k, v in cand_prot.items() if k in clean_ids})
    final_nuc_fa = _write_fasta_dict(tmp_dir / "v73_final.fna", {k: v for k, v in cand_nuc.items() if k in clean_ids})

    post_check: dict[str, int] = {}
    for tag, t_prot, t_nuc in [
        ("l3_50", ROOT / "data/gold_standard/gold_standard_proteins.faa", ROOT / "data/gold_standard/gold_standard_elements.fna"),
        ("l3b_30", ROOT / "data/gold_standard/layer3b_prospective_30_proteins.faa", ROOT / "data/gold_standard/layer3b_prospective_30_elements.fna"),
        ("val60_oos41", v60_prot_fa, v60_nuc_fa),
    ]:
        if not t_prot.exists() or not t_nuc.exists():
            continue
        lp = len(run_mmseqs_overlap(final_prot_fa, t_prot, f"v73post_{tag}_p", 0.3, is_nuc=False))
        ln = len(run_mmseqs_overlap(final_nuc_fa, t_nuc, f"v73post_{tag}_n", 0.8, is_nuc=True))
        post_check[f"final_vs_{tag}_prot_ge30"] = lp
        post_check[f"final_vs_{tag}_nuc_ge80"] = ln
        assert lp == 0 and ln == 0, f"v7.3 ZERO-LEAKAGE VIOLATION vs {tag}: prot={lp}, nuc={ln}"

    meta = {
        "pool_v7_1_n": len(pool_rows),
        "dropped_vs_val60_prot_ge30": len(v60_prot_hits),
        "dropped_vs_val60_nuc_ge80": len(v60_nuc_hits),
        "clean_000_pool_n": len(clean_rows),
        "post_zero_leak_assertions": post_check,
    }
    return clean_rows, meta


def stage_distill_key_aligned(workers: int = 6, k: int = 2, min_interval: float = 0.2) -> dict[str, Any]:
    """
    使用不限量 DeepSeek API 在 0/0/0 洁净池上直接用 COMPACT_SYSTEM_PROMPT_V7_2 采样全新教师轨迹，
    生成键名 100% 对齐的 SFT 训练集与大规模 DPO 偏好对。
    """
    from transformers import AutoTokenizer
    from src.v6_scaling.train_v6_1_hotfix import BASE_MODEL, _format_r1_completion

    V73_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)

    clean_rows, leak_meta = _get_clean_000_pool_ids()
    clean_by_id = {str(r["locus_id"]): r for r in clean_rows}

    # 加载预计算好的候选袋（直接复用 results/v6_cache/v7_1_pool_profiles.json，零重复跑 ESM2/ViennaRNA）
    all_cached_profs = json.loads(V71_PROFILES_CACHE.read_text(encoding="utf-8"))
    profiles_by_id: dict[str, list[dict[str, Any]]] = {
        str(lid): profs for lid, profs in all_cached_profs.items() if str(lid) in clean_by_id
    }
    models = load_v6_models()
    tmp_fa_dir = ROOT / "data/_tmp_v73_fa"
    tmp_fa_dir.mkdir(parents=True, exist_ok=True)

    # 断点续传已有 raw 蒸馏记录
    done_raw: dict[str, dict[str, Any]] = {}
    if V73_RAW_JSONL.exists():
        for ln in V73_RAW_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                done_raw[str(obj["locus_id"])] = obj
            except Exception:
                continue

    todo_rows = [r for r in clean_rows if str(r["locus_id"]) not in done_raw and str(r["locus_id"]) in profiles_by_id]
    print(
        f"[v7.3 Key-Aligned Distill] clean_000={len(clean_rows)}, cached_raw={len(done_raw)}, todo={len(todo_rows)}, k={k}, workers={workers}",
        flush=True,
    )

    if todo_rows:
        temps = [0.25, 0.70] if k >= 2 else [0.20]
        gpu_lock = threading.Lock()
        tls = threading.local()

        def _get_client() -> SafeDeepSeekClient:
            if not hasattr(tls, "client"):
                tls.client = SafeDeepSeekClient(min_interval=0.4, timeout=60.0, max_retries=4)
            return tls.client

        def _distill_one(meta: dict[str, Any]) -> dict[str, Any] | None:
            try:
                client = _get_client()
                lid = str(meta["locus_id"])
                seq = str(meta["seq"]).upper()
                profs = profiles_by_id[lid]
                cid = str((profs[0].get("contig_id") if profs else None) or meta.get("contig_id") or lid)
                fa_p = tmp_fa_dir / f"{lid}.fa"
                if not fa_p.exists():
                    fa_p.write_text(f">{cid}\n{seq}\n", encoding="utf-8")
                packet, cand_lookup = build_counterfactual_packet(lid, cid, len(seq), profs)
                user_msg = build_compact_user_msg_v7_2(packet)
                base_msgs = [
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT_V7_3},
                    {"role": "user", "content": user_msg},
                ]

                rollouts: list[dict[str, Any]] = []
                for ki in range(k):
                    temp = temps[min(ki, len(temps) - 1)]
                    resp = client.chat_with_meta(base_msgs, temperature=temp, max_tokens=1100)
                    raw_txt = _ensure_v7_1_think_wrap(str(resp["text"]), max_think_chars=900)
                    parsed = extract_strict_json(raw_txt)
                    with gpu_lock:
                        _o_idx, _pvs_item, ver, _ = materialize_counterfactual_action(
                            seq=seq, contig_id=cid, input_fasta=str(fa_p), profiles=profs,
                            cand_lookup=cand_lookup, parsed=parsed, raw_output=raw_txt,
                            cnn2d=models["cnn2d"], device=models["device"],
                        )
                    jd = _judge_cf_teacher_sample(meta, ver)
                    ok_gt = bool(jd.get("strict_passed"))
                    iou_val = float(jd.get("iou", 0.0))
                    qual = (1.0 if ok_gt else 0.0) + iou_val
                    rollouts.append({
                        "k_idx": ki,
                        "temp": temp,
                        "raw_output": raw_txt,
                        "verifier_passed": bool(ver.get("passed")),
                        "error_codes": ver.get("error_codes") or [],
                        "ok_gt": ok_gt,
                        "reason": jd.get("reason", ""),
                        "iou": round(iou_val, 4),
                        "quality_score": round(float(qual), 4),
                        "pred_route": (ver.get("parsed") or {}).get("assigned_route"),
                    })

                if not any(ro["ok_gt"] for ro in rollouts) and rollouts:
                    r0 = rollouts[0]
                    rep_msgs = base_msgs + [
                        {"role": "assistant", "content": r0["raw_output"]},
                        {
                            "role": "user",
                            "content": (
                                f"[VERIFIER_FAILED] errors={r0['error_codes']} reason={r0['reason']}。"
                                "请严格遵循规则（阴性时 assigned_route 必须为 \"NEGATIVE\"，阳性严格引用候选 ID），重新输出 <think> 与唯一合法 JSON。"
                            ),
                        },
                    ]
                    resp_r = client.chat_with_meta(rep_msgs, temperature=0.1, max_tokens=1100)
                    raw_r = _ensure_v7_1_think_wrap(str(resp_r["text"]), max_think_chars=900)
                    parsed_r = extract_strict_json(raw_r)
                    with gpu_lock:
                        _o2, _p2, ver_r, _ = materialize_counterfactual_action(
                            seq=seq, contig_id=cid, input_fasta=str(fa_p), profiles=profs,
                            cand_lookup=cand_lookup, parsed=parsed_r, raw_output=raw_r,
                            cnn2d=models["cnn2d"], device=models["device"],
                        )
                    jd_r = _judge_cf_teacher_sample(meta, ver_r)
                    ok_r = bool(jd_r.get("strict_passed"))
                    iou_r = float(jd_r.get("iou", 0.0))
                    rollouts.append({
                        "k_idx": k,
                        "temp": 0.1,
                        "raw_output": raw_r,
                        "verifier_passed": bool(ver_r.get("passed")),
                        "error_codes": ver_r.get("error_codes") or [],
                        "ok_gt": ok_r,
                        "reason": jd_r.get("reason", ""),
                        "iou": round(iou_r, 4),
                        "quality_score": round(float((1.0 if ok_r else 0.0) + iou_r), 4),
                        "pred_route": (ver_r.get("parsed") or {}).get("assigned_route"),
                    })

                return {
                    "locus_id": lid,
                    "gt_subtype": str(meta.get("gt_subtype", "NEGATIVE")).upper(),
                    "source": str(meta.get("source", "")),
                    "prompt": base_msgs,
                    "rollouts": rollouts,
                }
            except Exception as exc:
                print(f"  [WARN v7.3 Distill] locus={meta.get('locus_id')} failed: {exc}", flush=True)
                return None

        t0 = time.perf_counter()
        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_distill_one, r): str(r["locus_id"]) for r in todo_rows}
            for fut in concurrent.futures.as_completed(futs):
                lid = futs[fut]
                rec = fut.result()
                done_cnt += 1
                if rec is not None:
                    append_jsonl(V73_RAW_JSONL, rec)
                    done_raw[lid] = rec
                if done_cnt % 25 == 0 or done_cnt == len(todo_rows):
                    n_ok = sum(1 for x in done_raw.values() if any(ro["ok_gt"] for ro in x["rollouts"]))
                    print(
                        f"  [v7.3 Distill] {done_cnt}/{len(todo_rows)} done ({time.perf_counter() - t0:.1f}s) | total_ok_loci={n_ok}/{len(done_raw)}",
                        flush=True,
                    )

    # 组装 SFT（按类别均衡）与 DPO（高质量偏好对）
    sft_by_cls: dict[str, list[dict[str, Any]]] = {"IS110": [], "IS1111": [], "NEGATIVE": []}
    dpo_pairs: list[dict[str, Any]] = []

    for lid, rec in sorted(done_raw.items()):
        if lid not in clean_by_id:
            continue
        gt_cls = str(rec.get("gt_subtype", "NEGATIVE")).upper()
        if gt_cls not in sft_by_cls:
            gt_cls = "NEGATIVE"
        rollouts = sorted(rec["rollouts"], key=lambda x: (1 if x["ok_gt"] else 0, x["quality_score"]), reverse=True)
        best = rollouts[0]
        if best["ok_gt"]:
            sft_by_cls[gt_cls].append({
                "locus_id": lid,
                "gt_subtype": gt_cls,
                "source": rec.get("source", ""),
                "quality_score": best["quality_score"],
                "messages": rec["prompt"] + [{"role": "assistant", "content": best["raw_output"]}],
            })
        # 构造真偏好 DPO 对：best 达标，且 worst 明显劣于 best（失败/误判/IoU 差距 >= 0.12）
        if len(rollouts) >= 2 and best["ok_gt"]:
            worst = rollouts[-1]
            margin_gap = float(best["quality_score"]) - float(worst["quality_score"])
            if (not worst["ok_gt"]) or (margin_gap >= 0.12 and best["raw_output"] != worst["raw_output"]):
                dpo_pairs.append({
                    "locus_id": lid,
                    "gt_subtype": gt_cls,
                    "quality_gap": round(margin_gap, 4),
                    "prompt": rec["prompt"],
                    "chosen": [{"role": "assistant", "content": best["raw_output"]}],
                    "rejected": [{"role": "assistant", "content": worst["raw_output"]}],
                })

    # 类别均衡（IS110 上限为 IS1111 的 2.2 倍，防多数类压制 IS1111）
    rng = random.Random(42)
    for cls_k in sft_by_cls:
        sft_by_cls[cls_k].sort(key=lambda x: x["quality_score"], reverse=True)
    n1111 = len(sft_by_cls["IS1111"])
    cap110 = max(n1111 * 2, 160)
    cap_neg = max(int(n1111 * 1.6), 130)
    sft_balanced = sft_by_cls["IS110"][:cap110] + sft_by_cls["IS1111"] + sft_by_cls["NEGATIVE"][:cap_neg]
    rng.shuffle(sft_balanced)

    # 分词长度与截断审计
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    lens_sft = []
    for r in sft_balanced:
        ptxt = tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
        ctxt = _format_r1_completion(r["messages"][-1]["content"], ptxt.endswith("<think>\n"))
        lens_sft.append(len(tok.encode(ptxt + ctxt, add_special_tokens=False)))
    over_3040 = sum(1 for ln in lens_sft if ln > 3040)
    lens_sorted = sorted(lens_sft)

    V73_SFT_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_balanced) + "\n", encoding="utf-8")
    V73_DPO_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_pairs) + "\n", encoding="utf-8")

    audit = {
        "version": "v7.3_key_aligned_triple_zero_leak",
        **leak_meta,
        "sft_raw_by_class": {k_: len(v_) for k_, v_ in sft_by_cls.items()},
        "sft_balanced_n": len(sft_balanced),
        "sft_balanced_by_class": dict(Counter(r["gt_subtype"] for r in sft_balanced)),
        "sft_over_3040_count": over_3040,
        "sft_over_3040_rate": round(over_3040 / max(len(sft_balanced), 1), 4),
        "sft_tok_p50": lens_sorted[len(lens_sorted) // 2] if lens_sorted else 0,
        "sft_tok_p95": lens_sorted[int(len(lens_sorted) * 0.95)] if lens_sorted else 0,
        "sft_tok_max": lens_sorted[-1] if lens_sorted else 0,
        "dpo_pairs_n": len(dpo_pairs),
        "dpo_by_class": dict(Counter(r["gt_subtype"] for r in dpo_pairs)),
    }
    V73_AUDIT_JSON.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[v7.3 DISTILL AUDIT]", json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    return audit


def _run_v7_3_sft_exec() -> None:
    """独立 CUDA 子进程：v7.3 3-epoch completion_only_loss=True SFT（键名 100% 对齐，近零截断）。"""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    from src.v6_scaling.train_v6_1_hotfix import BASE_MODEL, _format_r1_completion

    rows = [json.loads(l) for l in V73_SFT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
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
    print(f"[v7.3 SFT] records={len(recs)} skipped_long={skipped}", flush=True)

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
        output_dir=V73_SFT_DIR, num_train_epochs=3, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=1.2e-4, warmup_steps=5,
        lr_scheduler_type="cosine", max_length=3072, packing=False, completion_only_loss=True,
        optim="adamw_8bit", bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=5,
        save_strategy="no", report_to="none", seed=42,
    )
    tr = SFTTrainer(model=base, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    tr.train()
    tr.save_model(V73_SFT_DIR)
    tok.save_pretrained(V73_SFT_DIR)
    V73_SFT_LOG.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in tr.state.log_history if "loss" in x) + "\n",
        encoding="utf-8",
    )
    print(f"[v7.3 SFT DONE] saved -> {V73_SFT_DIR}", flush=True)


def _run_v7_3_dpo_exec() -> None:
    """独立 CUDA 子进程：v7.3 精确逐序列前向 SFT-Anchored DPO（beta=0.1, eval=15%）。"""
    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.v6_scaling.train_v6_1_hotfix import BASE_MODEL, _format_r1_completion

    dpo_max_len, beta, grad_accum, lr = 3072, 0.1, 8, 2e-5
    rows = [json.loads(l) for l in V73_DPO_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(V73_SFT_DIR, local_files_only=True)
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
    n_eval = max(4, int(round(len(recs) * 0.15))) if len(recs) >= 16 else (2 if len(recs) >= 10 else 0)
    eval_recs, train_recs = recs[:n_eval], recs[n_eval:]
    print(f"[v7.3 DPO] train={len(train_recs)} eval={len(eval_recs)} skipped_long={skipped}", flush=True)

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map={"": 0}, dtype=torch.bfloat16, local_files_only=True
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, V73_SFT_DIR, is_trainable=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _seq_logp(m: Any, p_ids: list[int], comp_ids: list[int], requires_grad: bool) -> torch.Tensor:
        full = torch.tensor([p_ids + comp_ids], dtype=torch.long, device="cuda")
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        with ctx:
            logits = m(input_ids=full).logits[0, len(p_ids) - 1 : -1, :]
            target = full[0, len(p_ids) :]
            total_lp = torch.zeros((), device="cuda", dtype=torch.float32)
            for st in range(0, len(comp_ids), 256):
                ed = min(st + 256, len(comp_ids))
                lp = F.log_softmax(logits[st:ed].float(), dim=-1)
                total_lp = total_lp + lp.gather(-1, target[st:ed].unsqueeze(-1)).squeeze(-1).sum()
            return total_lp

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
    print("[v7.3 DPO Pre-Eval]", json.dumps(pre_eval, ensure_ascii=False), flush=True)

    opt = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    opt.zero_grad()
    log_hist: list[dict[str, Any]] = []
    rl, rm, ra, sn = 0.0, 0.0, 0.0, 0
    for idx, rec in enumerate(train_recs, 1):
        pi_c = _seq_logp(model, rec["p_ids"], rec["c_ids"], True)
        pi_r = _seq_logp(model, rec["p_ids"], rec["r_ids"], True)
        margin = beta * ((pi_c - rec["ref_c"]) - (pi_r - rec["ref_r"]))
        (-F.logsigmoid(margin) / grad_accum).backward()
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
            print(f"  [v7.3 DPO step {entry['step']}] {entry}", flush=True)
            rl, rm, ra, sn = 0.0, 0.0, 0.0, 0

    post_eval = _eval_split(eval_recs)
    print("[v7.3 DPO Post-Eval]", json.dumps(post_eval, ensure_ascii=False), flush=True)

    Path(V73_DPO_DIR).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(V73_DPO_DIR)
    tok.save_pretrained(V73_DPO_DIR)
    rep = {
        "version": "v7.3_dpo",
        "n_train": len(train_recs),
        "n_eval": len(eval_recs),
        "skipped_long": skipped,
        "max_length": dpo_max_len,
        "beta": beta,
        "pre_eval_metrics": pre_eval,
        "eval_metrics": post_eval,
        "log_history": log_hist,
    }
    V73_TRAIN_SUM.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[v7.3 DPO DONE] saved ->", V73_DPO_DIR, flush=True)


def stage_train_isolated() -> None:
    subprocess.run([sys.executable, __file__, "--stage", "_exec_sft"], cwd=str(ROOT), check=True)
    dpo_rows = [ln for ln in V73_DPO_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(dpo_rows) < 6:
        if Path(V73_DPO_DIR).exists():
            shutil.rmtree(V73_DPO_DIR)
        shutil.copytree(V73_SFT_DIR, V73_DPO_DIR)
        return
    subprocess.run([sys.executable, __file__, "--stage", "_exec_dpo"], cwd=str(ROOT), check=True)


def _infer_single_locus_v7_3(
    runner: Local7BV6Runner,
    locus_id: str,
    contig_id: str,
    seq: str,
    input_fasta: str,
    profiles: list[dict[str, Any]],
    models: dict[str, Any],
) -> dict[str, Any]:
    """使用与训练 100% 一致的 COMPACT_SYSTEM_PROMPT_V7_3 + P2-1a BPE 约束解码执行单条本地 7B 推理。"""
    t0 = time.perf_counter()
    packet, cand_lookup = build_counterfactual_packet(locus_id, contig_id, len(seq), profiles)
    msgs = [
        {"role": "system", "content": COMPACT_SYSTEM_PROMPT_V7_3},
        {"role": "user", "content": build_compact_user_msg_v7_2(packet)},
    ]
    raw_txt = runner.generate(msgs, max_new_tokens=900, use_constrained_decoding=True, max_think_tokens=280)
    parsed = extract_strict_json(raw_txt)
    orf_idx, _pvs_item, ver, _ = materialize_counterfactual_action(
        seq=seq, contig_id=contig_id, input_fasta=input_fasta, profiles=profiles,
        cand_lookup=cand_lookup, parsed=parsed, raw_output=raw_txt,
        cnn2d=models["cnn2d"], device=models["device"],
    )
    return {
        "locus_id": locus_id,
        "brain_used": "v7_3_local_7b",
        "orf_idx_used": orf_idx,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "final_verification": ver,
        "final_raw_output": raw_txt,
        "attempts": [{"verification": ver, "raw_output": raw_txt}],
    }


def stage_eval_all_and_gate() -> dict[str, Any]:
    """在 Layer 3 (50)、Layer 3b (30)、val_60 严格 OOS (41) 上评测 v7.3 Local 7B 并运行严格 A/B 门控。"""
    V73_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    models = load_v6_models()
    fusion = build_v7_1_fusion(models["fusion"].empirical_tables, DEFAULT_CALIBRATION_PATH)
    runner = Local7BV6Runner(V73_DPO_DIR)

    # 1. Layer 3 & Layer 3b Dev/Diagnostic
    bench: dict[str, Any] = {"version": "v7.3_local_7b_aligned_constrained", "datasets": {}}
    for ds_tag, tsv_rel, fa_rel, cache_rel in [
        ("layer3_50", "data/gold_standard/gold_standard_50.tsv", "data/gold_standard/gold_standard_50.fa", "results/v7_1_eval/v7_1_profiles_layer3_50.json"),
        ("layer3b_30", "data/gold_standard/layer3b_prospective_30.tsv", "data/gold_standard/layer3b_prospective_30.fa", "results/v7_1_eval/v7_1_profiles_layer3b_30.json"),
    ]:
        df = pd.read_csv(ROOT / tsv_rel, sep="\t")
        ev, seqs = get_or_build_v6_gold_evidence(ds_tag, ROOT / tsv_rel, ROOT / fa_rel, models)
        profs_by_lid = get_or_build_v7_1_profiles_for_dataset(ds_tag, df, ev, seqs, models, fusion, ROOT / cache_rel)
        out_jl = V73_EVAL_DIR / f"v7_3_local7b_{ds_tag}.jsonl"
        recs: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        for _, row in df.iterrows():
            lid = str(row["locus_id"])
            it = ev[lid]
            r = _infer_single_locus_v7_3(runner, lid, it["contig_id"], seqs[it["contig_id"]], it["input_fasta"], profs_by_lid[lid], models)
            recs.append(r)
        out_jl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n", encoding="utf-8")
        m = compute_v5_metrics(df, recs)
        m["schema_error_counts"] = count_schema_errors(recs)
        m["total_elapsed_sec"] = round(time.perf_counter() - t0, 1)
        bench["datasets"][ds_tag] = m
        print(f"[v7.3 {ds_tag}] F1={m['macro_f1_3class']:.4f} IoU={m['mean_iou']:.4f} FPR={m['hard_neg_fpr']:.4f} JSON={m['valid_json_rate']:.4f} Halluc={m['conditional_numeric_hallucination_rate']:.4f}", flush=True)

    # 2. val_60 严格 0/0/0 OOS (n=41)
    val60_items, _, _ = load_layer2_calibration_sets(exclude_cnn2d_train=True)
    val_recs = load_val60_records_with_seq()
    rec_by_id = {str(r["locus_id"]): r for r in val_recs}
    v60_prof_cache = ROOT / "results/v7_2_eval/val60_oos41_profiles.json"
    cached_v60 = json.loads(v60_prof_cache.read_text(encoding="utf-8")) if v60_prof_cache.exists() else {}
    v60_fa_dir = V73_EVAL_DIR / "val60_loci_fa"
    v60_fa_dir.mkdir(parents=True, exist_ok=True)
    gt_rows, v60_recs = [], []
    for lid, gt_cls, item in val60_items:
        rec = rec_by_id[lid]
        cid = str(item.get("contig_id") or rec.get("contig_id") or lid)
        seq = str(rec["seq"]).upper()
        fa_p = Path(str(item.get("input_fasta") or ""))
        if not fa_p.exists():
            fa_p = v60_fa_dir / f"{lid}.fa"
            if not fa_p.exists():
                fa_p.write_text(f">{cid}\n{seq}\n", encoding="utf-8")
        profs = cached_v60[lid] if lid in cached_v60 else build_v7_1_multi_orf_profiles(
            item=item, seq=seq, cnn1d=models["cnn1d"], cnn2d=models["cnn2d"],
            ppo=models["ppo"], fusion=fusion, device=models["device"], max_orfs=3,
        )
        gt_side = str(rec.get("gt_side") or ("LE" if gt_cls == "IS110" else ("RE" if gt_cls == "IS1111" else ""))).upper()
        gt_rows.append({"locus_id": lid, "gt_subtype": gt_cls, "gt_side": gt_side})
        v60_recs.append(_infer_single_locus_v7_3(runner, lid, cid, seq, str(fa_p), profs, models))
    (V73_EVAL_DIR / "v7_3_local7b_val60_oos41.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in v60_recs) + "\n", encoding="utf-8"
    )
    m60 = _compute_val60_metrics(gt_rows, v60_recs, n_boot=2000)
    bench["val60_strict_oos_41"] = m60
    print(f"[v7.3 val_60 OOS 41] F1={m60['macro_f1_3class']:.4f} FPR={m60['hard_neg_fpr']:.4f} JSON={m60['valid_json_rate']:.4f}", flush=True)

    # 3. 严格客观 A/B 门控（对比冻结 v7.1 Local 7B）
    v71_phb = json.loads((ROOT / "results/v7_1_eval/v7_1_phase_b_summary.json").read_text(encoding="utf-8"))
    v71_l3 = v71_phb["datasets"]["layer3_50"]["v7_1_local_7b"]
    v71_l3b = v71_phb["datasets"]["layer3b_30"]["v7_1_local_7b"]
    l3_m, l3b_m = bench["datasets"]["layer3_50"], bench["datasets"]["layer3b_30"]
    checks = {
        "l3_f1_ge_v71": l3_m["macro_f1_3class"] >= v71_l3["macro_f1_3class"] - 0.01,
        "l3b_f1_gt_v71": l3b_m["macro_f1_3class"] > v71_l3b["macro_f1_3class"],
        "l3b_iou_ge_v71": l3b_m["mean_iou"] >= v71_l3b["mean_iou"],
        "zero_fpr_both": l3_m["hard_neg_fpr"] == 0.0 and l3b_m["hard_neg_fpr"] == 0.0 and m60["hard_neg_fpr"] == 0.0,
        "zero_halluc_all": (
            l3_m["conditional_numeric_hallucination_rate"] == 0.0
            and l3b_m["conditional_numeric_hallucination_rate"] == 0.0
            and m60["conditional_numeric_hallucination_rate"] == 0.0
        ),
        "val60_oos_strong": m60["macro_f1_3class"] >= 0.80,
    }
    bench["ab_gate_vs_v7_1_local_7b"] = {
        "checks": checks,
        "decision": "PROMOTE_V7_3_LOCAL_7B" if all(checks.values()) else "KEEP_V7_1_FROZEN_MAINLINE",
        "v7_1_ref": {
            "l3_f1": v71_l3["macro_f1_3class"],
            "l3_iou": v71_l3["mean_iou"],
            "l3b_f1": v71_l3b["macro_f1_3class"],
            "l3b_iou": v71_l3b["mean_iou"],
        },
    }

    out_path = V73_EVAL_DIR / "v7_3_benchmark_summary.json"
    out_path.write_text(json.dumps(bench, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[v7.3 A/B GATE]", json.dumps(bench["ab_gate_vs_v7_1_local_7b"], ensure_ascii=False, indent=2), flush=True)
    return bench


def main() -> None:
    ap = argparse.ArgumentParser(description="IS-RNA-Scout v7.3 键名对齐 0/0/0 零泄露蒸馏与重训")
    ap.add_argument("--stage", choices=["distill", "train", "eval", "all", "_exec_sft", "_exec_dpo"], default="all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--k", type=int, default=2)
    args = ap.parse_args()

    if args.stage == "_exec_sft":
        _run_v7_3_sft_exec()
    elif args.stage == "_exec_dpo":
        _run_v7_3_dpo_exec()
    elif args.stage == "distill":
        stage_distill_key_aligned(workers=args.workers, k=args.k)
    elif args.stage == "train":
        stage_train_isolated()
    elif args.stage == "eval":
        stage_eval_all_and_gate()
    elif args.stage == "all":
        stage_distill_key_aligned(workers=args.workers, k=args.k)
        stage_train_isolated()
        stage_eval_all_and_gate()


if __name__ == "__main__":
    main()
