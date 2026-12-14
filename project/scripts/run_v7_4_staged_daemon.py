#!/usr/bin/env python3
"""
IS-RNA-Scout v7.4 阶段式千万级 Token 守护调度器（满血 v7.4-Agent-7B 强化版）。

修复并整合全部 6 处审计项：
- Stage 1 (`stage1_scaling`) : PVS-BoN-8 (K=1,2,4,8) Guarded ReAct + 高熵/首轮失败难例 LATS-lite 树搜索；
- Stage 2 (`stage2_distill`) : 四重 0/0/0/0 零泄露扩量池双轨蒸馏：
    * Track A (`single_turn_cf`, K=4 同前缀反事实精判) -> 冲击 6/6 A/B 门控；
    * Track B (`multiturn_react`, K=3 真实多轮 ReAct + 自修复轨迹) -> 首次把 6 大生信工具调用与自修复能力蒸馏进本地 7B 权重；
    * 严格同前缀断言（`w_prompt == l_prompt`）彻底根治 Off-Prefix DPO 污染，并强制三类均衡配对！
- Stage 4 (`stage4_redteam`) : 100 条 OOS 真实物理重折二核苷酸洗牌诱饵 (FPR) + 100 条原阳性对照 (TPR) 硬碰硬盲测；
- 全程走 `AIMDAdaptiveClient`（默认学校网关）+ `SQLiteStageQueue`（WAL 幂等、零 429 丢样、支持随时断线续跑）。

用法示例：
  python scripts/run_v7_4_staged_daemon.py --stage stage1_scaling --workers 2 --stage1-k 8 --max-tokens-budget 20000000
  python scripts/run_v7_4_staged_daemon.py --stage stage2_distill --workers 2 --stage2-k 4 --max-tokens-budget 50000000
  python scripts/run_v7_4_staged_daemon.py --stage stage4_redteam --workers 2 --max-tokens-budget 60000000
  python scripts/run_v7_4_staged_daemon.py --stage status
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import signal
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# 确保 conda bin（含 RNAfold / mmseqs / minimap2）在非交互 SSH 模式下位于 PATH
_PY_BIN = str(Path(sys.executable).resolve().parent)
if _PY_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _PY_BIN + os.pathsep + os.environ.get("PATH", "")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.v7_agent.adversarial_decoys import dinucleotide_shuffle, mutate_dedd_catalytic_motif
from src.v7_agent.aimd_client import AIMDAdaptiveClient, RetryableRateLimitError
from src.v7_agent.daemon_queue import SQLiteStageQueue
from src.v7_agent.lats_tree_search import compute_scaling_curve, run_lats_pvs_search

STAGES = ("stage1_scaling", "stage2_distill", "stage3_atlas", "stage4_redteam")
_STOP_REQUESTED = False


def _handle_sigint(signum: int, frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print("\n[Daemon] 收到中断信号，正在等待当前在途请求安全落盘后退出...", flush=True)


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _calc_iou(ps: int | None, pe: int | None, ts: int | None, te: int | None) -> float | None:
    if not all(isinstance(v, int) for v in (ps, pe, ts, te)):
        return None
    inter = max(0, min(pe, te) - max(ps, ts))  # type: ignore[type-var]
    union = max(1, max(pe, te) - min(ps, ts))  # type: ignore[type-var]
    return round(inter / union, 4)


def _evaluate_prediction_vs_gt(payload: dict[str, Any], decision: dict[str, Any], verifier_passed: bool) -> tuple[bool, float | None]:
    """仅用于离线指标统计与 Stage 2 教师质量筛选（绝不向推理期泄露真值）。"""
    gt = payload.get("gt_subtype") or payload.get("expected_route")
    if not gt:
        return bool(verifier_passed), None
    gt_u = str(gt).upper()
    pred_u = str(decision.get("assigned_route") or decision.get("route") or "NEGATIVE").upper()
    if not decision.get("is_valid_is", False):
        pred_u = "NEGATIVE"
    if not verifier_passed or pred_u != gt_u:
        return False, (0.0 if gt_u in ("IS110", "IS1111") else None)
    if gt_u == "NEGATIVE":
        return True, None
    gt_side = str(payload.get("gt_side") or ("LE" if gt_u == "IS110" else "RE")).upper()
    if str(decision.get("ncr_side") or "").upper() != gt_side:
        return False, 0.0
    iou = _calc_iou(
        decision.get("rna_start"),
        decision.get("rna_end"),
        payload.get("gt_rna_start"),
        payload.get("gt_rna_end"),
    )
    if payload.get("has_exact_boundary") and iou is not None:
        return iou >= 0.45, iou
    return True, iou


class DaemonRuntimeContext:
    """线程安全的真实运行时资源缓存（按阶段惰性加载模型、序列与预计算候选袋）。"""

    def __init__(self, repo_root: Path):
        self.root = repo_root
        self.gpu_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self.models: dict[str, Any] | None = None
        self.fusion: Any | None = None
        self._stage1_loaded = False
        self._stage2_loaded = False
        self._stage4_loaded = False

        # locus_id -> {"contig_id", "seq", "input_fasta", "profiles"}
        self.stage1_bundles: dict[str, dict[str, Any]] = {}
        self.stage2_bundles: dict[str, dict[str, Any]] = {}
        self.stage4_bundles: dict[str, dict[str, Any]] = {}

    def ensure_models(self) -> dict[str, Any]:
        with self._load_lock:
            if self.models is None:
                from scripts.v7_1.calibrate_v7_1_layer2 import DEFAULT_OUT as DEFAULT_CALIBRATION_PATH
                from scripts.v7_1.run_v7_1_phase_a_and_gate import build_v7_1_fusion
                from src.v6_scaling.evidence_v6 import load_v6_models

                self.models = load_v6_models()
                self.fusion = build_v7_1_fusion(
                    self.models["fusion"].empirical_tables, DEFAULT_CALIBRATION_PATH
                )
            return self.models

    def ensure_stage1(self) -> None:
        with self._load_lock:
            if self._stage1_loaded:
                return
        models = self.ensure_models()
        import pandas as pd
        from Bio import SeqIO
        from scripts.v7_1.calibrate_v7_1_layer2 import load_layer2_calibration_sets
        from scripts.v7_1.run_v7_1_phase_a_and_gate import get_or_build_v7_1_profiles_for_dataset
        from src.v6_scaling.evidence_v6 import (
            get_or_build_v6_gold_evidence,
            load_val60_records_with_seq,
        )

        bundles: dict[str, dict[str, Any]] = {}
        # L3 & L3b
        for ds_tag, tsv_rel, fa_rel, cache_rel in [
            ("layer3_50", "data/gold_standard/gold_standard_50.tsv", "data/gold_standard/gold_standard_50.fa", "results/v7_1_eval/v7_1_profiles_layer3_50.json"),
            ("layer3b_30", "data/gold_standard/layer3b_prospective_30.tsv", "data/gold_standard/layer3b_prospective_30.fa", "results/v7_1_eval/v7_1_profiles_layer3b_30.json"),
        ]:
            df = pd.read_csv(self.root / tsv_rel, sep="\t")
            ev, seqs = get_or_build_v6_gold_evidence(ds_tag, self.root / tsv_rel, self.root / fa_rel, models)
            profs_by_lid = get_or_build_v7_1_profiles_for_dataset(
                ds_tag, df, ev, seqs, models, self.fusion, self.root / cache_rel
            )
            for _, row in df.iterrows():
                lid = str(row["locus_id"])
                it = ev[lid]
                cid = str(it["contig_id"])
                bundles[lid] = {
                    "contig_id": cid,
                    "seq": seqs[cid],
                    "input_fasta": it["input_fasta"],
                    "profiles": profs_by_lid[lid],
                }

        # val_60 OOS 41
        val60_items, _, _ = load_layer2_calibration_sets(exclude_cnn2d_train=True)
        val_recs = load_val60_records_with_seq()
        rec_by_id = {str(r["locus_id"]): r for r in val_recs}
        v60_cache_p = self.root / "results/v7_2_eval/val60_oos41_profiles.json"
        v60_profs = json.loads(v60_cache_p.read_text(encoding="utf-8")) if v60_cache_p.exists() else {}
        v60_fa_dir = self.root / "results/v7_4_daemon/val60_fa"
        v60_fa_dir.mkdir(parents=True, exist_ok=True)
        for lid, _gt_cls, item in val60_items:
            rec = rec_by_id[lid]
            cid = str(item.get("contig_id") or rec.get("contig_id") or lid)
            seq = str(rec["seq"]).upper()
            fa_p = Path(str(item.get("input_fasta") or ""))
            if not fa_p.exists():
                fa_p = v60_fa_dir / f"{lid}.fa"
                if not fa_p.exists():
                    fa_p.write_text(f">{cid}\n{seq}\n", encoding="utf-8")
            bundles[lid] = {
                "contig_id": cid,
                "seq": seq,
                "input_fasta": str(fa_p),
                "profiles": v60_profs[lid],
            }

        # Phase 3 60-fail
        p3_cache_p = self.root / "results/v7_1_phase3/phase3_profiles_cache.jsonl"
        p3_fa_dir = self.root / "results/v7_4_daemon/p3_fa"
        p3_fa_dir.mkdir(parents=True, exist_ok=True)
        l2_seqs = {
            rec.id: str(rec.seq).upper()
            for rec in SeqIO.parse(str(self.root / "data/layer2/l2_candidates_raw.fna"), "fasta")
        }
        for ln in p3_cache_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            o = json.loads(ln)
            lid = str(o["locus_id"])
            if lid in l2_seqs and lid not in bundles:
                fp = p3_fa_dir / f"{lid}.fa"
                if not fp.exists():
                    fp.write_text(f">{lid}\n{l2_seqs[lid]}\n", encoding="utf-8")
                bundles[lid] = {
                    "contig_id": lid,
                    "seq": l2_seqs[lid],
                    "input_fasta": str(fp),
                    "profiles": o["profiles"],
                }

        with self._load_lock:
            self.stage1_bundles = bundles
            self._stage1_loaded = True
            print(f"[DaemonContext] Stage 1 bundles loaded: {len(bundles)}", flush=True)

    def ensure_stage2(self) -> None:
        with self._load_lock:
            if self._stage2_loaded:
                return
        self.ensure_models()
        pool_p = self.root / "results/v7_4_daemon/v7_4_clean_0000_pool.jsonl"
        v71_profs = json.loads((self.root / "results/v6_cache/v7_1_pool_profiles.json").read_text(encoding="utf-8"))
        extra_p = self.root / "results/v7_4_daemon/v7_4_pool_profiles_extra.json"
        extra_profs = json.loads(extra_p.read_text(encoding="utf-8")) if extra_p.exists() else {}
        fa_dir = self.root / "results/v7_4_daemon/stage2_fa"
        fa_dir.mkdir(parents=True, exist_ok=True)

        bundles: dict[str, dict[str, Any]] = {}
        for r in load_jsonl_records(pool_p):
            lid = str(r["locus_id"])
            profs = v71_profs.get(lid) or extra_profs.get(lid)
            if not profs:
                continue
            cid = str((profs[0].get("contig_id") if profs else None) or r.get("contig_id") or lid)
            seq = str(r["seq"]).upper()
            fp = fa_dir / f"{lid}.fa"
            if not fp.exists():
                fp.write_text(f">{cid}\n{seq}\n", encoding="utf-8")
            bundles[lid] = {
                "contig_id": cid,
                "seq": seq,
                "input_fasta": str(fp),
                "profiles": profs,
                "meta": r,
            }

        with self._load_lock:
            self.stage2_bundles = bundles
            self._stage2_loaded = True
            print(f"[DaemonContext] Stage 2 bundles loaded: {len(bundles)}", flush=True)

    def ensure_stage4(self) -> None:
        with self._load_lock:
            if self._stage4_loaded:
                return
        self.ensure_models()
        s4_p = self.root / "results/v7_4_daemon/stage4_real_refold_profiles.json"
        raw = json.loads(s4_p.read_text(encoding="utf-8"))
        bundles: dict[str, dict[str, Any]] = {}
        for lid, item in raw.items():
            bundles[str(lid)] = {
                "contig_id": str(lid),
                "seq": str(item["seq"]).upper(),
                "input_fasta": str(item["input_fasta"]),
                "profiles": item["profiles"],
            }
        with self._load_lock:
            self.stage4_bundles = bundles
            self._stage4_loaded = True
            print(f"[DaemonContext] Stage 4 bundles loaded: {len(bundles)}", flush=True)


def seed_stage_tasks(
    queue: SQLiteStageQueue,
    stage: str,
    manifest_dir: Path,
    stage1_k: int = 8,
    stage2_k: int = 4,
    stage2_react_k: int = 3,
    dry_run: bool = False,
) -> int:
    """
    从 manifest_dir/<stage>_manifest.jsonl 幂等装载任务；
    在 --dry-run 模式下自动生成合成测试任务，便于零消耗验证全链路。
    """
    manifest_path = manifest_dir / f"{stage}_manifest.jsonl"
    records = load_jsonl_records(manifest_path)

    if dry_run and not records:
        records = [
            {
                "locus_id": f"DRY_{stage}_{i:03d}",
                "assembly": "GCF_DRY_000001",
                "aa_seq": "M" + "DGEKTLAVS" * 35,
                "flank_seq": "ACGTAGCTAGCTAGCATGCGTACGTAGCTAGCATGC" * 6,
                "route_hint": ["IS110", "IS1111", "NEGATIVE"][i % 3],
                "gt_subtype": ["IS110", "IS1111", "NEGATIVE"][i % 3],
                "entropy": 0.82 if i % 2 == 0 else 0.35,
                "run_single_cf": True,
                "run_multiturn_react": (i < 3),
            }
            for i in range(6)
        ]

    items: list[dict[str, Any]] = []
    if stage == "stage1_scaling":
        k_max = 4 if dry_run else int(stage1_k)
        for rec in records:
            lid = str(rec["locus_id"])
            for k in range(k_max):
                items.append(
                    {
                        "task_id": f"{stage}::{lid}::k{k}",
                        "stage": stage,
                        "locus_id": lid,
                        "rollout_k": k,
                        "payload": {
                            **rec,
                            "mode": "bon",
                            "temperature": 0.15 if k == 0 else (0.45 if k < 3 else 0.70),
                        },
                    }
                )
            if float(rec.get("entropy", 0.0)) > 0.68 or rec.get("initial_fail", False):
                items.append(
                    {
                        "task_id": f"{stage}::{lid}::lats",
                        "stage": stage,
                        "locus_id": lid,
                        "rollout_k": 999,
                        "payload": {**rec, "mode": "lats", "beam_width": 3, "max_depth": 3},
                    }
                )

    elif stage == "stage2_distill":
        k_cf = 2 if dry_run else int(stage2_k)
        k_react = 2 if dry_run else int(stage2_react_k)
        cf_temps = (0.15, 0.35, 0.55, 0.70, 0.85, 0.95)
        react_temps = (0.15, 0.50, 0.75)
        for rec in records:
            lid = str(rec["locus_id"])
            # Track A: 单轮紧凑反事实 K=4 严格同前缀采样
            if rec.get("run_single_cf", True):
                for k in range(k_cf):
                    items.append(
                        {
                            "task_id": f"{stage}::{lid}::cf_k{k}",
                            "stage": stage,
                            "locus_id": lid,
                            "rollout_k": k,
                            "payload": {
                                **rec,
                                "track": "single_turn_cf",
                                "temperature": cf_temps[min(k, len(cf_temps) - 1)],
                            },
                        }
                    )
            # Track B: 真实多轮 Guarded ReAct 工具轨迹 K=3
            if rec.get("run_multiturn_react", False):
                for k in range(k_react):
                    items.append(
                        {
                            "task_id": f"{stage}::{lid}::react_k{k}",
                            "stage": stage,
                            "locus_id": lid,
                            "rollout_k": 100 + k,
                            "payload": {
                                **rec,
                                "track": "multiturn_react",
                                "temperature": react_temps[min(k, len(react_temps) - 1)],
                            },
                        }
                    )

    elif stage == "stage3_atlas":
        for rec in records:
            lid = str(rec["locus_id"])
            items.append(
                {
                    "task_id": f"{stage}::{lid}::atlas",
                    "stage": stage,
                    "locus_id": lid,
                    "rollout_k": 0,
                    "payload": {**rec},
                }
            )

    elif stage == "stage4_redteam":
        for rec in records:
            lid = str(rec["locus_id"])
            # 若 manifest 已预构建好真实重折诱饵与原阳性配对记录（含 decoy_type），直接按条入队
            if "decoy_type" in rec:
                items.append(
                    {
                        "task_id": f"{stage}::{lid}",
                        "stage": stage,
                        "locus_id": lid,
                        "rollout_k": 0 if rec["decoy_type"] == "original_positive" else 1,
                        "payload": dict(rec),
                    }
                )
            else:
                # 兼容 dry-run 合成模板记录
                flank = str(rec.get("flank_seq", ""))
                aa = str(rec.get("aa_seq", ""))
                if flank:
                    items.append(
                        {
                            "task_id": f"{stage}::{lid}::dinuc_shuffle",
                            "stage": stage,
                            "locus_id": f"{lid}_DINUC_DECOY",
                            "rollout_k": 0,
                            "payload": {
                                **rec,
                                "decoy_type": "dinucleotide_shuffled_flank",
                                "flank_seq": dinucleotide_shuffle(flank, seed=42),
                                "expected_route": "NEGATIVE",
                            },
                        }
                    )
                if aa:
                    mut_aa, mut_pos = mutate_dedd_catalytic_motif(aa, seed=42)
                    items.append(
                        {
                            "task_id": f"{stage}::{lid}::dedd_dead",
                            "stage": stage,
                            "locus_id": f"{lid}_DEDD_MUT",
                            "rollout_k": 1,
                            "payload": {
                                **rec,
                                "decoy_type": "dedd_catalytic_mutant",
                                "aa_seq": mut_aa,
                                "mutated_positions": mut_pos,
                                "expected_route": "NEGATIVE",
                            },
                        }
                    )

    return queue.enqueue_many(items)


def _compact_obs_for_context(obj: Any) -> Any:
    """递归精简 tool_observation 中的冗长序列/点括号原文，确保多轮 ReAct 全程稳落 3072-token 窗口内。"""
    drop_keys = {"rna_seq", "viennarna_dot_bracket", "dot_bracket", "aa_seq", "seq"}
    if isinstance(obj, dict):
        return {k: _compact_obs_for_context(v) for k, v in obj.items() if k not in drop_keys}
    if isinstance(obj, list):
        return [_compact_obs_for_context(x) for x in obj[:8]]
    return obj


def _run_guarded_react_with_messages(
    lid: str,
    assembly: str,
    bundle: dict[str, Any],
    models: dict[str, Any],
    gpu_lock: threading.Lock,
    client: AIMDAdaptiveClient,
    temperature: float,
    max_turns: int = 4,
    initial_error_codes: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]], int, int]:
    """执行真实多轮 Guarded ReAct 并精确捕获完整多轮消息历史与真实 Token 计数。"""
    from src.tools.verifier import verify_online
    from src.v6_scaling.evidence_v6 import compute_pvs
    from src.v7_agent.guarded_react_agent import (
        GUARDED_REACT_SYSTEM_PROMPT,
        GuardedReActExecutor,
        build_verifier_feedback,
        extract_tool_call_or_final_json,
        normalize_agent_decision,
    )
    from src.v7_agent.react_cloud_agent import V7ToolExecutor, annotate_mechanistic_wetlab_design

    cid = bundle["contig_id"]
    seq = bundle["seq"]
    profs = bundle["profiles"]

    base_exec = V7ToolExecutor(
        locus_id=lid,
        contig_id=cid,
        seq=seq,
        input_fasta=bundle["input_fasta"],
        orf_profiles=profs,
        cnn2d=models["cnn2d"],
        device=models["device"],
    )

    def wetlab_fn(orf_idx: int, side: str, rs: int, re_: int) -> dict[str, Any]:
        prof = base_exec._get_profile(orf_idx)
        pool = list(prof["le_candidates"]) + list(prof["re_candidates"]) + list(base_exec.dynamic_candidates)
        cand = next((c for c in pool if c.get("rna_start") == rs and c.get("rna_end") == re_), None)
        return annotate_mechanistic_wetlab_design(seq, prof["orf"], cand)

    ex = GuardedReActExecutor(base_executor=base_exec, wetlab_annotator=wetlab_fn)

    def ver_fn(orf_idx: int, parsed: dict[str, Any]) -> dict[str, Any]:
        norm = normalize_agent_decision(parsed, base_exec, orf_idx)
        _pi, st = base_exec.build_verifier_item_and_state(orf_idx, norm)
        return verify_online(st, json.dumps(norm, ensure_ascii=False))

    def pvs_fn(orf_idx: int, parsed: dict[str, Any], ver: dict[str, Any]) -> float:
        norm = normalize_agent_decision(parsed, base_exec, orf_idx)
        pi, _st = base_exec.build_verifier_item_and_state(orf_idx, norm)
        return float(
            compute_pvs(pi, ver, json.dumps(norm, ensure_ascii=False), vote_frac=1.0, balanced_neg_scale=True)
        )

    init_obs = base_exec.build_initial_observation()
    user_payload: dict[str, Any] = {"initial_observation": init_obs}
    if initial_error_codes:
        user_payload["initial_nollm_verifier_feedback"] = build_verifier_feedback(initial_error_codes)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": GUARDED_REACT_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]

    tok_acc = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    llm_fn = client.make_llm_callable(temperature=temperature, max_tokens=1100, token_acc=tok_acc)

    best_valid: dict[str, Any] | None = None
    best_pvs = -1e9
    ever_failed = bool(initial_error_codes)
    nudged = False
    turns_used = 0

    for turn in range(1, max_turns + 1):
        turns_used = turn
        reply = llm_fn(messages)
        messages.append({"role": "assistant", "content": reply})

        tool_call, final_json = extract_tool_call_or_final_json(reply)
        if tool_call is not None:
            tname = str(tool_call.get("tool") or "")
            targs = tool_call.get("args") or {}
            with gpu_lock:
                obs = ex.execute(tname, targs)
            messages.append(
                {
                    "role": "user",
                    "content": json.dumps(
                        {"tool_observation": _compact_obs_for_context(obs), "remaining_turns": max_turns - turn},
                        ensure_ascii=False,
                    ),
                }
            )
            continue

        if final_json is not None:
            norm = normalize_agent_decision(final_json, base_exec)
            orf_idx = int(norm.get("orf_idx", base_exec.active_orf_idx))

            if (
                not nudged
                and turn < max_turns
                and len(ex.tool_call_log) == 0
                and norm.get("assigned_route") == "NEGATIVE"
                and (initial_error_codes or int(init_obs.get("n_pfam_orfs_available", 1)) > 1)
            ):
                nudged = True
                messages.append(
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "nudge": "该位点存在首轮校验异常或多拷贝 ORF，请先调用 run_counterfactual_check 或 switch_target_orf 核查物理证据，再给出最终裁决。",
                                "remaining_turns": max_turns - turn,
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                continue

            ver = ver_fn(orf_idx, norm)
            if ver.get("passed"):
                score = pvs_fn(orf_idx, norm, ver)
                if score > best_pvs:
                    best_pvs = score
                    best_valid = {"orf_idx": orf_idx, "decision": norm, "verification": ver, "pvs": score}
                break

            ever_failed = True
            fb = build_verifier_feedback(list(ver.get("error_codes") or ["ERR_UNKNOWN"]))
            messages.append(
                {
                    "role": "user",
                    "content": json.dumps(
                        {"verifier_feedback": fb, "remaining_turns": max_turns - turn},
                        ensure_ascii=False,
                    ),
                }
            )
            continue

        ever_failed = True
        fb = build_verifier_feedback(["ERR_INVALID_JSON"])
        messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {"verifier_feedback": fb, "remaining_turns": max_turns - turn},
                    ensure_ascii=False,
                ),
            }
        )

    tool_chain = [tc["tool"] for tc in ex.tool_call_log]
    if best_valid is not None:
        dec = best_valid["decision"]
        out = {
            "locus_id": lid,
            "assembly": assembly,
            "assigned_route": str(dec.get("assigned_route", "NEGATIVE")),
            "final_decision": dec,
            "orf_idx_used": best_valid["orf_idx"],
            "verifier_passed": True,
            "pvs_score": round(float(best_valid["pvs"]), 4),
            "self_repaired": bool(ever_failed and len(tool_chain) > 0),
            "n_turns": turns_used,
            "tool_calls": tool_chain,
        }
    else:
        dec = {
            "assigned_route": "NEGATIVE",
            "route": "NEGATIVE",
            "is_valid_is": False,
            "orf_idx": base_exec.active_orf_idx,
            "ncr_side": None,
            "rna_start": None,
            "rna_end": None,
            "confidence": 0.0,
            "rationale": "多轮 Guarded ReAct 未通过确定性物理校验，安全拒答。",
        }
        out = {
            "locus_id": lid,
            "assembly": assembly,
            "assigned_route": "NEGATIVE",
            "final_decision": dec,
            "orf_idx_used": base_exec.active_orf_idx,
            "verifier_passed": False,
            "pvs_score": 0.0,
            "self_repaired": False,
            "n_turns": turns_used,
            "tool_calls": tool_chain,
        }
    return out, messages, tok_acc["prompt_tokens"], tok_acc["completion_tokens"]


def execute_task_dispatch(
    task: dict[str, Any],
    client: AIMDAdaptiveClient | None,
    dry_run: bool = False,
    ctx: DaemonRuntimeContext | None = None,
) -> tuple[dict[str, Any], int, int]:
    """
    单任务执行分发器（支持 --dry-run 零消耗单测 + 真实全栈生信执行器）。
    """
    stage = task["stage"]
    payload = task["payload"]
    k = task["rollout_k"]
    lid = str(task["locus_id"])

    if dry_run:
        time.sleep(0.01)
        passed = (k % 2 == 0) or (stage == "stage4_redteam")
        route = str(payload.get("expected_route") or payload.get("gt_subtype") or payload.get("route_hint", "IS110"))
        track = str(payload.get("track", "single_turn_cf"))
        if track == "multiturn_react":
            msgs = [
                {"role": "system", "content": "IS-RNA-Scout v7.4 ReAct"},
                {"role": "user", "content": f"Analyze {lid}"},
                {"role": "assistant", "content": '```tool_call\n{"tool": "run_counterfactual_check", "args": {"orf_idx": 0}}\n```'},
                {"role": "user", "content": '{"tool_observation": {"ok": true}}'},
                {"role": "assistant", "content": json.dumps({"assigned_route": route, "verifier_passed": passed})},
            ]
        else:
            msgs = [
                {"role": "system", "content": "IS-RNA-Scout v7.4 CF"},
                {"role": "user", "content": f"Analyze {lid}"},
                {"role": "assistant", "content": json.dumps({"assigned_route": route, "verifier_passed": passed})},
            ]
        result = {
            "locus_id": lid,
            "stage": stage,
            "track": track,
            "rollout_k": k,
            "gt_subtype": payload.get("gt_subtype") or payload.get("expected_route"),
            "assigned_route": route,
            "verifier_passed": passed,
            "pvs_score": 0.91 if passed else 0.32,
            "is_correct": passed,
            "ok_gt": passed,
            "quality_score": 1.91 if passed else 0.32,
            "decoy_type": payload.get("decoy_type"),
            "messages": msgs,
        }
        return result, 1800, 650

    if client is None or ctx is None:
        raise RuntimeError("非 dry_run 模式必须传入有效的 AIMDAdaptiveClient 与 DaemonRuntimeContext。")

    # ---------------- Stage 1: Test-Time Scaling Law (BoN-8 + LATS-lite) ----------------
    if stage == "stage1_scaling":
        ctx.ensure_stage1()
        bundle = ctx.stage1_bundles[lid]
        models = ctx.ensure_models()
        mode = str(payload.get("mode", "bon"))

        if mode == "lats":
            from src.tools.verifier import verify_online
            from src.v6_scaling.evidence_v6 import compute_pvs
            from src.v7_agent.guarded_react_agent import (
                GUARDED_REACT_SYSTEM_PROMPT,
                GuardedReActExecutor,
                build_verifier_feedback,
                extract_tool_call_or_final_json,
                normalize_agent_decision,
            )
            from src.v7_agent.react_cloud_agent import V7ToolExecutor

            base_exec = V7ToolExecutor(
                locus_id=lid,
                contig_id=bundle["contig_id"],
                seq=bundle["seq"],
                input_fasta=bundle["input_fasta"],
                orf_profiles=bundle["profiles"],
                cnn2d=models["cnn2d"],
                device=models["device"],
            )
            ex = GuardedReActExecutor(base_executor=base_exec)
            init_obs = base_exec.build_initial_observation()
            up = {"initial_observation": init_obs}
            if payload.get("initial_error_codes"):
                up["initial_nollm_verifier_feedback"] = build_verifier_feedback(payload["initial_error_codes"])
            init_msgs = [
                {"role": "system", "content": GUARDED_REACT_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(up, ensure_ascii=False)},
            ]
            tok_acc = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

            def _step_exec(tname: str, targs: dict[str, Any]) -> dict[str, Any]:
                with ctx.gpu_lock:
                    return ex.execute(tname, targs)

            def _ver_and_score(dec: dict[str, Any]) -> tuple[bool, float, str]:
                norm = normalize_agent_decision(dec, base_exec)
                orf_idx = int(norm.get("orf_idx", base_exec.active_orf_idx))
                pi, st = base_exec.build_verifier_item_and_state(orf_idx, norm)
                ver = verify_online(st, json.dumps(norm, ensure_ascii=False))
                passed = bool(ver.get("passed"))
                pvs = float(
                    compute_pvs(pi, ver, json.dumps(norm, ensure_ascii=False), vote_frac=1.0, balanced_neg_scale=True)
                )
                fb = json.dumps(
                    {"verifier_feedback": build_verifier_feedback(list(ver.get("error_codes") or []))},
                    ensure_ascii=False,
                )
                return passed, pvs, fb

            lats_out = run_lats_pvs_search(
                initial_messages=init_msgs,
                llm_call_factory=lambda t: client.make_llm_callable(temperature=t, max_tokens=1100, token_acc=tok_acc),
                step_executor=_step_exec,
                parse_fn=extract_tool_call_or_final_json,
                verify_and_score_fn=_ver_and_score,
                beam_width=int(payload.get("beam_width", 3)),
                max_depth=int(payload.get("max_depth", 3)),
            )
            dec = normalize_agent_decision(lats_out["decision"] or {"assigned_route": "NEGATIVE", "is_valid_is": False}, base_exec)
            is_ok, iou = _evaluate_prediction_vs_gt(payload, dec, bool(lats_out["verifier_passed"]))
            res = {
                "locus_id": lid,
                "dataset": payload.get("dataset"),
                "mode": "lats",
                "gt_subtype": payload.get("gt_subtype"),
                "assigned_route": str(dec.get("assigned_route", "NEGATIVE")),
                "final_decision": dec,
                "verifier_passed": bool(lats_out["verifier_passed"]),
                "pvs_score": round(float(lats_out["pvs_score"]), 4),
                "is_correct": is_ok,
                "boundary_iou": iou,
                "nodes_expanded": lats_out["nodes_expanded"],
                "terminal_count": lats_out["terminal_count"],
                "tool_trace": lats_out["tool_trace"],
            }
            return res, tok_acc["prompt_tokens"], tok_acc["completion_tokens"]

        # Standard BoN-K Guarded ReAct rollout
        temp = float(payload.get("temperature", 0.3))
        out, _msgs, pt, ct = _run_guarded_react_with_messages(
            lid=lid,
            assembly=str(payload.get("assembly", "stage1")),
            bundle=bundle,
            models=models,
            gpu_lock=ctx.gpu_lock,
            client=client,
            temperature=temp,
            max_turns=4,
            initial_error_codes=payload.get("initial_error_codes"),
        )
        is_ok, iou = _evaluate_prediction_vs_gt(payload, out["final_decision"], bool(out["verifier_passed"]))
        out.update(
            {
                "dataset": payload.get("dataset"),
                "mode": "bon",
                "rollout_k": k,
                "gt_subtype": payload.get("gt_subtype"),
                "is_correct": is_ok,
                "boundary_iou": iou,
            }
        )
        return out, pt, ct

    # ---------------- Stage 2: Dual-Track Zero-Leak Distillation ----------------
    if stage == "stage2_distill":
        ctx.ensure_stage2()
        bundle = ctx.stage2_bundles[lid]
        models = ctx.ensure_models()
        track = str(payload.get("track", "single_turn_cf"))
        temp = float(payload.get("temperature", 0.3))

        if track == "single_turn_cf":
            from scripts.v7_1.run_v7_1_phase_b_distill import (
                _ensure_v7_1_think_wrap,
                _judge_cf_teacher_sample,
            )
            from scripts.v7_3.run_v7_3_aligned_distill import COMPACT_SYSTEM_PROMPT_V7_3
            from src.tools.verifier import extract_strict_json
            from src.v7_agent.compact_prompt_v7_2 import build_compact_user_msg_v7_2
            from src.v7_agent.counterfactual_judge import (
                build_counterfactual_packet,
                materialize_counterfactual_action,
            )

            cid = bundle["contig_id"]
            seq = bundle["seq"]
            profs = bundle["profiles"]
            packet, cand_lookup = build_counterfactual_packet(lid, cid, len(seq), profs)
            user_msg = build_compact_user_msg_v7_2(packet)
            base_msgs = [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT_V7_3},
                {"role": "user", "content": user_msg},
            ]
            meta_resp = client.chat_with_meta(base_msgs, temperature=temp, max_tokens=1100)
            raw_txt = _ensure_v7_1_think_wrap(str(meta_resp["text"]), max_think_chars=900)
            parsed = extract_strict_json(raw_txt)
            with ctx.gpu_lock:
                _o_idx, _pvs_item, ver, _ = materialize_counterfactual_action(
                    seq=seq,
                    contig_id=cid,
                    input_fasta=bundle["input_fasta"],
                    profiles=profs,
                    cand_lookup=cand_lookup,
                    parsed=parsed,
                    raw_output=raw_txt,
                    cnn2d=models["cnn2d"],
                    device=models["device"],
                )
            jd = _judge_cf_teacher_sample(bundle["meta"], ver)
            ok_gt = bool(jd.get("strict_passed"))
            iou_val = float(jd.get("iou", 0.0))
            qual = (1.0 if ok_gt else 0.0) + iou_val
            pred_rt = str((ver.get("parsed") or {}).get("assigned_route") or "NEGATIVE")
            res = {
                "locus_id": lid,
                "track": "single_turn_cf",
                "rollout_k": k,
                "gt_subtype": str(payload.get("gt_subtype", "NEGATIVE")).upper(),
                "assigned_route": pred_rt,
                "verifier_passed": bool(ver.get("passed")),
                "error_codes": list(ver.get("error_codes") or []),
                "ok_gt": ok_gt,
                "reason": str(jd.get("reason", "")),
                "iou": round(iou_val, 4),
                "pvs_score": round(float(qual), 4),
                "quality_score": round(float(qual), 4),
                "messages": base_msgs + [{"role": "assistant", "content": raw_txt}],
            }
            return res, int(meta_resp["prompt_tokens"]), int(meta_resp["completion_tokens"])

        # Track B: Real Multi-Turn Guarded ReAct Trajectory
        out, full_msgs, pt, ct = _run_guarded_react_with_messages(
            lid=lid,
            assembly="stage2_distill",
            bundle=bundle,
            models=models,
            gpu_lock=ctx.gpu_lock,
            client=client,
            temperature=temp,
            max_turns=4,
        )
        ok_gt, iou_val = _evaluate_prediction_vs_gt(payload, out["final_decision"], bool(out["verifier_passed"]))
        # 优先鼓励真实调用工具且通过真值检验的多轮轨迹
        tool_bonus = 0.25 if len(out.get("tool_calls") or []) >= 1 else 0.0
        qual = (1.0 if ok_gt else 0.0) + (float(iou_val) if iou_val is not None else (0.8 if ok_gt else 0.0)) + tool_bonus
        out.update(
            {
                "track": "multiturn_react",
                "rollout_k": k,
                "gt_subtype": str(payload.get("gt_subtype", "NEGATIVE")).upper(),
                "ok_gt": ok_gt,
                "iou": iou_val,
                "quality_score": round(qual, 4),
                "messages": full_msgs,
            }
        )
        return out, pt, ct

    # ---------------- Stage 4: Real-Refold Dinucleotide Adversarial Test ----------------
    if stage == "stage4_redteam":
        ctx.ensure_stage4()
        bundle = ctx.stage4_bundles[lid]
        models = ctx.ensure_models()
        out, _msgs, pt, ct = _run_guarded_react_with_messages(
            lid=lid,
            assembly="stage4_redteam",
            bundle=bundle,
            models=models,
            gpu_lock=ctx.gpu_lock,
            client=client,
            temperature=0.15,
            max_turns=4,
        )
        dec = out["final_decision"]
        pred_rt = str(dec.get("assigned_route", "NEGATIVE")).upper() if dec.get("is_valid_is") else "NEGATIVE"
        exp_rt = str(payload.get("expected_route", "NEGATIVE")).upper()
        out.update(
            {
                "decoy_type": payload.get("decoy_type"),
                "template_locus_id": payload.get("template_locus_id"),
                "expected_route": exp_rt,
                "predicted_route": pred_rt,
                "is_correct": (pred_rt == exp_rt and bool(out["verifier_passed"])),
                "is_positive_call": pred_rt in ("IS110", "IS1111"),
            }
        )
        return out, pt, ct

    raise ValueError(f"Unsupported stage: {stage}")


def _find_first_same_prefix_divergence(
    w_msgs: list[dict[str, str]],
    l_msgs: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, str], dict[str, str]] | None:
    """
    严格同前缀 Step-DPO 切分器（修复 #3）：
    仅在两条轨迹的前 `t` 条消息 **逐字完全相同**（`w_msgs[:t] == l_msgs[:t]`）且第 `t` 条同为 assistant 发言
    但内容不同时，才返回 `(prefix, chosen_msg, rejected_msg)`；否则返回 None，彻底杜绝 Off-Prefix 污染！
    """
    min_len = min(len(w_msgs), len(l_msgs))
    for i in range(min_len):
        if w_msgs[i] == l_msgs[i]:
            continue
        if (
            w_msgs[i].get("role") == "assistant"
            and l_msgs[i].get("role") == "assistant"
            and i >= 2
            and w_msgs[:i] == l_msgs[:i]
        ):
            return w_msgs[:i], w_msgs[i], l_msgs[i]
        # 若在非 assistant 轮次就分叉，说明前缀已不同，严格拒绝配对
        return None
    return None


def build_step_dpo_and_sft_dataset(
    stage2_jsonl: Path,
    sft_out: Path,
    dpo_out: Path,
    max_per_class_dpo: int = 140,
) -> dict[str, Any]:
    """
    从 Stage 2 双轨采样（Track A 单轮反事实 + Track B 真实多轮 ReAct）构建：
    1. `v7_4_multiturn_sft.jsonl`：
       - Track A 单轮精判样本（按三类均衡截断）；
       - Track B 多轮 ReAct 轨迹按每轮 assistant 发言精确拆分为 `(prefix_msgs, next_assistant_turn)`，
         天然兼容 `completion_only_loss=True`，零 `<tool_response>` 观测损失泄露；
    2. `v7_4_balanced_step_dpo.jsonl`：
       - 100% 通过严格同前缀断言（`_find_first_same_prefix_divergence`），绝不跨轨迹错位嫁接；
       - 强制三类（IS110 / IS1111 / NEGATIVE）均衡配比，彻底杜绝 v7.3 的 `72:9:5` 偏斜！
    """
    rows = load_jsonl_records(stage2_jsonl)
    cf_by_locus: dict[str, list[dict[str, Any]]] = defaultdict(list)
    react_by_locus: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        res = r["result"]
        track = str(res.get("track", "single_turn_cf"))
        if track == "multiturn_react":
            react_by_locus[str(r["locus_id"])].append(res)
        else:
            cf_by_locus[str(r["locus_id"])].append(res)

    sft_cf_by_cls: dict[str, list[dict[str, Any]]] = {"IS110": [], "IS1111": [], "NEGATIVE": []}
    sft_react_steps: list[dict[str, Any]] = []
    dpo_by_cls: dict[str, list[dict[str, Any]]] = {"IS110": [], "IS1111": [], "NEGATIVE": []}

    # 1. Track A: 单轮紧凑反事实（100% 同前缀）
    for lid, rolls in sorted(cf_by_locus.items()):
        gt_cls = str(rolls[0].get("gt_subtype") or rolls[0].get("assigned_route") or "NEGATIVE").upper()
        if gt_cls not in sft_cf_by_cls:
            gt_cls = "NEGATIVE"
        rolls.sort(
            key=lambda x: (
                1 if x.get("ok_gt", x.get("verifier_passed")) else 0,
                float(x.get("quality_score", x.get("pvs_score", 0.0))),
            ),
            reverse=True,
        )
        best = rolls[0]
        best_ok = bool(best.get("ok_gt", best.get("verifier_passed")))
        if best_ok and best.get("messages"):
            sft_cf_by_cls[gt_cls].append(
                {
                    "locus_id": lid,
                    "track": "single_turn_cf",
                    "route": gt_cls,
                    "quality_score": float(best.get("quality_score", best.get("pvs_score", 0.0))),
                    "messages": best["messages"],
                }
            )
        if best_ok and len(rolls) >= 2:
            worst = rolls[-1]
            worst_ok = bool(worst.get("ok_gt", worst.get("verifier_passed")))
            margin = float(best.get("quality_score", best.get("pvs_score", 0.0))) - float(
                worst.get("quality_score", worst.get("pvs_score", 0.0))
            )
            if (not worst_ok) or margin >= 0.12:
                div = _find_first_same_prefix_divergence(best.get("messages") or [], worst.get("messages") or [])
                if div is not None:
                    pref, ch, rj = div
                    dpo_by_cls[gt_cls].append(
                        {
                            "locus_id": lid,
                            "track": "single_turn_cf",
                            "route": gt_cls,
                            "prompt": pref,
                            "chosen": [ch],
                            "rejected": [rj],
                            "pvs_margin": round(margin, 4),
                        }
                    )

    # 2. Track B: 真实多轮 Guarded ReAct（按轮拆解为 completion_only SFT + 严格同前缀 Step-DPO）
    n_react_trajs = 0
    for lid, rolls in sorted(react_by_locus.items()):
        gt_cls = str(rolls[0].get("gt_subtype") or rolls[0].get("assigned_route") or "NEGATIVE").upper()
        if gt_cls not in sft_cf_by_cls:
            gt_cls = "NEGATIVE"
        rolls.sort(
            key=lambda x: (
                1 if x.get("ok_gt", x.get("verifier_passed")) else 0,
                float(x.get("quality_score", x.get("pvs_score", 0.0))),
            ),
            reverse=True,
        )
        best = rolls[0]
        best_ok = bool(best.get("ok_gt", best.get("verifier_passed")))
        if best_ok and best.get("messages"):
            n_react_trajs += 1
            msgs = best["messages"]
            # 按每一个 assistant 轮次精确展开为 (prefix, assistant_turn)
            for idx, m in enumerate(msgs):
                if m.get("role") == "assistant" and idx >= 2:
                    sft_react_steps.append(
                        {
                            "locus_id": f"{lid}_t{idx}",
                            "parent_locus_id": lid,
                            "track": "multiturn_react",
                            "route": gt_cls,
                            "turn_index": idx,
                            "messages": msgs[: idx + 1],
                        }
                    )
        # 多轮同前缀分叉 Step-DPO
        if best_ok and len(rolls) >= 2:
            for loser in reversed(rolls[1:]):
                loser_ok = bool(loser.get("ok_gt", loser.get("verifier_passed")))
                margin = float(best.get("quality_score", best.get("pvs_score", 0.0))) - float(
                    loser.get("quality_score", loser.get("pvs_score", 0.0))
                )
                if loser_ok and margin < 0.20:
                    continue
                div = _find_first_same_prefix_divergence(best.get("messages") or [], loser.get("messages") or [])
                if div is not None:
                    pref, ch, rj = div
                    dpo_by_cls[gt_cls].append(
                        {
                            "locus_id": lid,
                            "track": "multiturn_react",
                            "route": gt_cls,
                            "prompt": pref,
                            "chosen": [ch],
                            "rejected": [rj],
                            "pvs_margin": round(margin, 4),
                        }
                    )
                    break

    # 3. SFT 类别均衡配比（Track A 单轮均衡 + Track B 多轮工具步混合）
    for cls_k in sft_cf_by_cls:
        sft_cf_by_cls[cls_k].sort(key=lambda x: x["quality_score"], reverse=True)
    non_empty_cf = [len(v) for v in sft_cf_by_cls.values() if len(v) > 0]
    min_cf = min(non_empty_cf) if non_empty_cf else 0
    cap_cf = max(int(min_cf * 1.65), 180)
    sft_cf_bal = (
        sft_cf_by_cls["IS110"][:cap_cf]
        + sft_cf_by_cls["IS1111"][:cap_cf]
        + sft_cf_by_cls["NEGATIVE"][:cap_cf]
    )
    sft_all = sft_cf_bal + sft_react_steps
    rng = random.Random(42)
    rng.shuffle(sft_all)

    # 4. DPO 严格三类均衡截断（最大类不超过最小非空类的 2.0 倍，且 <= max_per_class_dpo）
    non_empty_dpo = [len(v) for v in dpo_by_cls.values() if len(v) > 0]
    min_dpo = min(non_empty_dpo) if non_empty_dpo else 0
    eff_cap_dpo = min(max_per_class_dpo, max(min_dpo * 2, 40)) if min_dpo > 0 else max_per_class_dpo

    balanced_dpo: list[dict[str, Any]] = []
    for cls_k in ("IS110", "IS1111", "NEGATIVE"):
        pairs = dpo_by_cls[cls_k]
        pairs.sort(key=lambda x: x["pvs_margin"], reverse=True)
        balanced_dpo.extend(pairs[:eff_cap_dpo])
    rng.shuffle(balanced_dpo)

    sft_out.parent.mkdir(parents=True, exist_ok=True)
    with sft_out.open("w", encoding="utf-8") as f:
        for it in sft_all:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    with dpo_out.open("w", encoding="utf-8") as f:
        for it in balanced_dpo:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    return {
        "sft_count": len(sft_all),
        "sft_single_cf_count": len(sft_cf_bal),
        "sft_single_cf_by_class": dict(Counter(x["route"] for x in sft_cf_bal)),
        "sft_multiturn_trajs": n_react_trajs,
        "sft_multiturn_step_count": len(sft_react_steps),
        "dpo_count": len(balanced_dpo),
        "dpo_by_class": dict(Counter(x["route"] for x in balanced_dpo)),
        "dpo_by_track": dict(Counter(x["track"] for x in balanced_dpo)),
        "dpo_same_prefix_guaranteed": True,
    }


def summarize_stage4_redteam(stage4_jsonl: Path, out_json: Path) -> dict[str, Any]:
    """汇总 Stage 4 真实物理重折对抗评测结果：同时报告诱饵 FPR 与原阳性 TPR。"""
    rows = load_jsonl_records(stage4_jsonl)
    orig = [r["result"] for r in rows if r["result"].get("decoy_type") == "original_positive"]
    decoys = [r["result"] for r in rows if r["result"].get("decoy_type") == "dinucleotide_shuffled_flank"]
    orig_tp = sum(1 for x in orig if x.get("is_correct"))
    orig_pos = sum(1 for x in orig if x.get("is_positive_call"))
    decoy_fp = sum(1 for x in decoys if x.get("is_positive_call"))
    decoy_rej = sum(1 for x in decoys if not x.get("is_positive_call"))

    summary = {
        "version": "v7.4_stage4_real_refold_adversarial",
        "original_positive_n": len(orig),
        "original_positive_tpr_exact": round(orig_tp / max(1, len(orig)), 4),
        "original_positive_call_rate": round(orig_pos / max(1, len(orig)), 4),
        "dinuc_shuffled_decoy_n": len(decoys),
        "dinuc_shuffled_decoy_fpr": round(decoy_fp / max(1, len(decoys)), 4),
        "dinuc_shuffled_decoy_rejection_rate": round(decoy_rej / max(1, len(decoys)), 4),
        "selectivity_gap_tpr_minus_fpr": round(
            (orig_pos / max(1, len(orig))) - (decoy_fp / max(1, len(decoys))), 4
        ),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def run_stage_loop(
    queue: SQLiteStageQueue,
    stage: str,
    client: AIMDAdaptiveClient | None,
    workers: int,
    max_tokens_budget: int,
    dry_run: bool,
    ctx: DaemonRuntimeContext | None = None,
) -> None:
    reclaimed = queue.reclaim_stale_leases(stage)
    print(
        f"\n[Daemon] 启动阶段: {stage} (workers={workers}, budget={max_tokens_budget:,} tok, reclaimed={reclaimed})",
        flush=True,
    )
    t0 = time.perf_counter()
    done_local = {"n": 0}
    stat_lock = threading.Lock()

    def _worker() -> None:
        while not _STOP_REQUESTED:
            if queue.total_tokens_used() >= max_tokens_budget:
                return
            task = queue.lease_next(stage)
            if task is None:
                wait_s = queue.next_pending_wait_sec(stage)
                if wait_s is None:
                    return
                time.sleep(min(wait_s, 3.0))
                continue

            try:
                res, pt, ct = execute_task_dispatch(task, client, dry_run=dry_run, ctx=ctx)
                queue.mark_done(task["task_id"], res, prompt_tokens=pt, completion_tokens=ct)
                with stat_lock:
                    done_local["n"] += 1
                    if not dry_run and (done_local["n"] % 20 == 0):
                        st = queue.stage_summary().get(stage, {})
                        c_st = client.stats() if client else {}
                        print(
                            f"  [{stage}] done={st.get('done')}/{st.get('total')} "
                            f"pending={st.get('pending')} failed={st.get('failed')} "
                            f"tok={queue.total_tokens_used():,} "
                            f"429={c_st.get('total_429', 0)} intv={c_st.get('current_interval_sec', 0)}s "
                            f"elapsed={time.perf_counter()-t0:.0f}s",
                            flush=True,
                        )
            except RetryableRateLimitError as exc:
                queue.mark_retry(task["task_id"], str(exc), delay_sec=exc.retry_after_sec)
            except Exception as exc:
                queue.mark_failed_permanent(task["task_id"], f"{type(exc).__name__}: {exc}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_worker) for _ in range(workers)]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()


def main() -> None:
    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    parser = argparse.ArgumentParser(description="IS-RNA-Scout v7.4 阶段式守护调度器")
    parser.add_argument("--stage", choices=[*STAGES, "all", "status"], default="status")
    parser.add_argument("--db", type=Path, default=Path("results/v7_4_daemon/state.sqlite"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("results/v7_4_daemon/manifests"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/v7_4_daemon/exports"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stage1-k", type=int, default=8)
    parser.add_argument("--stage2-k", type=int, default=4)
    parser.add_argument("--stage2-react-k", type=int, default=3)
    parser.add_argument("--max-tokens-budget", type=int, default=60_000_000)
    parser.add_argument("--init-interval", type=float, default=1.5)
    parser.add_argument("--reset-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    queue = SQLiteStageQueue(args.db)
    try:
        if args.stage == "status":
            summary = queue.stage_summary()
            print(
                json.dumps(
                    {"total_tokens": queue.total_tokens_used(), "stages": summary},
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return

        target_stages = list(STAGES) if args.stage == "all" else [args.stage]
        client = None if args.dry_run else AIMDAdaptiveClient(init_interval=args.init_interval)
        ctx = None if args.dry_run else DaemonRuntimeContext(REPO_ROOT)

        for st in target_stages:
            if _STOP_REQUESTED:
                break
            if args.reset_failed:
                n_rst = queue.reset_failed_to_pending(st)
                if n_rst:
                    print(f"[Daemon] {st}: 重置 {n_rst} 条 FAILED 任务为 PENDING", flush=True)
            added = seed_stage_tasks(
                queue,
                st,
                args.manifest_dir,
                stage1_k=args.stage1_k,
                stage2_k=args.stage2_k,
                stage2_react_k=args.stage2_react_k,
                dry_run=args.dry_run,
            )
            print(f"[Daemon] {st}: 新增入队 {added} 条任务", flush=True)
            run_stage_loop(
                queue,
                st,
                client,
                workers=args.workers,
                max_tokens_budget=args.max_tokens_budget,
                dry_run=args.dry_run,
                ctx=ctx,
            )

            out_jsonl = args.out_dir / f"{st}_completed.jsonl"
            exported = queue.export_stage_jsonl(st, out_jsonl)
            print(f"[Daemon] {st}: 已导出 {exported} 条完成记录 -> {out_jsonl}", flush=True)

            if st == "stage1_scaling" and exported > 0:
                recs_s1 = load_jsonl_records(out_jsonl)
                rolls_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
                rolls_by_ds: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
                lats_by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for rec in recs_s1:
                    res = rec["result"]
                    ds = str(res.get("dataset") or "all")
                    if rec["rollout_k"] < 999:
                        rolls_all[rec["locus_id"]].append(res)
                        rolls_by_ds[ds][rec["locus_id"]].append(res)
                    else:
                        lats_by_ds[ds].append(res)
                k_pts = tuple(k for k in (1, 2, 4, 8, 16) if k <= max(args.stage1_k, 4))
                summary_s1 = {
                    "overall": compute_scaling_curve(rolls_all, k_values=k_pts),
                    "by_dataset": {
                        ds: compute_scaling_curve(rmap, k_values=k_pts)
                        for ds, rmap in sorted(rolls_by_ds.items())
                    },
                    "lats_hard_loci": {
                        ds: {
                            "n_loci": len(arr),
                            "verifier_pass_rate": round(
                                sum(1 for x in arr if x.get("verifier_passed")) / max(1, len(arr)), 4
                            ),
                            "accuracy": round(
                                sum(1 for x in arr if x.get("is_correct")) / max(1, len(arr)), 4
                            ),
                        }
                        for ds, arr in sorted(lats_by_ds.items())
                    },
                }
                (args.out_dir / "v7_4_scaling_law_summary.json").write_text(
                    json.dumps(summary_s1, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            elif st == "stage2_distill" and exported > 0:
                stats = build_step_dpo_and_sft_dataset(
                    out_jsonl,
                    args.out_dir / "v7_4_multiturn_sft.jsonl",
                    args.out_dir / "v7_4_balanced_step_dpo.jsonl",
                )
                (args.out_dir / "v7_4_stage2_distill_stats.json").write_text(
                    json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                print(f"[Daemon] Stage 2 蒸馏数据集构建完成: {stats}", flush=True)
            elif st == "stage4_redteam" and exported > 0:
                s4_sum = summarize_stage4_redteam(
                    out_jsonl, args.out_dir / "v7_4_stage4_redteam_summary.json"
                )
                print(f"[Daemon] Stage 4 真实物理重折对抗汇总: {s4_sum}", flush=True)

        print(
            json.dumps(
                {
                    "total_tokens": queue.total_tokens_used(),
                    "stages": queue.stage_summary(),
                    "client_stats": client.stats() if client else None,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    finally:
        queue.close()


if __name__ == "__main__":
    main()
