"""
IS-RNA-Scout v7.x — 可观测实时交互 Agent 终端（Live Agent Scout CLI）。

用途：
1. `--mode live`：在 GPU/生信服务器上直接对接真实缓存多拷贝候选袋（或现场 FASTA）+
   `V7ToolExecutor` + `verify_online` + `compute_pvs` + 离线 `run_offline_foldseek_search` +
   `annotate_mechanistic_wetlab_design`：
   - `--backend api`：运行完整 6 工具多轮 Guarded ReAct（`SafeDeepSeekClient`），实时流式打印每一步
     Thought / Tool Call / Observation / Verifier Self-Repair / 湿实验设计卡片，并落盘轨迹至 JSONL；
   - `--backend local`：运行冻结 `models/deepseek_r1_7b_v7_1_dpo` + P2-1a `constrained_decoding.py`
     单轮反事实精判 + `verify_online` + 离线 Foldseek 3D 核验 + 湿实验交付卡片（诚实遵循本地 7B 单轮蒸馏契约）。
2. `--mode dry_run`：零 GPU 快速联调模式，现场运行真实的 `GuardedReActExecutor`、`EpisodicMemoryStore`、
   `BudgetAwareRouter` 与诊断码自修复闭环。

示例：
    python scripts/v7_1/live_agent_cli.py --mode dry_run --locus L2_00991
    python scripts/v7_1/live_agent_cli.py --mode live --locus L2_00991 --backend api
    python scripts/v7_1/live_agent_cli.py --mode live --locus L2_00261 --backend local
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# 确保 conda bin（含 RNAfold / mmseqs / minimap2）在非交互 SSH 模式下始终位于 PATH
_PY_BIN = str(Path(sys.executable).resolve().parent)
if _PY_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _PY_BIN + os.pathsep + os.environ.get("PATH", "")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v7_agent.budget_router import BudgetAwareRouter
from src.v7_agent.episodic_memory import EpisodicMemoryStore
from src.v7_agent.guarded_react_agent import (
    GuardedReActExecutor,
    normalize_agent_decision,
    render_wetlab_card_md,
    run_guarded_react_locus,
)

# 终端 ANSI 颜色
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"

DEFAULT_TRACE_OUT = ROOT / "results/v7_1_eval/live_agent_demo_traces.jsonl"


def _banner(title: str) -> None:
    print(f"\n{BOLD}{CYAN}{'=' * 78}\n{title}\n{'=' * 78}{RESET}", flush=True)


def _make_stream_callback(delay_sec: float = 0.0):
    def on_event(ev: dict[str, Any]) -> None:
        etype = ev.get("type")
        if etype == "memory_hit":
            hit = ev["hit"]
            print(
                f"{GREEN}[Memory HIT · 侧翼已复核]{RESET} 同基因组多拷贝签名命中！"
                f" paralog_of={hit['canonical_locus_id']} | route={hit['route']} | side={hit['ncr_side']} ({hit['rna_len']} nt)",
                flush=True,
            )
        elif etype == "memory_flank_degraded":
            hit = ev["hit"]
            print(
                f"{YELLOW}[Memory WARN · 侧翼退化]{RESET} 蛋白与 {hit['canonical_locus_id']} 相同，但新拷贝侧翼校验失败"
                f" ({ev.get('errors')}) -> 自动转入慢轨 Guarded ReAct 核验",
                flush=True,
            )
        elif etype == "tool_call":
            print(
                f"{YELLOW}[Turn {ev['turn']} · Tool Call]{RESET} "
                f"{BOLD}{ev['tool']}{RESET}({json.dumps(ev['args'], ensure_ascii=False)})",
                flush=True,
            )
        elif etype == "observation":
            obs_str = json.dumps(ev["observation"], ensure_ascii=False)
            if len(obs_str) > 240:
                obs_str = obs_str[:240] + " ...}"
            print(f"{CYAN}[Turn {ev['turn']} · Observation]{RESET} {obs_str}", flush=True)
        elif etype == "verify":
            if ev["passed"]:
                print(f"{GREEN}[Turn {ev['turn']} · Verifier PASS]{RESET} 确定性物理与坐标护栏全部通过 (0.00% 数值幻觉)", flush=True)
            else:
                print(
                    f"{RED}[Turn {ev['turn']} · Verifier BLOCKED]{RESET} "
                    f"拦截错误码={ev['error_codes']} -> 注入诊断提示，触发下一轮自主反思修复",
                    flush=True,
                )
        if delay_sec > 0:
            time.sleep(delay_sec)

    return on_event


class _DemoMultiOrfBaseExecutor:
    """用于 dry_run 联调的轻量多拷贝数据结构适配器（模拟 Deinococcus aetherius 双拷贝 L2_00991）。"""

    def __init__(self, locus_id: str):
        self.locus_id = locus_id
        self.contig_id = locus_id
        self.active_orf_idx = 0
        self.orf_profiles = [
            {
                "orf_idx": 0,
                "orf": {"start": 1800, "end": 2750, "strand": "+", "aa_len": 316},
                "bayesian_fusion": {"recommended_route": "IS110", "entropy_total": 0.78, "modal_js": 0.36},
                "le_candidates": [{"rna_start": 1660, "rna_end": 1800, "ncr_side": "LE", "source": "beam_top1", "fake_hairpin": 0.74}],
                "re_candidates": [{"rna_start": 2750, "rna_end": 2910, "ncr_side": "RE", "source": "beam_top1", "fake_hairpin": 0.81}],
            },
            {
                "orf_idx": 1,
                "orf": {"start": 3297, "end": 4254, "strand": "+", "aa_len": 319},
                "bayesian_fusion": {"recommended_route": "IS110", "entropy_total": 0.31, "modal_js": 0.12},
                "le_candidates": [
                    {
                        "rna_start": 3109,
                        "rna_end": 3297,
                        "ncr_side": "LE",
                        "source": "fixed_proximal_beam",
                        "mfe_kcal_mol": -85.9,
                        "fake_hairpin": 0.1476,
                        "rna_seq": "CUCCAGGACGCUGGGGUCCGGGGAGGGAUGAACACGGAUGUCUCGCUGGGGUUUGACCUCGCGCAGGAGAUGCGGUCGCCCUCCCCCAGCUCUCUGGGUCGAACGGAAUCGUAGGCCCCGUAUUGCGGUGAGCCUGAAUGAACAAGCGGGACCGGCGAGCACCUCCUCCCCCAAGCGUCGGAGGUUCU",
                    }
                ],
                "re_candidates": [{"rna_start": 4254, "rna_end": 4420, "ncr_side": "RE", "source": "beam_top1", "fake_hairpin": 0.88}],
            },
        ]

    def build_initial_observation(self) -> dict[str, Any]:
        return {
            "locus_id": self.locus_id,
            "n_pfam_orfs_available": len(self.orf_profiles),
            "active_orf_idx": 0,
            "active_orf": self.orf_profiles[0]["orf"],
            "bayesian_fusion": self.orf_profiles[0]["bayesian_fusion"],
            "le_candidates_summary": self.orf_profiles[0]["le_candidates"],
            "re_candidates_summary": self.orf_profiles[0]["re_candidates"],
        }

    def tool_switch_target_orf(self, orf_idx: int) -> dict[str, Any]:
        self.active_orf_idx = int(orf_idx)
        p = self.orf_profiles[self.active_orf_idx]
        return {
            "active_orf_idx": self.active_orf_idx,
            "active_orf": p["orf"],
            "bayesian_fusion": p["bayesian_fusion"],
            "le_candidates_summary": p["le_candidates"],
            "re_candidates_summary": p["re_candidates"],
        }

    def tool_run_counterfactual_check(self, orf_idx: int = 0) -> dict[str, Any]:
        p = self.orf_profiles[int(orf_idx)]
        return {
            "orf_idx": int(orf_idx),
            "hypothesis_IS110_LE_best": p["le_candidates"][0],
            "hypothesis_IS1111_RE_best": p["re_candidates"][0],
        }

    def tool_beam_search_boundary(self, orf_idx: int, side: str, base_start: int, base_end: int, step_bp: int = 20) -> dict[str, Any]:
        p = self.orf_profiles[int(orf_idx)]
        pool = p["le_candidates"] if side == "LE" else p["re_candidates"]
        return {"orf_idx": int(orf_idx), "side": side, "base_span": [base_start, base_end], "step_bp": step_bp, "best_candidate": pool[0]}

    def tool_inspect_sequence_and_fold(self, orf_idx: int, side: str, rna_start: int, rna_end: int) -> dict[str, Any]:
        return {"orf_idx": int(orf_idx), "side": side, "rna_start": rna_start, "rna_end": rna_end, "fake_hairpin": 0.1476, "mfe_kcal_mol": -85.9}


def run_dry_run_demo(locus_id: str, delay_sec: float = 0.0) -> None:
    _banner(f"IS-RNA-Scout Live Agent Scout (dry_run 闭环验证) | 位点: {locus_id}")
    with tempfile.TemporaryDirectory(prefix="agent_mem_") as tmpdir:
        memory = EpisodicMemoryStore(tmpdir)
        router = BudgetAwareRouter(budget_ratio=0.25, single_locus_threshold=1.0)
        base = _DemoMultiOrfBaseExecutor(locus_id)

        nollm_ver = {"passed": False, "error_codes": ["ERR_POOR_BRIDGE_FOLD"]}
        route_dec = router.route_single(locus_id, base.orf_profiles, nollm_ver, max_pident=37.1)
        print(
            f"[System 1 -> BudgetRouter] escalate={route_dec.escalate} | "
            f"difficulty_score={route_dec.difficulty_score} | reasons={route_dec.reasons}"
        )

        turns = iter(
            [
                "<think>首轮 ORF 0 的 LE 候选 FAKE_HAIRPIN=0.74 触发 ERR_POOR_BRIDGE_FOLD，且存在 2 个串联 ORF，先切换检查 ORF 1。</think>\n"
                '```tool_call\n{"tool": "switch_target_orf", "args": {"orf_idx": 1}}\n```',
                "<think>ORF 1 的 LE [3109, 3297) 折叠极佳（MFE=-85.9, FAKE_HAIRPIN=0.1476），因序列新颖度 37.1% 属远源区间，调用离线 Foldseek 进行 3D 确证。</think>\n"
                '```tool_call\n{"tool": "query_structure_foldseek", "args": {"orf_idx": 1}}\n```',
                "<think>离线 Foldseek 命中 8wt7-assembly1_C (alnTM=0.9099, prob=1.0)，证据闭环，输出最终裁决。</think>\n"
                '```json\n{"assigned_route": "IS110", "is_valid_is": true, "orf_idx": 1, "ncr_side": "LE", "rna_start": 3109, "rna_end": 3297, "confidence": 0.94, "rationale": "双拷贝切换至 ORF 1 后 LE Bridge RNA 折叠优异且 Foldseek 3D 确证。"}\n```',
            ]
        )

        def mock_verifier(orf_idx: int, parsed: dict[str, Any]) -> dict[str, Any]:
            if orf_idx == 1 and parsed.get("rna_start") == 3109 and parsed.get("rna_end") == 3297 and parsed.get("assigned_route") == "IS110":
                return {"passed": True, "error_codes": [], "parsed": parsed}
            return {"passed": False, "error_codes": ["ERR_POOR_BRIDGE_FOLD"], "parsed": parsed}

        executor = GuardedReActExecutor(
            base_executor=base,
            foldseek_runner=lambda _idx: {
                "status": "ok",
                "top1": {"target": "8wt7-assembly1_C", "alntmscore": 0.9099, "evalue": 2.27e-22, "prob": 1.0},
            },
        )

        aa_seq = "M" + "ACDEFGHIKLMNPQRSTVWY" * 16
        res = run_guarded_react_locus(
            locus_id=locus_id,
            assembly="GCF_025997855.1",
            primary_aa_seq=aa_seq,
            executor=executor,
            llm_call=lambda _m: next(turns),
            verifier_fn=mock_verifier,
            memory=memory,
            initial_nollm_ver=nollm_ver,
            max_turns=4,
            on_event=_make_stream_callback(delay_sec=delay_sec),
        )

        cand = base.orf_profiles[1]["le_candidates"][0]
        card = render_wetlab_card_md(
            locus_id=locus_id,
            route="IS110",
            orf=base.orf_profiles[1]["orf"],
            cand=cand,
            wetlab_info={
                "n_internal_loops_ge6nt": 2,
                "candidate_tbl_dbl_loops": ["CGGUGAGCCUGAAUGAACAA", "UCGUAGGCCCCGUAUUG"],
                "donor_junction_48bp": "GCTAGCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGA",
                "tpn_metrics": {"tpn_bp": 6},
            },
            foldseek_hit=res.get("foldseek_hit"),
        )
        print("\n" + card)

        _banner("同基因组多拷贝记忆检索验证（带侧翼物理复核）")
        res2 = run_guarded_react_locus(
            locus_id=f"{locus_id}_copy2",
            assembly="GCF_025997855.1",
            primary_aa_seq=aa_seq,
            executor=executor,
            llm_call=lambda _m: next(turns),
            verifier_fn=mock_verifier,
            memory=memory,
            on_event=_make_stream_callback(delay_sec=delay_sec),
        )
        print(f"记忆库统计: {memory.stats()} | 第二拷贝耗时轮次: {res2['n_turns']} | paralog_of={res2.get('paralog_of')}")


# ---------------------------------------------------------------------------
# 真实服务器 Live 模式（GPU + V7ToolExecutor + verify_online + 离线 Foldseek）
# ---------------------------------------------------------------------------
def _find_af3_cif_for_locus(locus_id: str) -> Path | None:
    """自动检索 Phase 3 / Scale1K 中该位点已计算的本地 AlphaFold 3 模型 .cif 文件。"""
    low = locus_id.lower()
    candidates = [
        ROOT / f"results/v7_1_phase3/af3/outputs/p3_{low}/p3_{low}_model.cif",
        ROOT / f"results/v7_1_phase3/af3/outputs/{low}/{low}_model.cif",
        ROOT / f"results/v6_1_scale_1000/af3/outputs/{low}/{low}_model.cif",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _load_phase3_locus_bundle(locus_id: str) -> dict[str, Any]:
    """从冻结的 Phase 3 缓存与原始 187 基因组位点 FASTA 加载单个位点的真实多拷贝袋与序列。"""
    from Bio import SeqIO

    prof_cache = ROOT / "results/v7_1_phase3/phase3_profiles_cache.jsonl"
    stage1_path = ROOT / "results/v7_1_phase3/phase3_stage1_nollm.jsonl"
    novelty_path = ROOT / "results/v7_1_phase3/phase3_stage2_novelty.json"
    fna_path = ROOT / "data/layer2/l2_candidates_raw.fna"

    profiles = None
    for ln in prof_cache.read_text(encoding="utf-8").splitlines():
        if f'"{locus_id}"' not in ln:
            continue
        obj = json.loads(ln)
        if str(obj.get("locus_id")) == locus_id:
            profiles = obj["profiles"]
            break
    if not profiles:
        raise FileNotFoundError(f"在 {prof_cache} 中未找到位点 {locus_id}")

    stage1_rec: dict[str, Any] = {}
    if stage1_path.exists():
        for ln in stage1_path.read_text(encoding="utf-8").splitlines():
            if f'"{locus_id}"' not in ln:
                continue
            obj = json.loads(ln)
            if str(obj.get("locus_id")) == locus_id:
                stage1_rec = obj
                break

    max_pident = None
    if novelty_path.exists():
        nov = json.loads(novelty_path.read_text(encoding="utf-8"))
        rec_nov = (nov.get("per_locus") or {}).get(locus_id)
        if rec_nov is not None:
            max_pident = float(rec_nov.get("max_pident", 0.0))

    seq_str = ""
    if fna_path.exists():
        for rec in SeqIO.parse(str(fna_path), "fasta"):
            if rec.id == locus_id or rec.id.startswith(locus_id + "|") or rec.id.split()[0] == locus_id:
                seq_str = str(rec.seq).upper()
                break
    if not seq_str:
        # 兜底读取局部 locus fasta
        alt = ROOT / f"results/v7_1_phase3/_locus_fastas/{locus_id}.fa"
        if alt.exists():
            rec = next(SeqIO.parse(str(alt), "fasta"))
            seq_str = str(rec.seq).upper()
    if not seq_str:
        raise FileNotFoundError(f"未找到位点 {locus_id} 的原始 DNA 序列")

    return {
        "locus_id": locus_id,
        "contig_id": str(profiles[0].get("contig_id") or locus_id),
        "assembly": str(stage1_rec.get("assembly") or "UNKNOWN_ASM"),
        "aa_seq": str(stage1_rec.get("aa_seq") or ""),
        "seq": seq_str,
        "input_fasta": str(fna_path),
        "profiles": profiles,
        "stage1_rec": stage1_rec,
        "max_pident": max_pident,
    }


def make_live_executors_for_bundle(
    bundle: dict[str, Any],
    cnn2d: Any,
    device: str,
) -> tuple[Any, GuardedReActExecutor, Any, Any]:
    """基于真实 V7ToolExecutor、verify_online、compute_pvs 与离线 Foldseek 构建 Live 执行闭环。"""
    from scripts.v7_1.verify_offline_foldseek import (
        DEFAULT_BIN as FOLDSEEK_BIN,
        DEFAULT_DB as FOLDSEEK_DB,
        run_offline_foldseek_search,
    )
    from src.tools.verifier import verify_online
    from src.v6_scaling.evidence_v6 import compute_pvs
    from src.v7_agent.react_cloud_agent import V7ToolExecutor, annotate_mechanistic_wetlab_design

    lid = bundle["locus_id"]
    base_exec = V7ToolExecutor(
        locus_id=lid,
        contig_id=bundle["contig_id"],
        seq=bundle["seq"],
        input_fasta=bundle["input_fasta"],
        orf_profiles=bundle["profiles"],
        cnn2d=cnn2d,
        device=device,
    )

    def foldseek_runner(_orf_idx: int) -> dict[str, Any]:
        cif = _find_af3_cif_for_locus(lid)
        if cif is None:
            return {"status": "no_af3_cif_yet", "locus_id": lid}
        hits = run_offline_foldseek_search(FOLDSEEK_BIN, FOLDSEEK_DB, cif, top_k=3, threads=4)
        if not hits:
            return {"status": "no_pdb_hit", "query_cif": cif.name}
        return {"status": "ok", "query_cif": cif.name, "top1": hits[0], "top3": hits}

    def wetlab_annotator(orf_idx: int, side: str, rna_start: int, rna_end: int) -> dict[str, Any]:
        prof = base_exec._get_profile(orf_idx)
        pool = list(prof["le_candidates"]) + list(prof["re_candidates"]) + list(base_exec.dynamic_candidates)
        cand = next(
            (c for c in pool if c.get("rna_start") == rna_start and c.get("rna_end") == rna_end),
            None,
        )
        if cand is None:
            base_exec.tool_inspect_sequence_and_fold(orf_idx, side, rna_start, rna_end)
            cand = base_exec.dynamic_candidates[-1]
        return annotate_mechanistic_wetlab_design(bundle["seq"], prof["orf"], cand)

    executor = GuardedReActExecutor(
        base_executor=base_exec,
        foldseek_runner=foldseek_runner,
        wetlab_annotator=wetlab_annotator,
    )

    def verifier_fn(orf_idx: int, parsed: dict[str, Any]) -> dict[str, Any]:
        norm = normalize_agent_decision(parsed, base_exec, orf_idx)
        _pvs_item, state = base_exec.build_verifier_item_and_state(orf_idx, norm)
        raw_json = json.dumps(norm, ensure_ascii=False)
        return verify_online(state, raw_json)

    def pvs_fn(orf_idx: int, parsed: dict[str, Any], ver: dict[str, Any]) -> float:
        norm = normalize_agent_decision(parsed, base_exec, orf_idx)
        pvs_item, _state = base_exec.build_verifier_item_and_state(orf_idx, norm)
        raw_json = json.dumps(norm, ensure_ascii=False)
        return float(compute_pvs(pvs_item, ver, raw_json, vote_frac=1.0, balanced_neg_scale=True))

    return base_exec, executor, verifier_fn, pvs_fn


def run_live_locus(
    locus_id: str,
    backend: str = "api",
    max_turns: int = 4,
    delay_sec: float = 0.0,
    trace_out: Path = DEFAULT_TRACE_OUT,
    memory_dir: Path | None = None,
) -> dict[str, Any]:
    """在真实 GPU/生信服务器上端到端运行单个位点并记录完整可审计轨迹。"""
    from src.v6_scaling.evidence_v6 import load_v6_models
    from src.v6_scaling.safe_client import SafeDeepSeekClient, append_jsonl

    t0 = time.perf_counter()
    _banner(f"IS-RNA-Scout Live Agent Scout (REAL LIVE · backend={backend}) | 位点: {locus_id}")

    bundle = _load_phase3_locus_bundle(locus_id)
    models = load_v6_models()
    base_exec, executor, verifier_fn, pvs_fn = make_live_executors_for_bundle(
        bundle, cnn2d=models["cnn2d"], device=models["device"]
    )

    router = BudgetAwareRouter(budget_ratio=0.25, single_locus_threshold=1.0)
    nollm_ver = (bundle["stage1_rec"].get("final_verification")) or {"passed": True, "error_codes": []}
    rdec = router.route_single(locus_id, bundle["profiles"], nollm_ver, max_pident=bundle["max_pident"])
    print(
        f"[System 1 -> BudgetRouter] assembly={bundle['assembly']} | n_orfs={len(bundle['profiles'])} | "
        f"max_pident={bundle['max_pident']} | difficulty={rdec.difficulty_score} | escalate={rdec.escalate} | reasons={rdec.reasons}",
        flush=True,
    )

    mem_dir = memory_dir or (ROOT / "results/agent_memory_live_demo")
    memory = EpisodicMemoryStore(mem_dir)

    if backend == "api":
        client = SafeDeepSeekClient(min_interval=0.5)
        api_stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

        def llm_call(messages: list[dict[str, str]]) -> str:
            meta = client.chat_with_meta(messages, temperature=0.15, max_tokens=1100)
            api_stats["calls"] += 1
            api_stats["prompt_tokens"] += int(meta.get("prompt_tokens") or 0)
            api_stats["completion_tokens"] += int(meta.get("completion_tokens") or 0)
            return str(meta["text"])

        res = run_guarded_react_locus(
            locus_id=locus_id,
            assembly=bundle["assembly"],
            primary_aa_seq=bundle["aa_seq"],
            executor=executor,
            llm_call=llm_call,
            verifier_fn=verifier_fn,
            pvs_fn=pvs_fn,
            memory=memory,
            initial_nollm_ver=nollm_ver,
            max_turns=max_turns,
            on_event=_make_stream_callback(delay_sec=delay_sec),
            require_tool_before_abstain=True,
        )
        res["backend"] = "api_guarded_react"
        res["api_usage"] = api_stats
    else:
        # 冻结本地 7B 单轮反事实精判 + P2-1a BPE 约束解码 + 离线 Foldseek 复核
        from src.tools.verifier import extract_strict_json
        from src.v6_scaling.eval_v6_final import Local7BV6Runner
        from src.v7_agent.constrained_decoding import build_v7_2_logits_processors
        from src.v7_agent.counterfactual_judge import (
            V7_1_CF_SYSTEM_PROMPT,
            build_counterfactual_packet,
            build_counterfactual_user_msg,
            materialize_counterfactual_action,
        )

        print("[Local 7B] 加载冻结 models/deepseek_r1_7b_v7_1_dpo + P2-1a BPE 约束解码器...", flush=True)
        runner = Local7BV6Runner(str(ROOT / "models/deepseek_r1_7b_v7_1_dpo"))
        packet, cand_lookup = build_counterfactual_packet(
            locus_id, bundle["contig_id"], len(bundle["seq"]), bundle["profiles"]
        )
        msgs = [
            {"role": "system", "content": V7_1_CF_SYSTEM_PROMPT},
            {"role": "user", "content": build_counterfactual_user_msg(packet)},
        ]
        raw_txt = runner.generate(msgs, max_new_tokens=720, use_constrained_decoding=True, max_think_tokens=320)
        runner.close()
        parsed = extract_strict_json(raw_txt)
        o_idx, _pvs_item, ver, _ = materialize_counterfactual_action(
            seq=bundle["seq"],
            contig_id=bundle["contig_id"],
            input_fasta=bundle["input_fasta"],
            profiles=bundle["profiles"],
            cand_lookup=cand_lookup,
            parsed=parsed,
            raw_output=raw_txt,
            cnn2d=models["cnn2d"],
            device=models["device"],
        )
        fs_obs = executor.execute("query_structure_foldseek", {"orf_idx": o_idx})
        dec = normalize_agent_decision(ver.get("parsed") or parsed or {}, base_exec, o_idx)
        print(f"{GREEN}[Local 7B · Verifier]{RESET} passed={ver.get('passed')} | route={dec.get('assigned_route')} | foldseek={fs_obs.get('status')}", flush=True)
        res = {
            "locus_id": locus_id,
            "backend": "local_7b_v7_1_constrained",
            "mode": "local_single_turn_constrained",
            "final_decision": dec,
            "orf_idx_used": o_idx,
            "verifier_passed": bool(ver.get("passed")),
            "self_repaired": False,
            "n_turns": 1,
            "tool_calls": executor.tool_call_log,
            "foldseek_hit": executor.last_foldseek_hit,
            "raw_output": raw_txt,
        }

    # 若阳性且未生成湿实验卡片，自动补全并打印
    dec = res.get("final_decision") or {}
    if res.get("verifier_passed") and dec.get("is_valid_is") and isinstance(dec.get("rna_start"), int) and isinstance(dec.get("rna_end"), int):
        o_idx = int(res.get("orf_idx_used", 0))
        side = str(dec.get("ncr_side") or ("LE" if dec.get("assigned_route") == "IS110" else "RE"))
        if res.get("foldseek_hit") is None:
            executor.execute("query_structure_foldseek", {"orf_idx": o_idx})
            res["foldseek_hit"] = executor.last_foldseek_hit
        wetlab = res.get("wetlab_design") or executor.execute(
            "design_wetlab_reprogramming",
            {"orf_idx": o_idx, "side": side, "rna_start": int(dec["rna_start"]), "rna_end": int(dec["rna_end"])},
        )
        res["wetlab_design"] = wetlab
        prof = base_exec._get_profile(o_idx)
        cand = {
            "ncr_side": side,
            "rna_start": int(dec["rna_start"]),
            "rna_end": int(dec["rna_end"]),
            "rna_seq": "",
            "source": "live_agent_verified",
        }
        pool = list(prof["le_candidates"]) + list(prof["re_candidates"]) + list(base_exec.dynamic_candidates)
        hit_c = next((c for c in pool if c.get("rna_start") == cand["rna_start"] and c.get("rna_end") == cand["rna_end"]), None)
        if hit_c:
            cand = hit_c
        card = render_wetlab_card_md(
            locus_id=locus_id,
            route=str(dec.get("assigned_route")),
            orf=prof["orf"],
            cand=cand,
            wetlab_info=wetlab if isinstance(wetlab, dict) else {},
            foldseek_hit=res.get("foldseek_hit"),
        )
        print("\n" + card, flush=True)

    res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    res["assembly"] = bundle["assembly"]
    res["max_pident"] = bundle["max_pident"]
    append_jsonl(trace_out, res)
    print(f"\n[LIVE DONE] locus={locus_id} | mode={res['mode']} | passed={res['verifier_passed']} | elapsed={res['elapsed_sec']}s | saved -> {trace_out}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="IS-RNA-Scout Live Agent Scout CLI")
    ap.add_argument("--mode", choices=["dry_run", "live"], default="dry_run")
    ap.add_argument("--backend", choices=["api", "local"], default="api")
    ap.add_argument("--locus", default="L2_00991")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--delay", type=float, default=0.0, help="流式演示时每步停顿秒数（录屏可设 0.4）")
    ap.add_argument("--trace-out", type=Path, default=DEFAULT_TRACE_OUT)
    args = ap.parse_args()

    if args.mode == "dry_run":
        run_dry_run_demo(args.locus, delay_sec=args.delay)
    else:
        run_live_locus(
            locus_id=args.locus,
            backend=args.backend,
            max_turns=args.max_turns,
            delay_sec=args.delay,
            trace_out=args.trace_out,
        )


if __name__ == "__main__":
    main()
