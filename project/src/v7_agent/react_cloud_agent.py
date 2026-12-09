"""
IS-RNA-Scout v7.0 — 不受 API 限制的多轮 ReAct 工具调用与反事实对比智能体：
1. 多拷贝 ORF 支持（switch_target_orf）：彻底解决单拷贝 best_orf 漏掉双拷贝真值（如 ISEc11 / IS4321L）的 0.000 IoU 断崖；
2. 无偏双侧全候选呈现 + 反事实对比（run_counterfactual_check）：消除单侧预锁死与 Phase 0 确认偏置；
3. 实时切片折叠与连续网格束搜索（slice_and_fold / beam_search_boundary）：联动 v7.0 verifier 动态重切释放边界自由精修权；
4. Balanced PVS 多轨迹择优 + Step 5 机制环区（TBL/DBL）湿实验重编程模板注释。
"""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from Bio.Seq import Seq

from scripts.run_v5_benchmark import orient_and_cnn1d_windows, ppo_refine_window
from src.models.bayesian_calibrator import (
    AdaptiveTemperatureScaler,
    BayesianMultimodalFusion,
    EscalationPolicy,
)
from src.models.cnn2d_bppm import compute_bppm_matrix
from src.run_agent import _score_with_esm2_lora, extract_candidate_rna_window, fold_rna_viennarna
from src.tools.dna_boundary_caller import scan_is1111_subterminal_ir
from src.tools.tpn_mechanistic_scorer import (
    build_donor_junction_dna,
    compute_tpn_and_halfmatch,
    extract_internal_loop_segments,
)
from src.tools.verifier import extract_strict_json, verify_online
from src.v6_scaling.evidence_v6 import compute_pvs


V7_REACT_SYSTEM_PROMPT = """你是 IS-RNA-Scout v7.0 生物信息学多轮工具推理智能体，负责鉴定原核生物 IS110（LE 侧 Bridge RNA）与 IS1111（RE 侧 seekRNA）系统的三分类归属（IS110 / IS1111 / NEGATIVE）、极性（LE / RE）及核苷酸级 RNA 精确边界。

你拥有以下实时生信工具，可按需多轮调用以消除分歧并精修边界（最后通过 submit_final_answer 提交并接受物理校验器核验）：

可用工具调用协议（每轮如需调工具，请严格只输出一个 ```tool_call``` JSON 块；如已充分核实并准备提交最终裁决，请调用 submit_final_answer 或直接输出最终 ```json```）：
1. `switch_target_orf`: `{"tool": "switch_target_orf", "orf_idx": 1}`
   —— 切换至其他 Pfam 命中的转座酶 ORF 拷贝（当 contig 存在多拷贝 IS 元件时极关键）。
2. `inspect_sequence_and_fold`: `{"tool": "inspect_sequence_and_fold", "orf_idx": 0, "side": "LE", "rna_start": 4000, "rna_end": 4238}`
   —— 按指定 0-based 闭开区间实时切片、反向互补（负链）、运行 ViennaRNA 折叠、2D BPPM CNN 假发夹打分与 TPN 配对扫描，并返回点括号结构及上下游 60 bp DNA 侧翼。
3. `beam_search_boundary`: `{"tool": "beam_search_boundary", "orf_idx": 0, "side": "LE", "base_start": 4014, "base_end": 4238, "step_bp": 20}`
   —— 围绕当前候选窗口远端自由边界做连续网格束搜索（±20 / ±40 bp），自动返回折叠最稳定、非假发夹概率最低且 TPN 最高的 Top-4 变体坐标。
4. `run_counterfactual_check`: `{"tool": "run_counterfactual_check", "orf_idx": 0}`
   —— 对当前 ORF 并排比较“假设为 IS110 (LE)”与“假设为 IS1111 (RE)”的独立物理证据，破除 ESM-2 跨物种过自信或 2-mm IR 确认偏置。
5. `submit_final_answer`: `{"tool": "submit_final_answer", "orf_idx": 0, "answer": {"is_valid_is": true, "assigned_route": "IS110", "contig_id": "...", "strand": "+", "ncr_side": "LE", "rna_start": 4014, "rna_end": 4238, "rna_len": 224}}`
   —— 提交最终裁决。注意：rna_len 必须严格等于 rna_end - rna_start（阴性时 rna_start/rna_end/rna_len/ncr_side 全为 null）。

重要科学裁决准则：
- **绝不迷信单一模型**：若 ESM-2 偏向 IS1111 但 RE 侧 `FAKE_HAIRPIN > 0.55` 而 LE 侧 `FAKE_HAIRPIN < 0.25` 且 LE 长度更合理，必须果断采信物理 RNA 证据判为 IS110(LE)（反之亦然）！
- **多拷贝警惕**：若 `step1_all_orfs` 中有第 2 个高置信 Pfam ORF（E-value <= 1e-10），当主 ORF 两侧折叠或边界可疑时，务必调用 `switch_target_orf` 核查另一拷贝。
- **边界精修原则**：当 `beam_search_boundary` 或点括号图显示 5' 端拖着超过 25 nt 无配对单链尾巴（连续 `.`）且裁剪后 `FAKE_HAIRPIN` 显著下降、`paired_frac` 升高时，应适度裁剪至结构更紧凑的窗；但经典 IS110/IS1111 的完整双环 Bridge/seekRNA 长度通常在 **120–320 nt**，**绝不要把 140–260 nt 的完整双环过度裁剪成 `<110 nt` 的单个局部小发夹碎片**！
- **阴性拦截红线**：无 Pfam 命中或所有候选侧翼均为假发夹（`FAKE_HAIRPIN > 0.70` 且折叠无效）时，必须判为 `NEGATIVE`。"""


def build_v7_fusion(emp_tables: dict[str, Any] | None = None) -> BayesianMultimodalFusion:
    """构造 v7.0 自适应温度 + 先验去偏 + 有界 JS 散度融合器。"""
    return BayesianMultimodalFusion(
        adaptive_scaler=AdaptiveTemperatureScaler(t_in=0.85, t_ood=1.65),
        policy=EscalationPolicy(entropy_threshold=0.62, modal_kl_threshold=0.25, max_local_retries_before_escalate=2),
        empirical_tables=emp_tables or {},
        cnn2d_class_prior=[0.50, 0.25, 0.25],
        cnn2d_likelihood_power=0.65,
        use_js_divergence=True,
    )


def _eval_candidate_window(
    seq: str,
    contig_id: str,
    orf_s: int,
    orf_e: int,
    strand: str,
    side: str,
    rs: int,
    re_pos: int,
    source: str,
    cnn2d: Any,
    device: str,
    cnn1d_score: float | None = None,
    target_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """给定精确坐标切片，计算 ViennaRNA 折叠、2D BPPM CNN 概率与 TPN 配对指标。"""
    n = len(seq)
    rs = max(0, min(n - 1, int(rs)))
    re_pos = max(rs + 1, min(n, int(re_pos)))
    raw_sl = seq[rs:re_pos]
    rna_u = (str(Seq(raw_sl).reverse_complement()) if strand == "-" else raw_sl).replace("T", "U")
    fres = fold_rna_viennarna(rna_u)
    dj = build_donor_junction_dna(seq, min(rs, orf_s), max(re_pos, orf_e), tip_len=24)
    tgt_dna = (target_info or {}).get("target_dna")
    tpn = compute_tpn_and_halfmatch(rna_u, fres["viennarna_dot_bracket"], dj, target_dna=tgt_dna)
    c2d_p = cnn2d.predict_probs(compute_bppm_matrix(rna_u, size=128), device=device)
    out = {
        "contig_id": contig_id,
        "strand": strand,
        "rna_start": rs,
        "rna_end": re_pos,
        "rna_len": re_pos - rs,
        "ncr_side": side,
        "search_window": re_pos - rs,
        "rna_seq": rna_u,
        "tpn_metrics": tpn,
        "cnn2d_probs": c2d_p,
        "source": source,
        **fres,
    }
    if cnn1d_score is not None:
        out["cnn1d_score"] = round(float(cnn1d_score), 4)
    return out


def build_orf_profile(
    seq: str,
    contig_id: str,
    orf: dict[str, Any],
    s1: dict[str, Any],
    s2: dict[str, Any],
    esm_probs: dict[str, float],
    cnn1d: Any,
    cnn2d: Any,
    ppo: Any,
    fusion: BayesianMultimodalFusion,
    device: str,
    is_primary_orf: bool = True,
) -> dict[str, Any]:
    """为单个目标 ORF 构建 LE/RE 全量候选窗（含 1D Top-2、PPO、0–2mm IR 及无偏融合后验）。"""
    orf_s, orf_e, strand = int(orf["start"]), int(orf["end"]), str(orf["strand"])
    s1_orf = dict(s1)
    s1_orf["best_orf"] = orf

    if is_primary_orf:
        s2_orf = dict(s2)
    else:
        # 对非主 ORF（如多拷贝 contig 中的第 2 个 IS 拷贝）重新扫描亚末端 IR
        ir_scan = scan_is1111_subterminal_ir(seq, orf_s, orf_e, strand, max_mismatches=2)
        if ir_scan.get("found") and int(ir_scan.get("mismatches", 2)) <= 1:
            s2_orf = {
                "method": "subterminal_ir_high_conf_fallback",
                "confidence": "subterminal_ir_high_conf",
                "empty_site_hits": 0,
                "insert_start": ir_scan.get("est_insert_start"),
                "insert_end": ir_scan.get("est_insert_end"),
                "le_len": ir_scan.get("le_len"),
                "re_len": ir_scan.get("re_len"),
                "subterminal_ir": ir_scan,
            }
        else:
            s2_orf = {
                "method": "no_empty_site_low_ir_fallback",
                "confidence": "low_ir_noisy_fallback",
                "empty_site_hits": 0,
                "insert_start": None,
                "insert_end": None,
                "le_len": ir_scan.get("le_len") if ir_scan.get("found") else None,
                "re_len": ir_scan.get("re_len") if ir_scan.get("found") else None,
                "subterminal_ir": ir_scan,
            }

    le_cands: list[dict[str, Any]] = []
    re_cands: list[dict[str, Any]] = []
    seen_coords: dict[str, set[tuple[int, int]]] = {"LE": set(), "RE": set()}

    with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as tf:
        tf.write(f">{contig_id}\n{seq}\n")
        tmp_fa = tf.name

    try:
        for side, bag in [("LE", le_cands), ("RE", re_cands)]:
            # 1) Step 2 空位 / 高置信 IR / 260 nt 基准窗口
            s3_base = extract_candidate_rna_window(tmp_fa, s1_orf, s2_orf, ncr_side=side, search_window=260)
            rs_b, re_b = int(s3_base["rna_start"]), int(s3_base["rna_end"])
            if (rs_b, re_b) not in seen_coords[side]:
                seen_coords[side].add((rs_b, re_b))
                c2d_p = cnn2d.predict_probs(compute_bppm_matrix(s3_base["rna_seq"], size=128), device=device)
                s3_base["cnn2d_probs"] = c2d_p
                s3_base["source"] = s2_orf.get("method", "window_260")
                bag.append(s3_base)

            # 2) 若存在未放行的 2-mm 亚末端 IR 坐标，也保留为独立备选供双侧公平比较（不自动锁死）
            ir_sub = s2_orf.get("subterminal_ir") or {}
            if ir_sub.get("found") and ir_sub.get("est_insert_start") is not None and ir_sub.get("est_insert_end") is not None:
                ins_s, ins_e = int(ir_sub["est_insert_start"]), int(ir_sub["est_insert_end"])
                if side == "LE":
                    ir_rs, ir_re = (ins_s, orf_s) if strand == "+" else (orf_e, ins_e)
                else:
                    ir_rs, ir_re = (orf_e, ins_e) if strand == "+" else (ins_s, orf_s)
                if 70 <= (ir_re - ir_rs) <= 450 and (ir_rs, ir_re) not in seen_coords[side]:
                    seen_coords[side].add((ir_rs, ir_re))
                    bag.append(
                        _eval_candidate_window(
                            seq, contig_id, orf_s, orf_e, strand, side, ir_rs, ir_re,
                            source=f"subterminal_ir_mm{ir_sub.get('mismatches', 2)}",
                            cnn2d=cnn2d, device=device,
                        )
                    )

            # 3) 1D Dilated CNN Top-2 候选窗（v7.0 保留 Top-2，解决只保留 Top-1 漏掉高 IoU 窗问题）
            c1_wins = orient_and_cnn1d_windows(cnn1d, seq, orf_s, orf_e, strand, side, device=device)
            for idx_w, w in enumerate(c1_wins[:2]):
                rs, re_pos = int(w["rna_start"]), int(w["rna_end"])
                if (rs, re_pos) not in seen_coords[side]:
                    seen_coords[side].add((rs, re_pos))
                    bag.append(
                        _eval_candidate_window(
                            seq, contig_id, orf_s, orf_e, strand, side, rs, re_pos,
                            source=f"cnn1d_top{idx_w + 1}", cnn2d=cnn2d, device=device,
                            cnn1d_score=w.get("cnn1d_score"),
                        )
                    )

            # 4) PPO 精修窗口（仅作为候选之一加入 bag，绝不强制覆盖更低 FAKE_HAIRPIN 的窗口）
            if ppo is not None and bag:
                init_c = next((c for c in bag if str(c.get("source", "")).startswith("cnn1d")), bag[0])
                p_rs, p_re = ppo_refine_window(
                    ppo, cnn1d, seq, orf_s, orf_e, strand, side,
                    int(init_c["rna_start"]), int(init_c["rna_end"]), device=device,
                )
                if 70 <= (p_re - p_rs) <= 450 and (p_rs, p_re) not in seen_coords[side]:
                    seen_coords[side].add((p_rs, p_re))
                    bag.append(
                        _eval_candidate_window(
                            seq, contig_id, orf_s, orf_e, strand, side, p_rs, p_re,
                            source="ppo_refined", cnn2d=cnn2d, device=device,
                        )
                    )
    finally:
        Path(tmp_fa).unlink(missing_ok=True)

    # 按物理质量排序（有效折叠 > 低 FAKE_HAIRPIN > TPN）
    def _rank_c(c: dict[str, Any]) -> tuple[int, float, int]:
        v = 1 if c.get("bridge_fold_valid") else 0
        fake = float((c.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0))
        tpn = int((c.get("tpn_metrics") or {}).get("tpn_total", 0) or 0)
        return (v, round(1.0 - fake, 4), tpn)

    le_cands.sort(key=_rank_c, reverse=True)
    re_cands.sort(key=_rank_c, reverse=True)

    # 双侧综合 2D CNN 证据供贝叶斯融合（按折叠有效度挑优，而非单侧硬偏）
    best_le = le_cands[0] if le_cands else None
    best_re = re_cands[0] if re_cands else None
    best_cnn2d = None
    if best_le and best_re:
        le_q = float(best_le["cnn2d_probs"].get("IS110_FOLD", 0.0)) + (1.0 - float(best_le["cnn2d_probs"].get("FAKE_HAIRPIN", 1.0)))
        re_q = float(best_re["cnn2d_probs"].get("IS1111_FOLD", 0.0)) + (1.0 - float(best_re["cnn2d_probs"].get("FAKE_HAIRPIN", 1.0)))
        best_cnn2d = best_le["cnn2d_probs"] if le_q >= re_q else best_re["cnn2d_probs"]
    elif best_le or best_re:
        best_cnn2d = (best_le or best_re)["cnn2d_probs"]

    bayes = fusion.fuse(
        esm2_probs=esm_probs,
        ir_info=s2_orf.get("subterminal_ir"),
        le_len=s2_orf.get("le_len"),
        re_len=s2_orf.get("re_len"),
        cnn2d_probs=best_cnn2d,
        has_pfam_hit=bool(s1.get("top_hmm_hits")),
    )

    return {
        "contig_id": contig_id,
        "orf": orf,
        "step1": s1_orf,
        "step2": s2_orf,
        "bayesian_fusion": bayes,
        "le_candidates": le_cands,
        "re_candidates": re_cands,
    }


def _compact_cand_summary(c: dict[str, Any]) -> dict[str, Any]:
    cp = c.get("cnn2d_probs") or {}
    tm = c.get("tpn_metrics") or {}
    fm = c.get("bridge_fold_metrics") or {}
    return {
        "ncr_side": c.get("ncr_side"),
        "rna_start": c.get("rna_start"),
        "rna_end": c.get("rna_end"),
        "rna_len": c.get("rna_len"),
        "source": c.get("source"),
        "bridge_fold_valid": c.get("bridge_fold_valid"),
        "mfe_kcal_mol": c.get("mfe_kcal_mol"),
        "n_stems": fm.get("n_stems"),
        "paired_frac": fm.get("paired_frac"),
        "cnn2d_fake_prob": round(float(cp.get("FAKE_HAIRPIN", 1.0)), 4),
        "cnn2d_is110_prob": round(float(cp.get("IS110_FOLD", 0.0)), 4),
        "cnn2d_is1111_prob": round(float(cp.get("IS1111_FOLD", 0.0)), 4),
        "tpn_total": tm.get("tpn_total"),
    }


class V7ToolExecutor:
    """为云端 ReAct Agent 提供实时可调用的生信切片、折叠、束搜索、反事实对比与物理校验工具。"""

    def __init__(
        self,
        locus_id: str,
        contig_id: str,
        seq: str,
        input_fasta: str,
        orf_profiles: list[dict[str, Any]],
        cnn2d: Any,
        device: str,
    ):
        self.locus_id = locus_id
        self.contig_id = contig_id
        self.seq = seq
        self.input_fasta = input_fasta
        self.orf_profiles = orf_profiles
        self.cnn2d = cnn2d
        self.device = device
        self.active_orf_idx = 0
        # 缓存动态计算过的任意边界窗，供 compute_pvs 与最终状态对齐使用
        self.dynamic_candidates: list[dict[str, Any]] = []

    def _get_profile(self, orf_idx: int | None = None) -> dict[str, Any]:
        idx = self.active_orf_idx if orf_idx is None else int(orf_idx)
        idx = max(0, min(len(self.orf_profiles) - 1, idx))
        return self.orf_profiles[idx]

    def build_initial_observation(self) -> dict[str, Any]:
        prof = self._get_profile(0)
        s1 = prof["step1"]
        return {
            "locus_id": self.locus_id,
            "contig_id": self.contig_id,
            "seq_len": len(self.seq),
            "n_pfam_orfs_available": len(self.orf_profiles),
            "all_pfam_orfs": [p["orf"] for p in self.orf_profiles],
            "active_orf_idx": 0,
            "active_orf": prof["orf"],
            "step1_protein": {
                "top_hmm_hits": s1.get("top_hmm_hits", [])[:4],
                "esm2_probs": s1.get("esm2_probs"),
                "catalytic_motifs": s1.get("catalytic_motifs"),
            },
            "step2_dna_boundary": prof["step2"],
            "bayesian_fusion": prof["bayesian_fusion"],
            "le_candidates_summary": [_compact_cand_summary(c) for c in prof["le_candidates"]],
            "re_candidates_summary": [_compact_cand_summary(c) for c in prof["re_candidates"]],
        }

    def tool_switch_target_orf(self, orf_idx: int) -> dict[str, Any]:
        idx = int(orf_idx)
        if idx < 0 or idx >= len(self.orf_profiles):
            return {"error": f"orf_idx={idx} 超出范围 [0, {len(self.orf_profiles) - 1}]"}
        self.active_orf_idx = idx
        prof = self.orf_profiles[idx]
        return {
            "active_orf_idx": idx,
            "active_orf": prof["orf"],
            "step2_dna_boundary": prof["step2"],
            "bayesian_fusion": prof["bayesian_fusion"],
            "le_candidates_summary": [_compact_cand_summary(c) for c in prof["le_candidates"]],
            "re_candidates_summary": [_compact_cand_summary(c) for c in prof["re_candidates"]],
        }

    def tool_inspect_sequence_and_fold(
        self, orf_idx: int, side: str, rna_start: int, rna_end: int
    ) -> dict[str, Any]:
        prof = self._get_profile(orf_idx)
        orf = prof["orf"]
        orf_s, orf_e, strand = int(orf["start"]), int(orf["end"]), str(orf["strand"])
        rs, re_pos = int(rna_start), int(rna_end)
        if not (0 <= rs < re_pos <= len(self.seq)) or not (40 <= (re_pos - rs) <= 480):
            return {"error": f"非法区间 [{rs}, {re_pos})（长度需在 40–480 nt 且不越界 0..{len(self.seq)}）"}

        cand = _eval_candidate_window(
            self.seq, self.contig_id, orf_s, orf_e, strand, str(side).upper(),
            rs, re_pos, source="react_inspect", cnn2d=self.cnn2d, device=self.device,
        )
        self.dynamic_candidates.append(cand)
        up_dna = self.seq[max(0, rs - 60) : rs]
        dn_dna = self.seq[re_pos : min(len(self.seq), re_pos + 60)]
        return {
            **_compact_cand_summary(cand),
            "orf_idx": int(orf_idx),
            "strand": strand,
            "rna_seq_5to3": cand["rna_seq"],
            "viennarna_dot_bracket": cand["viennarna_dot_bracket"],
            "internal_loops": extract_internal_loop_segments(cand["rna_seq"], cand["viennarna_dot_bracket"], min_loop_len=5),
            "flank_upstream_60bp_raw": up_dna,
            "flank_downstream_60bp_raw": dn_dna,
        }

    def tool_beam_search_boundary(
        self, orf_idx: int, side: str, base_start: int, base_end: int, step_bp: int = 20
    ) -> dict[str, Any]:
        prof = self._get_profile(orf_idx)
        orf = prof["orf"]
        orf_s, orf_e, strand = int(orf["start"]), int(orf["end"]), str(orf["strand"])
        side_u = str(side).upper()
        step = max(8, min(50, int(step_bp)))
        bs, be = int(base_start), int(base_end)

        # 判断哪一端是紧邻 ORF 的固定端，哪一端是远端自由边界（LE 正链自由端在 start；RE 正链自由端在 end；负链反转）
        ins_len = int(prof["step2"].get("insert_len") or 0)
        min_w = 75 if ins_len > 4000 else 110
        free_is_start = (strand == "+" and side_u == "LE") or (strand == "-" and side_u == "RE")
        trials: list[tuple[int, int]] = [(bs, be)]
        for delta in (-2 * step, -step, -step // 2, step // 2, step, 2 * step):
            ns, ne = (bs + delta, be) if free_is_start else (bs, be + delta)
            if 0 <= ns < ne <= len(self.seq) and min_w <= (ne - ns) <= 440:
                trials.append((ns, ne))

        results: list[dict[str, Any]] = []
        seen = set()
        for ns, ne in trials:
            if (ns, ne) in seen:
                continue
            seen.add((ns, ne))
            cand = _eval_candidate_window(
                self.seq, self.contig_id, orf_s, orf_e, strand, side_u,
                ns, ne, source="beam_search", cnn2d=self.cnn2d, device=self.device,
            )
            self.dynamic_candidates.append(cand)
            results.append(cand)

        sub_key = "IS110_FOLD" if side_u == "LE" else "IS1111_FOLD"
        results.sort(
            key=lambda c: (
                1 if c.get("bridge_fold_valid") else 0,
                round(
                    (1.0 - float(c["cnn2d_probs"]["FAKE_HAIRPIN"]))
                    + 0.4 * float(c["cnn2d_probs"].get(sub_key, 0.0))
                    + 0.03 * float((c.get("tpn_metrics") or {}).get("tpn_total", 0) or 0),
                    4,
                ),
            ),
            reverse=True,
        )
        return {
            "orf_idx": int(orf_idx),
            "side": side_u,
            "top_beam_variants": [_compact_cand_summary(c) for c in results[:5]],
        }

    def tool_run_counterfactual_check(self, orf_idx: int = 0) -> dict[str, Any]:
        prof = self._get_profile(orf_idx)
        le_best = _compact_cand_summary(prof["le_candidates"][0]) if prof["le_candidates"] else None
        re_best = _compact_cand_summary(prof["re_candidates"][0]) if prof["re_candidates"] else None
        s2 = prof["step2"]
        esm = prof["step1"].get("esm2_probs") or {}
        notes = []
        if le_best and re_best:
            if le_best["cnn2d_fake_prob"] + 0.20 < re_best["cnn2d_fake_prob"]:
                notes.append(f"LE 假发夹概率显著低于 RE ({le_best['cnn2d_fake_prob']} vs {re_best['cnn2d_fake_prob']})，强烈支持 IS110(LE)。")
            elif re_best["cnn2d_fake_prob"] + 0.20 < le_best["cnn2d_fake_prob"]:
                notes.append(f"RE 假发夹概率显著低于 LE ({re_best['cnn2d_fake_prob']} vs {le_best['cnn2d_fake_prob']})，强烈支持 IS1111(RE)。")
        if s2.get("le_len") and s2.get("re_len"):
            if int(s2["le_len"]) > int(s2["re_len"]) + 80:
                notes.append(f"空位/IR 测得 LE={s2['le_len']} > RE={s2['re_len']}，几何特征偏向 IS110(LE)。")
            elif int(s2["re_len"]) > int(s2["le_len"]) + 80:
                notes.append(f"空位/IR 测得 RE={s2['re_len']} > LE={s2['le_len']}，几何特征偏向 IS1111(RE)。")
        ir = s2.get("subterminal_ir") or {}
        if ir.get("found") and int(ir.get("mismatches", 2)) == 2:
            notes.append("注意：当前亚末端 IR 为 2-mm 低置信弱匹配，切勿单独凭此推翻 LE 优质物理折叠。")
        return {
            "orf_idx": int(orf_idx),
            "esm2_probs": esm,
            "hypothesis_IS110_LE_best": le_best,
            "hypothesis_IS1111_RE_best": re_best,
            "counterfactual_diagnostics": notes,
        }

    def build_verifier_item_and_state(self, orf_idx: int, parsed: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
        prof = self._get_profile(orf_idx)
        le_pool = list(prof["le_candidates"]) + [c for c in self.dynamic_candidates if c.get("ncr_side") == "LE"]
        re_pool = list(prof["re_candidates"]) + [c for c in self.dynamic_candidates if c.get("ncr_side") == "RE"]

        side = str((parsed or {}).get("ncr_side") or ("RE" if prof["bayesian_fusion"]["recommended_route"] == "IS1111" else "LE"))
        pool = le_pool if side == "LE" else re_pool
        matched = None
        if isinstance(parsed, dict) and isinstance(parsed.get("rna_start"), int) and isinstance(parsed.get("rna_end"), int):
            ps, pe = parsed["rna_start"], parsed["rna_end"]
            matched = next((c for c in pool if c.get("rna_start") == ps and c.get("rna_end") == pe), None)
            if matched is None and 0 <= ps < pe <= len(self.seq) and 40 <= (pe - ps) <= 480:
                orf = prof["orf"]
                matched = _eval_candidate_window(
                    self.seq, self.contig_id, int(orf["start"]), int(orf["end"]), str(orf["strand"]),
                    side, ps, pe, source="react_custom", cnn2d=self.cnn2d, device=self.device,
                )
                self.dynamic_candidates.append(matched)
                if side == "LE":
                    le_pool.append(matched)
                else:
                    re_pool.append(matched)
        if matched is None and pool:
            matched = pool[0]

        state = {
            "input_fasta": self.input_fasta,
            "contig_seqs": {self.contig_id: self.seq},
            "step1_protein": prof["step1"],
            "step2_dna_boundary": prof["step2"],
            "step3_rna_boundary": matched or {},
        }
        pvs_item = {
            "bayesian_fusion": prof["bayesian_fusion"],
            "step1": prof["step1"],
            "step2": prof["step2"],
            "le_candidates": le_pool,
            "re_candidates": re_pool,
        }
        return pvs_item, state


def _extract_tool_call(text: str) -> dict[str, Any] | None:
    m = re.search(r"```tool_call\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except Exception:
            pass
    # 兼容直接输出包含 "tool" 键的 JSON 块
    parsed = extract_strict_json(text)
    if isinstance(parsed, dict) and "tool" in parsed:
        return parsed
    return None


def annotate_mechanistic_wetlab_design(seq: str, orf: dict[str, Any], cand: dict[str, Any] | None) -> dict[str, Any]:
    """Step 5：为阳性结果自动切出 TBL/DBL 内环区段与湿实验引导重编程参考模板。"""
    if not cand or not cand.get("rna_seq") or not cand.get("viennarna_dot_bracket"):
        return {}
    loops = extract_internal_loop_segments(cand["rna_seq"], cand["viennarna_dot_bracket"], min_loop_len=6)
    dj = build_donor_junction_dna(seq, min(int(cand["rna_start"]), int(orf["start"])), max(int(cand["rna_end"]), int(orf["end"])), tip_len=24)
    return {
        "n_internal_loops_ge6nt": len(loops),
        "candidate_tbl_dbl_loops": loops[:4],
        "donor_junction_48bp": dj,
        "tpn_metrics": cand.get("tpn_metrics"),
    }


def run_v7_react_trajectory(
    client: Any,
    executor: V7ToolExecutor,
    max_turns: int = 6,
    temperature: float = 0.2,
    max_tokens: int = 1600,
) -> dict[str, Any]:
    """执行单条 V7.0 多轮 ReAct 工具调用与物理校验闭环轨迹。"""
    init_obs = executor.build_initial_observation()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": V7_REACT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "请分析以下基因座证据。如有多拷贝 ORF、双侧分歧或可压缩的单链尾巴，请调用工具核查后再提交最终裁决：\n"
            + json.dumps(init_obs, ensure_ascii=False, separators=(",", ":")),
        },
    ]

    tool_trace: list[dict[str, Any]] = []
    final_ver: dict[str, Any] | None = None
    final_raw = ""
    final_orf_idx = executor.active_orf_idx
    pvs_item, state = executor.build_verifier_item_and_state(final_orf_idx, None)
    api_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_sec": 0.0}

    for turn in range(max_turns):
        meta = client.chat_with_meta(messages, temperature=temperature, max_tokens=max_tokens)
        api_usage["calls"] += 1
        api_usage["prompt_tokens"] += int(meta.get("prompt_tokens", 0) or 0)
        api_usage["completion_tokens"] += int(meta.get("completion_tokens", 0) or 0)
        api_usage["latency_sec"] += float(meta.get("latency_sec", 0.0) or 0.0)
        txt = meta["text"]
        messages.append({"role": "assistant", "content": txt})

        tc = _extract_tool_call(txt)
        if tc is not None and tc.get("tool") != "submit_final_answer":
            tname = str(tc.get("tool"))
            if tname == "switch_target_orf":
                tres = executor.tool_switch_target_orf(int(tc.get("orf_idx", 0)))
                final_orf_idx = executor.active_orf_idx
            elif tname == "inspect_sequence_and_fold":
                tres = executor.tool_inspect_sequence_and_fold(
                    int(tc.get("orf_idx", executor.active_orf_idx)),
                    str(tc.get("side", "LE")),
                    int(tc.get("rna_start", 0)),
                    int(tc.get("rna_end", 200)),
                )
            elif tname == "beam_search_boundary":
                tres = executor.tool_beam_search_boundary(
                    int(tc.get("orf_idx", executor.active_orf_idx)),
                    str(tc.get("side", "LE")),
                    int(tc.get("base_start", 0)),
                    int(tc.get("base_end", 200)),
                    step_bp=int(tc.get("step_bp", 20)),
                )
            elif tname == "run_counterfactual_check":
                tres = executor.tool_run_counterfactual_check(int(tc.get("orf_idx", executor.active_orf_idx)))
            else:
                tres = {"error": f"未知工具 {tname}"}
            tool_trace.append({"turn": turn, "tool": tname, "args": tc, "result": tres})
            messages.append({
                "role": "user",
                "content": f"[TOOL_RESULT:{tname}]\n" + json.dumps(tres, ensure_ascii=False, separators=(",", ":")),
            })
            continue

        # 提取最终答案（来自 submit_final_answer 或直接 JSON 输出）
        if tc is not None and tc.get("tool") == "submit_final_answer":
            final_orf_idx = int(tc.get("orf_idx", executor.active_orf_idx))
            ans_obj = tc.get("answer")
            raw_for_verify = json.dumps(ans_obj, ensure_ascii=False) if isinstance(ans_obj, dict) else txt
            parsed = ans_obj if isinstance(ans_obj, dict) else extract_strict_json(txt)
        else:
            raw_for_verify = txt
            parsed = extract_strict_json(txt)

        pvs_item, state = executor.build_verifier_item_and_state(final_orf_idx, parsed)
        ver = verify_online(state, raw_for_verify)
        final_ver = ver
        final_raw = raw_for_verify
        if ver["passed"]:
            break

        messages.append({
            "role": "user",
            "content": (
                f"[VERIFIER_FAILED] error_codes={ver['error_codes']} hints={ver['repair_hints']}。"
                "请核查工具候选与坐标跨度后修正，重新提交 submit_final_answer 或合法 JSON。"
            ),
        })

    if final_ver is None:
        # 若前几轮全部用于工具调研，追加 1 轮显式定稿指令获取模型的最终 JSON
        messages.append({
            "role": "user",
            "content": "工具探索轮次已达上限，请立即综合全部已获取的工具结果输出最终 ```json``` 裁决（不要再调用其他工具）。",
        })
        meta = client.chat_with_meta(messages, temperature=0.0, max_tokens=max_tokens)
        api_usage["calls"] += 1
        api_usage["prompt_tokens"] += int(meta.get("prompt_tokens", 0) or 0)
        api_usage["completion_tokens"] += int(meta.get("completion_tokens", 0) or 0)
        api_usage["latency_sec"] += float(meta.get("latency_sec", 0.0) or 0.0)
        txt = meta["text"]
        messages.append({"role": "assistant", "content": txt})
        tc = _extract_tool_call(txt)
        if tc is not None and tc.get("tool") == "submit_final_answer" and isinstance(tc.get("answer"), dict):
            final_orf_idx = int(tc.get("orf_idx", executor.active_orf_idx))
            parsed = tc["answer"]
            raw_for_verify = json.dumps(parsed, ensure_ascii=False)
        else:
            parsed = extract_strict_json(txt)
            raw_for_verify = txt
        pvs_item, state = executor.build_verifier_item_and_state(final_orf_idx, parsed)
        final_ver = verify_online(state, raw_for_verify)
        final_raw = raw_for_verify

    if not final_ver.get("passed") and (final_ver.get("parsed") is None):
        # 极端兜底：仅当模型完全未给出可解析 JSON 时回退到最近活跃 ORF 的最优物理假设
        prof = executor._get_profile(final_orf_idx)
        rt = prof["bayesian_fusion"]["recommended_route"]
        if rt == "NEGATIVE":
            fb = {"is_valid_is": False, "assigned_route": "NEGATIVE", "contig_id": executor.contig_id, "strand": None, "ncr_side": None, "rna_start": None, "rna_end": None, "rna_len": None}
        else:
            side = "LE" if rt == "IS110" else "RE"
            bag = prof["le_candidates"] if side == "LE" else prof["re_candidates"]
            c0 = bag[0]
            fb = {
                "is_valid_is": True, "assigned_route": rt, "contig_id": executor.contig_id,
                "strand": c0["strand"], "ncr_side": side,
                "rna_start": c0["rna_start"], "rna_end": c0["rna_end"], "rna_len": c0["rna_len"],
            }
        final_raw = json.dumps(fb, ensure_ascii=False)
        pvs_item, state = executor.build_verifier_item_and_state(final_orf_idx, fb)
        final_ver = verify_online(state, final_raw)

    pvs_score = compute_pvs(pvs_item, final_ver, final_raw, vote_frac=1.0, balanced_neg_scale=True)
    prof_used = executor._get_profile(final_orf_idx)
    wetlab = annotate_mechanistic_wetlab_design(
        executor.seq, prof_used["orf"],
        state.get("step3_rna_boundary") if (final_ver.get("parsed") or {}).get("is_valid_is") else None,
    )
    return {
        "final_verification": final_ver,
        "final_raw_output": final_raw,
        "pvs_balanced": pvs_score,
        "orf_idx_used": final_orf_idx,
        "tool_calls_count": len(tool_trace),
        "tool_trace": tool_trace,
        "wetlab_design": wetlab,
        "api_usage": api_usage,
        "messages": messages,
    }


def build_multi_orf_profiles_from_item(
    item: dict[str, Any],
    seq: str,
    cnn1d: Any,
    cnn2d: Any,
    ppo: Any,
    fusion: BayesianMultimodalFusion,
    device: str,
    esm2_adapter: str = "models/esm2_650m_lora_best",
    max_orfs: int = 2,
) -> list[dict[str, Any]]:
    """从已有 Step 1/2 缓存构建支持多拷贝 ORF 切换的 V7.0 候选档案列表（若无 Pfam 命中则返回主 ORF 档案）。"""
    s1 = item["step1"]
    s2 = item["step2"]
    contig_id = item["contig_id"]
    best_orf = s1.get("best_orf")
    if not best_orf:
        bayes = fusion.fuse(
            esm2_probs=s1.get("esm2_probs") or {"OTHER_OR_NEG": 0.98, "IS110": 0.01, "IS1111": 0.01},
            ir_info=s2.get("subterminal_ir"),
            le_len=s2.get("le_len"),
            re_len=s2.get("re_len"),
            cnn2d_probs=None,
            has_pfam_hit=False,
        )
        return [{
            "contig_id": contig_id,
            "orf": {"orf_id": "none", "start": 0, "end": 0, "strand": "+", "aa_len": 0},
            "step1": s1,
            "step2": s2,
            "bayesian_fusion": bayes,
            "le_candidates": [],
            "re_candidates": [],
        }]

    orfs_to_build: list[dict[str, Any]] = [best_orf]
    if bool(s1.get("top_hmm_hits")):
        for cand_orf in (s1.get("top_orfs") or []):
            if len(orfs_to_build) >= max_orfs:
                break
            if cand_orf.get("orf_id") == best_orf.get("orf_id"):
                continue
            if float(cand_orf.get("hmm_evalue", 1.0)) <= 1e-2 and int(cand_orf.get("aa_len", 0)) >= 120:
                orfs_to_build.append(cand_orf)

    profiles: list[dict[str, Any]] = []
    for idx, orf in enumerate(orfs_to_build):
        if idx == 0 and s1.get("esm2_probs"):
            esm_p = s1["esm2_probs"]
        else:
            dna_sub = seq[int(orf["start"]) : int(orf["end"])]
            if orf.get("strand") == "-":
                dna_sub = str(Seq(dna_sub).reverse_complement())
            aa_seq = str(Seq(dna_sub).translate()).rstrip("*")
            esm_p = _score_with_esm2_lora(aa_seq, esm2_adapter) if Path(esm2_adapter).exists() else (s1.get("esm2_probs") or {"OTHER_OR_NEG": 0.98, "IS110": 0.01, "IS1111": 0.01})
        profiles.append(
            build_orf_profile(
                seq=seq, contig_id=contig_id, orf=orf, s1=s1, s2=s2, esm_probs=esm_p,
                cnn1d=cnn1d, cnn2d=cnn2d, ppo=ppo, fusion=fusion, device=device,
                is_primary_orf=(idx == 0),
            )
        )
    return profiles
