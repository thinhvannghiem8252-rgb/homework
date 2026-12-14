"""
IS-RNA-Scout v7.x — 预算感知分位数自适应路由器（Budget-Aware Quantile Router）。

解决的问题：
- 固定熵/JS 阈值（entropy=0.68, modal_js=0.30）在 Layer 2 校准集上升级率为 12%–35%，
  但在真实野生 187 基因组 OOD 池中漂移至 72.2%（247/342），退化为近全量升级。
- 本模块为每个位点计算连续的“疑难优先级得分（difficulty_score）”，同时兼容嵌套 `profiles` 列表
  与平铺 `phase3_stage1_nollm.jsonl`（`s3_summary`）两种数据格式；
- 支持两种明确的预算语义：
  1) `strict_budget=True`：严格遵守 `actual_escalation_count <= round(n * budget_ratio)`，
     即使校验失败数高于预算上限，仍按疑难分优先分配慢轨额度；
  2) `strict_budget=False` + `always_escalate_verifier_fail=True`：优先兜底所有硬校验失败位点，
     其余名额按疑难分排序补齐预算比例。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RoutingDecision:
    locus_id: str
    escalate: bool
    difficulty_score: float
    reasons: list[str]
    rank: int = 0


def adapt_flat_phase3_record_for_router(
    rec: dict[str, Any],
    max_pident: float | None = None,
) -> dict[str, Any]:
    """将 phase3_stage1_nollm.jsonl 平铺记录无损适配为 BudgetAwareRouter 标准输入。"""
    s3 = rec.get("s3_summary") or {}
    n_orfs = max(1, int(rec.get("n_orfs_in_bag") or (2 if rec.get("is_multi_orf") else 1)))
    esc_reasons = list(rec.get("escalation_reasons") or [])
    pseudo_prof = {
        "bayesian_fusion": {
            "entropy_total": float(s3.get("entropy") or 0.0),
            "modal_js": float(s3.get("modal_js") or 0.0),
        },
        "step1": {},
        "le_candidates": [],
        "re_candidates": [],
        "flat_escalation_reasons": esc_reasons,
    }
    profiles = [pseudo_prof] + [{}] * (n_orfs - 1)
    nollm_ver = rec.get("final_verification") or {
        "passed": bool(rec.get("verifier_passed", True)),
        "error_codes": list(rec.get("error_codes") or []),
    }
    return {
        "locus_id": str(rec["locus_id"]),
        "profiles": profiles,
        "nollm_ver": nollm_ver,
        "max_pident": max_pident,
        "escalation_reasons": esc_reasons,
    }


def compute_locus_difficulty(
    profiles: list[dict[str, Any]],
    nollm_ver: dict[str, Any],
    max_pident: float | None = None,
    extra_escalation_reasons: list[str] | None = None,
) -> tuple[float, list[str]]:
    """
    计算单个位点的连续疑难优先级得分（0.0 ~ 5.0+）及结构化原因标签。
    设计原则：硬故障（verifier 未通过）> 多拷贝串联 > 跨模态拓扑冲突 > 高熵/高 JS > 远源高新颖度。
    """
    score = 0.0
    reasons: list[str] = []

    if not nollm_ver.get("passed", True):
        codes = nollm_ver.get("error_codes") or []
        score += 2.0
        reasons.append(f"VERIFIER_FAILED({','.join(codes)})")

    if len(profiles) > 1:
        score += 1.0
        reasons.append(f"MULTI_ORF(n={len(profiles)})")

    max_ent = 0.0
    max_js = 0.0
    has_conflict = False
    flat_reasons: list[str] = list(extra_escalation_reasons or [])

    for p in profiles:
        if not isinstance(p, dict):
            continue
        flat_reasons.extend(p.get("flat_escalation_reasons") or [])
        bf = p.get("bayesian_fusion") or {}
        s3 = p.get("s3_summary") or {}
        ent = float(bf.get("entropy_total") or bf.get("entropy") or s3.get("entropy") or 0.0)
        js = float(bf.get("modal_js") or bf.get("modal_kl") or s3.get("modal_js") or 0.0)
        max_ent = max(max_ent, ent)
        max_js = max(max_js, js)

        s1 = p.get("step1") or {}
        esm = s1.get("esm2_probs") or {}
        p110, p1111 = float(esm.get("IS110", 0.0)), float(esm.get("IS1111", 0.0))
        le_cands = p.get("le_candidates") or []
        re_cands = p.get("re_candidates") or []
        if max(p110, p1111) >= 0.50 and le_cands and re_cands:
            esm_side = "LE" if p110 >= p1111 else "RE"
            m0 = le_cands[0] if esm_side == "LE" else re_cands[0]
            o0 = re_cands[0] if esm_side == "LE" else le_cands[0]
            m_fake = float((m0.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", m0.get("fake_hairpin", 1.0)))
            o_fake = float((o0.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", o0.get("fake_hairpin", 1.0)))
            if bool(o0.get("bridge_fold_valid")) and (o_fake + 0.10 < m_fake):
                has_conflict = True

    if not has_conflict and any("CONFLICT" in str(r).upper() for r in flat_reasons):
        has_conflict = True

    if has_conflict:
        score += 0.9
        reasons.append("FLANK_TOPOLOGY_VS_ESM_CONFLICT")

    # 连续不确定性贡献（熵 + JS）
    score += min(max_ent, 1.1) * 0.6 + min(max_js, 1.0) * 0.8
    if max_ent >= 0.68:
        reasons.append(f"HIGH_ENTROPY({max_ent:.2f})")
    if max_js >= 0.30:
        reasons.append(f"HIGH_MODAL_JS({max_js:.2f})")

    if max_pident is not None and max_pident < 50.0:
        score += 0.45 if max_pident >= 30.0 else 0.75
        reasons.append(f"REMOTE_NOVELTY({max_pident:.1f}%)")

    return round(score, 4), reasons


class BudgetAwareRouter:
    """
    预算感知分位数路由器：
    - 批处理模式（route_batch）：按 difficulty_score 降序筛选慢轨位点；
      - `strict_budget=True`：严格控制升级数 <= round(n * budget_ratio)（硬故障优先排前，但绝不突破预算上限）；
      - `strict_budget=False` + `always_escalate_verifier_fail=True`：所有硬故障保底升级，剩余名额补齐至预算。
    - 在线单条模式（route_single）：按可配置的动态阈值决定是否进入慢轨 Agent。
    """

    def __init__(
        self,
        budget_ratio: float = 0.25,
        always_escalate_verifier_fail: bool = True,
        single_locus_threshold: float = 1.0,
        strict_budget: bool = False,
    ):
        self.budget_ratio = max(0.0, min(1.0, float(budget_ratio)))
        self.always_escalate_verifier_fail = bool(always_escalate_verifier_fail)
        self.single_locus_threshold = float(single_locus_threshold)
        self.strict_budget = bool(strict_budget)

    def route_single(
        self,
        locus_id: str,
        profiles: list[dict[str, Any]],
        nollm_ver: dict[str, Any],
        max_pident: float | None = None,
    ) -> RoutingDecision:
        score, reasons = compute_locus_difficulty(profiles, nollm_ver, max_pident=max_pident)
        esc = (not nollm_ver.get("passed", True) and self.always_escalate_verifier_fail) or (
            score >= self.single_locus_threshold
        )
        return RoutingDecision(locus_id=locus_id, escalate=esc, difficulty_score=score, reasons=reasons, rank=1)

    def route_batch(self, items: list[dict[str, Any]]) -> list[RoutingDecision]:
        """
        items 元素格式: {"locus_id": str, "profiles": list, "nollm_ver": dict, "max_pident": float | None}
        亦自动兼容 phase3_stage1_nollm.jsonl 的平铺记录（含 s3_summary 字段）。
        """
        n = len(items)
        if n == 0:
            return []
        max_esc = int(round(n * self.budget_ratio))

        scored: list[tuple[str, float, list[str], bool]] = []
        for it in items:
            if "profiles" not in it and "s3_summary" in it:
                it = adapt_flat_phase3_record_for_router(it, max_pident=it.get("max_pident"))
            lid = str(it["locus_id"])
            ver = it.get("nollm_ver") or {}
            sc, reasons = compute_locus_difficulty(
                it.get("profiles") or [],
                ver,
                max_pident=it.get("max_pident"),
                extra_escalation_reasons=it.get("escalation_reasons"),
            )
            hard_fail = not bool(ver.get("passed", True))
            scored.append((lid, sc, reasons, hard_fail))

        # 按分数降序排列（同分时硬故障优先），确定每个位点排名
        order = sorted(range(n), key=lambda i: (scored[i][1], scored[i][3]), reverse=True)
        selected_indices: set[int] = set()

        if self.strict_budget:
            for i in order[:max_esc]:
                selected_indices.add(i)
        else:
            if self.always_escalate_verifier_fail:
                for i in order:
                    if scored[i][3]:
                        selected_indices.add(i)
            for i in order:
                if len(selected_indices) >= max_esc:
                    break
                selected_indices.add(i)

        rank_map = {idx: r + 1 for r, idx in enumerate(order)}
        decisions: list[RoutingDecision] = []
        for i, (lid, sc, reasons, hard_fail) in enumerate(scored):
            if self.strict_budget:
                esc = (i in selected_indices) and (max_esc > 0)
            else:
                esc = (i in selected_indices) and (
                    self.budget_ratio > 0.0 or (self.always_escalate_verifier_fail and hard_fail)
                )
            decisions.append(
                RoutingDecision(
                    locus_id=lid,
                    escalate=esc,
                    difficulty_score=sc,
                    reasons=reasons,
                    rank=rank_map[i],
                )
            )
        return decisions
