"""
IS-RNA-Scout v5.0 — 多假设主动编排 + DeepSeek 本地 7B / 云端 API 双脑级联路由器
核心职责：
1) 解除 Step 2 单窗口锁定：向智能体暴露 Top-2 候选 ORF 与 LE/RE 多组候选窗口（含 1D/2D CNN 与贝叶斯冲突熵）；
2) 快慢双脑级联（Dual-Brain Cascade）：
   - 低熵样本（~75-80%）由本地 4-bit DeepSeek-7B 零成本闭环完成；
   - 高不确定性样本（贝叶斯冲突熵超阈值 / 多拷贝 ORF 歧义 / 本地 7B 连续 2 轮 Verifier 失败）自动升级云端 deepseek-pro API 二次仲裁；
3) 自动将云端成功纠错轨迹写入蒸馏缓冲池，反哺本地 7B 持续进化。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class DualBrainStats:
    total: int = 0
    local_only: int = 0
    escalated_to_cloud: int = 0
    cloud_rescued: int = 0
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "local_only": self.local_only,
            "escalated_to_cloud": self.escalated_to_cloud,
            "cloud_call_ratio": round(self.escalated_to_cloud / max(1, self.total), 4),
            "cloud_rescued": self.cloud_rescued,
        }


class DualBrainOrchestrator:
    def __init__(
        self,
        local_runner: Callable[[dict[str, Any]], dict[str, Any]],
        cloud_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        distill_log_path: str | Path | None = None,
    ):
        self.local_runner = local_runner
        self.cloud_runner = cloud_runner
        self.distill_log_path = Path(distill_log_path) if distill_log_path else None
        self.stats = DualBrainStats()

    def build_multi_hypothesis_packet(
        self,
        locus_id: str,
        top_orfs: list[dict[str, Any]],
        bayesian_report: dict[str, Any],
        le_candidates: list[dict[str, Any]],
        re_candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """构建暴露给 DeepSeek 的多假设主动决策包（取代 v4.0 单窗口锁定）。"""
        multi_orf_ambiguity = (
            len(top_orfs) >= 2
            and float(top_orfs[1].get("hmm_evalue", 1.0)) < 1e-10
            and abs(int(top_orfs[0].get("start", 0)) - int(top_orfs[1].get("start", 0))) > 800
        )
        return {
            "locus_id": locus_id,
            "top_orfs": top_orfs[:2],
            "multi_orf_ambiguity": multi_orf_ambiguity,
            "bayesian_fusion": bayesian_report,
            "candidate_windows": {
                "LE": le_candidates[:2],
                "RE": re_candidates[:2],
            },
        }

    def run_locus(self, packet: dict[str, Any]) -> dict[str, Any]:
        self.stats.total += 1
        bayes = packet.get("bayesian_fusion") or {}
        pre_escalate_reasons = list(bayes.get("escalation_reasons") or [])
        if packet.get("multi_orf_ambiguity"):
            pre_escalate_reasons.append("MULTI_ORF_COPY_AMBIGUITY")

        # Step A: 先由本地 DeepSeek-7B（快脑）尝试推理
        local_res = self.local_runner(packet)
        local_passed = bool((local_res.get("final_verification") or {}).get("passed", False))
        n_attempts = int(local_res.get("n_attempts", 1))

        need_cloud = False
        if not local_passed:
            pre_escalate_reasons.append(f"LOCAL_7B_FAILED_AFTER_{n_attempts}_ATTEMPTS")
            need_cloud = True
        elif bayes.get("escalate_to_cloud") or packet.get("multi_orf_ambiguity"):
            need_cloud = True

        if need_cloud and self.cloud_runner is not None:
            self.stats.escalated_to_cloud += 1
            self.stats.reasons.extend(pre_escalate_reasons)
            cloud_res = self.cloud_runner(packet)
            cloud_passed = bool((cloud_res.get("final_verification") or {}).get("passed", False))
            if cloud_passed and not local_passed:
                self.stats.cloud_rescued += 1

            # 若云端仲裁通过，自动沉淀进蒸馏缓冲池反哺本地 7B
            if cloud_passed and self.distill_log_path is not None:
                self.distill_log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.distill_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "locus_id": packet.get("locus_id"),
                        "escalation_reasons": pre_escalate_reasons,
                        "local_output": local_res.get("final_raw_output"),
                        "cloud_output": cloud_res.get("final_raw_output"),
                    }, ensure_ascii=False) + "\n")

            cloud_res["brain_used"] = "cloud_escalated"
            cloud_res["escalation_reasons"] = pre_escalate_reasons
            return cloud_res

        self.stats.local_only += 1
        local_res["brain_used"] = "local_7b"
        local_res["escalation_reasons"] = []
        return local_res
