"""
方向 1 核心算法：Verifier-Guided Test-Time Scaling（无偏 pass@k 估计 + LATS-lite PVS 引导束搜索）。

理论锚点：
- Brown et al. (2024) Large Language Monkeys: 无偏 pass@k = 1 - C(n-c, k) / C(n, k)
- Snell et al. (2024) Compute-Optimal Test-Time Scaling: 并行 BoN vs 树搜索等预算对比
- Zhou et al. (2024) LATS: 将 ReAct 工具观测与确定性 PVS 价值函数结合为宽度 B × 深度 D 束搜索
- 额外增强：LATS-lite 同一父节点分叉产生正/负子分支时，自动导出 100% 同前缀的 Step-DPO 偏好对（杜绝 Off-Prefix 污染）。
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Codex / Brown et al. (2024) 无偏 pass@k 估计器：1 - C(n-c, k) / C(n, k)。"""
    if n <= 0 or k <= 0:
        return 0.0
    if k > n:
        k = n
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def _macro_f1_3class(y_true: list[str], y_pred: list[str]) -> float:
    """无外部依赖的 3 类 Macro-F1（IS110 / IS1111 / NEGATIVE）。"""
    classes = ("NEGATIVE", "IS110", "IS1111")
    f1s: list[float] = []
    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return sum(f1s) / max(1, len(f1s))


def compute_scaling_curve(
    rollouts_by_locus: dict[str, list[dict[str, Any]]],
    k_values: tuple[int, ...] = (1, 2, 4, 8),
    correct_key: str = "is_correct",
    pvs_key: str = "pvs_score",
    passed_key: str = "verifier_passed",
) -> dict[str, Any]:
    """
    从每个位点的 N 路独立采样中，无偏计算：
    1. Oracle Coverage (pass@K) — 至少有 1 路正确的比例；
    2. PVS-BoN-K — 按 (verifier_passed, pvs_score) 冻结物理择优后的端到端准确率、
       3 类 Macro-F1（若含 gt_subtype）、阳性平均 IoU（若含 boundary_iou）及校验通过率。
    """
    curve: dict[str, dict[str, Any]] = {}
    for k in k_values:
        pass_scores: list[float] = []
        pvs_selected_correct = 0
        pvs_selected_passed = 0
        valid_loci = 0
        y_true: list[str] = []
        y_pred: list[str] = []
        pos_ious: list[float] = []

        for _, rolls in sorted(rollouts_by_locus.items()):
            if not rolls:
                continue
            valid_loci += 1
            n = len(rolls)
            c = sum(1 for r in rolls if bool(r.get(correct_key, False)))
            pass_scores.append(unbiased_pass_at_k(n, c, min(k, n)))

            # 取前 k 路执行确定性 PVS-BoN 物理择优（严格禁止偷看真值）
            sub = rolls[:k]
            best = max(
                sub,
                key=lambda r: (
                    1 if r.get(passed_key, False) else 0,
                    float(r.get(pvs_key, -1e9)),
                ),
            )
            if bool(best.get(correct_key, False)):
                pvs_selected_correct += 1
            if bool(best.get(passed_key, False)):
                pvs_selected_passed += 1

            gt = best.get("gt_subtype")
            pred = best.get("assigned_route")
            if gt is not None and pred is not None:
                y_true.append(str(gt).upper())
                y_pred.append(str(pred).upper())
                if str(gt).upper() in ("IS110", "IS1111") and best.get("boundary_iou") is not None:
                    pos_ious.append(float(best["boundary_iou"]))

        entry: dict[str, Any] = {
            "n_loci": valid_loci,
            "oracle_pass_at_k": round(sum(pass_scores) / max(1, valid_loci), 4),
            "pvs_bon_acc": round(pvs_selected_correct / max(1, valid_loci), 4),
            "pvs_bon_verifier_pass_rate": round(pvs_selected_passed / max(1, valid_loci), 4),
        }
        if y_true:
            entry["pvs_bon_macro_f1"] = round(_macro_f1_3class(y_true, y_pred), 4)
        if pos_ious:
            entry["pvs_bon_mean_iou"] = round(sum(pos_ious) / len(pos_ious), 4)
        curve[f"K={k}"] = entry
    return curve


@dataclass
class SearchNode:
    messages: list[dict[str, str]]
    depth: int
    value: float = 0.0
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    final_decision: dict[str, Any] | None = None
    verifier_passed: bool = False
    pvs_score: float = -1e9


def run_lats_pvs_search(
    initial_messages: list[dict[str, str]],
    llm_call_factory: Callable[[float], Callable[[list[dict[str, str]]], str]],
    step_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
    parse_fn: Callable[[str], tuple[dict[str, Any] | None, dict[str, Any] | None]],
    verify_and_score_fn: Callable[[dict[str, Any]], tuple[bool, float, str]],
    beam_width: int = 3,
    max_depth: int = 4,
    branch_temps: tuple[float, ...] = (0.2, 0.55, 0.8),
) -> dict[str, Any]:
    """
    LATS-lite（PVS 引导的宽度 B × 深度 D 树搜索）：
    - 在每个深度对前沿束（frontier）展开多温度分支；
    - 遇到工具调用则执行真实生信工具并扩展子节点；
    - 遇到终态 JSON 则由冻结 verifier + PVS 实时打分，未通过则把诊断反馈注入子节点继续反思；
    - 若同一父节点在同一前缀下分叉出通过/失败或高分/低分终态子分支，自动记录 100% 同前缀 DPO 对；
    - 终局返回所有已验证叶节点中 PVS 最高者（单调安全兜底）。
    """
    frontier: list[SearchNode] = [SearchNode(messages=copy.deepcopy(initial_messages), depth=0)]
    terminal_candidates: list[SearchNode] = []
    same_prefix_dpo_pairs: list[dict[str, Any]] = []
    nodes_expanded = 0

    for depth in range(1, max_depth + 1):
        next_pool: list[SearchNode] = []
        for node in frontier:
            sibling_terminals: list[tuple[str, bool, float, dict[str, Any]]] = []
            for b_idx in range(beam_width):
                temp = branch_temps[min(b_idx, len(branch_temps) - 1)]
                llm_fn = llm_call_factory(temp)
                raw = llm_fn(node.messages)
                nodes_expanded += 1
                tool_call, final_json = parse_fn(raw)

                child_msgs = copy.deepcopy(node.messages)
                child_msgs.append({"role": "assistant", "content": raw})
                child_trace = copy.deepcopy(node.tool_trace)

                if tool_call is not None:
                    t_name = str(tool_call.get("tool") or tool_call.get("name") or "")
                    t_args = tool_call.get("args") or tool_call.get("arguments") or {}
                    obs = step_executor(t_name, t_args)
                    child_trace.append(
                        {"depth": depth, "tool": t_name, "args": t_args, "obs_keys": list(obs.keys())}
                    )
                    child_msgs.append(
                        {
                            "role": "user",
                            "content": json.dumps(
                                {"tool_observation": obs, "remaining_turns": max_depth - depth},
                                ensure_ascii=False,
                            ),
                        }
                    )
                    bonus = 0.25 if obs.get("ok", True) and "error" not in obs else -0.2
                    next_pool.append(
                        SearchNode(
                            messages=child_msgs,
                            depth=depth,
                            value=node.value + bonus,
                            tool_trace=child_trace,
                        )
                    )
                elif final_json is not None:
                    passed, pvs, feedback = verify_and_score_fn(final_json)
                    sibling_terminals.append((raw, passed, pvs, final_json))
                    leaf = SearchNode(
                        messages=child_msgs,
                        depth=depth,
                        value=(10.0 if passed else 0.0) + pvs,
                        tool_trace=child_trace,
                        final_decision=final_json,
                        verifier_passed=passed,
                        pvs_score=pvs,
                    )
                    terminal_candidates.append(leaf)
                    if not passed and depth < max_depth:
                        child_msgs.append({"role": "user", "content": feedback})
                        next_pool.append(
                            SearchNode(
                                messages=child_msgs,
                                depth=depth,
                                value=pvs - 0.5,
                                tool_trace=child_trace,
                            )
                        )
                else:
                    child_msgs.append(
                        {
                            "role": "user",
                            "content": "格式错误：请输出合法的 tool_call JSON 或最终决策 JSON。",
                        }
                    )
                    next_pool.append(
                        SearchNode(
                            messages=child_msgs,
                            depth=depth,
                            value=node.value - 1.0,
                            tool_trace=child_trace,
                        )
                    )

            # 同父节点分叉提取 100% 同前缀 DPO 对（绝不跨轨迹错位嫁接）
            sib_pass = [x for x in sibling_terminals if x[1]]
            sib_fail = [x for x in sibling_terminals if not x[1]]
            if sib_pass and sib_fail:
                best_p = max(sib_pass, key=lambda x: x[2])
                worst_f = min(sib_fail, key=lambda x: x[2])
                if best_p[0] != worst_f[0]:
                    same_prefix_dpo_pairs.append(
                        {
                            "prompt": copy.deepcopy(node.messages),
                            "chosen": [{"role": "assistant", "content": best_p[0]}],
                            "rejected": [{"role": "assistant", "content": worst_f[0]}],
                            "route": str(best_p[3].get("assigned_route") or best_p[3].get("route") or "UNKNOWN"),
                            "pvs_margin": round(float(best_p[2]) - float(worst_f[2]), 4),
                            "depth": depth,
                        }
                    )

        if not next_pool:
            break
        next_pool.sort(key=lambda n: n.value, reverse=True)
        frontier = next_pool[:beam_width]

    if terminal_candidates:
        best = max(
            terminal_candidates,
            key=lambda n: (1 if n.verifier_passed else 0, n.pvs_score),
        )
        return {
            "decision": best.final_decision,
            "verifier_passed": best.verifier_passed,
            "pvs_score": best.pvs_score,
            "tool_trace": best.tool_trace,
            "nodes_expanded": nodes_expanded,
            "terminal_count": len(terminal_candidates),
            "messages": best.messages,
            "same_prefix_dpo_pairs": same_prefix_dpo_pairs,
        }

    return {
        "decision": None,
        "verifier_passed": False,
        "pvs_score": -1e9,
        "tool_trace": [],
        "nodes_expanded": nodes_expanded,
        "terminal_count": 0,
        "messages": initial_messages,
        "same_prefix_dpo_pairs": same_prefix_dpo_pairs,
    }
