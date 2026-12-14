"""
IS-RNA-Scout v7.x — 护栏约束多轮 ReAct 科学智能体（Guarded ReAct Orchestrator）。

工程与科研加固要点（对齐冻结 v7.1 底层真实接口与 0.00% 数值幻觉底线）：
1. 严格对齐 `src/tools/verifier.py` Schema（`assigned_route`、`is_valid_is`、`contig_id`、`strand`、
   `ncr_side`、`rna_start`、`rna_end`、`rna_len`），同时向下兼容旧 `"route"` 键名，并在校验前由
   `normalize_agent_decision()` 确定性补全 `contig_id`/`strand`/`rna_len = rna_end - rna_start`；
2. 完整适配 `V7ToolExecutor.tool_beam_search_boundary(orf_idx, side, base_start, base_end, step_bp)`
   真实签名与轻量 Mock 签名，避免 `TypeError`；
3. 生物学严谨的跨位点情景记忆：命中 `(assembly, protein_sha1)` 同源拷贝时，若提供
   `paralog_flank_verifier`，先对新拷贝实际侧翼做毫秒级 `verify_online` 复核：
   - 侧翼完好 -> `paralog_verified_hit`（0 轮复用并携带当前拷贝真实坐标）；
   - 侧翼截短/破损 -> `paralog_flank_degraded`（自动转入慢轨 Guarded ReAct 核验，杜绝假基因漏判）；
4. 融合 `PVS-BoN` 择优与诊断驱动多轮自修复（`run_guarded_react_bon`），防止“首轮偷懒判 NEGATIVE 即 break”。
"""
from __future__ import annotations

import inspect
import json
import re
from typing import Any, Callable

from src.v7_agent.episodic_memory import EpisodicMemoryStore

# ---------------------------------------------------------------------------
# 1. Verifier 错误码 -> 诊断提示与建议工具映射（诊断驱动自修复核心）
# ---------------------------------------------------------------------------
DIAGNOSTIC_PLAYBOOK: dict[str, dict[str, Any]] = {
    "ERR_WRONG_FLANK": {
        "hint": "当前所选侧翼与转座酶亚型极性矛盾（IS110 应为 LE，IS1111 应为 RE）。请先对比双侧反事实证据或检查是否存在其他 ORF。",
        "suggested_tools": ["run_counterfactual_check", "switch_target_orf"],
    },
    "ERR_POOR_BRIDGE_FOLD": {
        "hint": "当前候选 RNA 二级结构茎环不足或假发夹概率偏高。请对该侧翼执行局部束搜索重折，或切换至其他串联 ORF 拷贝核验。",
        "suggested_tools": ["beam_search_boundary", "switch_target_orf", "run_counterfactual_check"],
    },
    "ERR_RNA_LEN_OUT_OF_RANGE": {
        "hint": "预测 RNA 长度超出合法生理区间 [100, 450] nt。请使用 beam_search_boundary 重搜合理长度区间边界。",
        "suggested_tools": ["beam_search_boundary"],
    },
    "ERR_SIDE_COORD_MISMATCH": {
        "hint": "预测起止坐标与声称侧翼方向不一致。禁止手算坐标，请从工具返回候选列表中选择或重跑 beam_search_boundary。",
        "suggested_tools": ["run_counterfactual_check", "beam_search_boundary"],
    },
    "ERR_NUMERIC_HALLUCINATION": {
        "hint": "检测到坐标算术幻觉。请严格引用工具返回的候选坐标，切勿自由拼写起止位置。",
        "suggested_tools": ["run_counterfactual_check"],
    },
    "ERR_INVALID_ROUTE": {
        "hint": "assigned_route 字段非法，仅允许 'IS110' / 'IS1111' / 'NEGATIVE'（禁止填 LE/RE）。",
        "suggested_tools": ["run_counterfactual_check"],
    },
    "ERR_MISSING_FIELDS": {
        "hint": "输出 JSON 缺少必需字段（assigned_route, is_valid_is, orf_idx, ncr_side, rna_start, rna_end）。",
        "suggested_tools": ["run_counterfactual_check"],
    },
    "ERR_ROUTE_VALIDITY_CONFLICT": {
        "hint": "is_valid_is 与 assigned_route 矛盾：NEGATIVE 时 is_valid_is 必须为 false，IS110/IS1111 时必须为 true。",
        "suggested_tools": ["run_counterfactual_check"],
    },
}

GUARDED_REACT_SYSTEM_PROMPT = """你是 IS-RNA-Scout Guarded ReAct 科学智能体，负责鉴定原核 IS110 (LE Bridge RNA) 与 IS1111 (RE seekRNA) 基因编辑系统。
工作模式：最多执行 4 轮 [Thought -> Tool Call -> Observation -> Verify] 闭环。
可用工具（每轮仅调用 1 个，用 ```tool_call {"tool": "...", "args": {...}} ``` 输出）：
1. switch_target_orf(orf_idx: int) — 切换考察同位点其他串联 ORF 拷贝
2. run_counterfactual_check(orf_idx: int) — 并排对比该 ORF 的 LE(IS110) 与 RE(IS1111) 反事实物理证据
3. beam_search_boundary(orf_idx: int, side: "LE"|"RE", base_start: int, base_end: int, step_bp: int=20) — 对指定侧翼局部重搜 RNA 边界并重折 ViennaRNA（若省略 base_start/base_end 将自动从当前侧翼 Top-1 候选出发）
4. inspect_sequence_and_fold(orf_idx: int, side: "LE"|"RE", rna_start: int, rna_end: int) — 实时切片并计算精确折叠与假发夹概率
5. query_structure_foldseek(orf_idx: int) — 对远源(<50%)或存疑蛋白调用离线 Foldseek 进行 3D 结构确证
6. design_wetlab_reprogramming(orf_idx: int, side: "LE"|"RE", rna_start: int, rna_end: int) — 为已确证阳性系统生成 TBL/DBL 内环与湿实验验证卡片

终态输出规则（当你准备给出最终裁决时，输出 ```json {...} ```，不要同时输出 tool_call）：
- 必填字段：assigned_route ("IS110"|"IS1111"|"NEGATIVE"), is_valid_is (bool), orf_idx (int), ncr_side ("LE"|"RE"|null), rna_start (int|null), rna_end (int|null), confidence (float 0-1), rationale (string)。
- 生物物理纪律：
  1) 当 is_valid_is=false 时，assigned_route 必须为 "NEGATIVE"，ncr_side/rna_start/rna_end 均为 null；
  2) 当 is_valid_is=true 时，IS110 优先 LE、IS1111 优先 RE，rna_start 与 rna_end 必须严格来自工具返回的合法候选坐标（禁止手算编造坐标）；
  3) 若首轮存在校验失败、多拷贝 ORF 或蛋白-RNA 极性冲突，请先调用至少 1 个诊断工具核实证据，切勿未经核查直接判 NEGATIVE；
  4) 若 verifier 返回错误诊断码，请先在 <think> 中反思根因，再调用建议工具修复，切勿重复提交同一错误答案。
"""


def build_verifier_feedback(error_codes: list[str], extra_context: str = "") -> dict[str, Any]:
    """将 verifier.py 的错误码转换为结构化反思提示与推荐工具清单。"""
    hints: list[str] = []
    suggested: list[str] = []
    for code in error_codes:
        entry = DIAGNOSTIC_PLAYBOOK.get(code)
        if entry:
            hints.append(f"[{code}] {entry['hint']}")
            for t in entry["suggested_tools"]:
                if t not in suggested:
                    suggested.append(t)
    if not hints and error_codes:
        hints.append(f"校验未通过（{', '.join(error_codes)}），请核对物理证据并重新调用工具核验。")
        suggested = ["run_counterfactual_check"]
    return {
        "verifier_passed": False,
        "error_codes": list(error_codes),
        "diagnostic_hints": hints,
        "suggested_tools": suggested,
        "extra_context": extra_context,
    }


def normalize_agent_decision(
    parsed: dict[str, Any],
    base_executor: Any | None = None,
    orf_idx: int | None = None,
) -> dict[str, Any]:
    """
    统一规范 Agent 终态 JSON 字段，确保与 `src/tools/verifier.py` 100% 兼容且零算术幻觉：
    - 同步填充 `assigned_route` 与 `route`（向下兼容历史单测与新代码）；
    - 自动从活动 ORF 确定性补全 `contig_id`、`strand` 及 `rna_len = rna_end - rna_start`（阳性时）。
    """
    norm = dict(parsed)
    route_val = norm.get("assigned_route") or norm.get("route")
    if route_val is not None:
        norm["assigned_route"] = str(route_val)
        norm["route"] = str(route_val)

    idx = int(norm.get("orf_idx", orf_idx if orf_idx is not None else getattr(base_executor, "active_orf_idx", 0)))
    norm["orf_idx"] = idx

    if norm.get("is_valid_is") is True:
        prof = None
        profs = getattr(base_executor, "orf_profiles", None) or []
        if 0 <= idx < len(profs):
            prof = profs[idx]
        orf = (prof or {}).get("orf") or {}
        if not norm.get("contig_id"):
            norm["contig_id"] = str(
                getattr(base_executor, "contig_id", None)
                or (prof or {}).get("contig_id")
                or orf.get("contig_id")
                or getattr(base_executor, "locus_id", "UNKNOWN")
            )
        if not norm.get("strand") and orf.get("strand"):
            norm["strand"] = str(orf["strand"])
        if isinstance(norm.get("rna_start"), int) and isinstance(norm.get("rna_end"), int):
            norm["rna_len"] = int(norm["rna_end"]) - int(norm["rna_start"])
    return norm


def extract_tool_call_or_final_json(text: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """
    解析单轮 LLM 输出，返回 (tool_call, final_json)：
    - 若存在 ```tool_call {...} ``` 或 JSON 中包含 "tool" 键，解析为 tool_call；
    - 否则解析最后一个合法 ```json {...} ```（或末段平衡 JSON）作为 final_json。
    """
    m_tc = re.search(r"```tool_call\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if m_tc:
        try:
            obj = json.loads(m_tc.group(1))
            if isinstance(obj, dict) and "tool" in obj:
                return obj, None
        except json.JSONDecodeError:
            pass

    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for raw in reversed(blocks):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                if "tool" in obj:
                    return obj, None
                return None, obj
        except json.JSONDecodeError:
            continue

    # 兜底：若未包 fenced block，扫描末段平衡 JSON 对象
    for m in reversed(list(re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, flags=re.DOTALL))):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and ("tool" in obj or "assigned_route" in obj or "route" in obj):
                if "tool" in obj:
                    return obj, None
                return None, obj
        except json.JSONDecodeError:
            continue
    return None, None


def render_wetlab_card_md(
    locus_id: str,
    route: str,
    orf: dict[str, Any],
    cand: dict[str, Any],
    wetlab_info: dict[str, Any],
    foldseek_hit: dict[str, Any] | None = None,
) -> str:
    """将湿实验重编程注释升级为面向合成生物学研究者的可读卡片（Markdown）。"""
    loops = wetlab_info.get("candidate_tbl_dbl_loops") or []
    dj = wetlab_info.get("donor_junction_48bp") or "N/A"
    tpn = wetlab_info.get("tpn_metrics") or {}
    anchor_src = str(cand.get("source") or "unknown")
    caution = (
        "DNA 空位/IR 物理锚定可信度高，可直接设计双质粒重组验证。"
        if ("empty_site" in anchor_src or "ir" in anchor_src)
        else "当前边界无直接空位支持，建议优先通过 RNA-seq 或 5'-RACE 确认精确转录起止位点后再合成。"
    )
    rna_len = len(cand.get("rna_seq") or "") or (
        int(cand["rna_end"]) - int(cand["rna_start"])
        if isinstance(cand.get("rna_start"), int) and isinstance(cand.get("rna_end"), int)
        else "?"
    )
    lines = [
        f"### 湿实验重编程交付卡片（{locus_id} · {route}）",
        f"- **转座酶 ORF**：`[{orf.get('start')}, {orf.get('end')}) ({orf.get('strand', '+')})` | 长度 `{orf.get('aa_len', '?')} aa`",
        f"- **引导 RNA 边界**：`{cand.get('ncr_side', '?')} [{cand.get('rna_start')}, {cand.get('rna_end')})` | 长度 `{rna_len} nt` | MFE `{cand.get('mfe_kcal_mol', 'N/A')} kcal/mol`",
        f"- **候选 TBL/DBL 内环（≥6 nt，共 {wetlab_info.get('n_internal_loops_ge6nt', len(loops))} 段）**：",
    ]
    for idx, lp in enumerate(loops[:4], 1):
        lines.append(f"  - Loop #{idx}: `{lp}`")
    lines.append(f"- **48 bp 供体连接区（Donor Junction）**：`{dj}`")
    if tpn:
        lines.append(f"- **TPN 配对指标**：`{json.dumps(tpn, ensure_ascii=False)}`")
    if foldseek_hit:
        lines.append(
            f"- **离线 Foldseek 3D 确证**：Top-1 `{foldseek_hit.get('target')}` "
            f"(alnTM=`{foldseek_hit.get('alntmscore')}`, E=`{foldseek_hit.get('evalue')}`, prob=`{foldseek_hit.get('prob')}`)"
        )
    lines.append(f"- **实验设计提示**：{caution}")
    return "\n".join(lines)


class GuardedReActExecutor:
    """
    包装现有 `V7ToolExecutor`（或兼容协议的轻量 Mock/适配器），统一暴露 6 个工具并记录工具调用统计。
    自动适配 `tool_beam_search_boundary` 的真实签名 `(orf_idx, side, base_start, base_end, step_bp)`。
    """

    ALLOWED_TOOLS = {
        "switch_target_orf",
        "run_counterfactual_check",
        "beam_search_boundary",
        "inspect_sequence_and_fold",
        "query_structure_foldseek",
        "design_wetlab_reprogramming",
    }

    def __init__(
        self,
        base_executor: Any,
        foldseek_runner: Callable[[int], dict[str, Any]] | None = None,
        wetlab_annotator: Callable[[int, str, int, int], dict[str, Any]] | None = None,
    ):
        self.base = base_executor
        self.foldseek_runner = foldseek_runner
        self.wetlab_annotator = wetlab_annotator
        self.tool_call_log: list[dict[str, Any]] = []
        self.last_foldseek_hit: dict[str, Any] | None = None
        self.last_wetlab_design: dict[str, Any] | None = None

    def _infer_default_base_span(self, orf_idx: int, side: str) -> tuple[int, int]:
        """当 LLM 调用 beam_search_boundary 未显式给 base_start/base_end 时，从活动 ORF 候选池安全推导起点。"""
        profs = getattr(self.base, "orf_profiles", None) or []
        if 0 <= orf_idx < len(profs):
            p = profs[orf_idx]
            pool = p.get("le_candidates") if side == "LE" else p.get("re_candidates")
            if pool:
                c0 = pool[0]
                if isinstance(c0.get("rna_start"), int) and isinstance(c0.get("rna_end"), int):
                    return int(c0["rna_start"]), int(c0["rna_end"])
            orf = p.get("orf") or {}
            os_, oe_, st = int(orf.get("start", 200)), int(orf.get("end", 1000)), str(orf.get("strand", "+"))
            seq_len = len(getattr(self.base, "seq", "") or "") or (oe_ + 500)
            if (st == "+" and side == "LE") or (st == "-" and side == "RE"):
                return max(0, os_ - 220), os_
            return oe_, min(seq_len, oe_ + 220)
        return 0, 220

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        tname = str(tool_name or "").strip()
        args = dict(args or {})
        if tname not in self.ALLOWED_TOOLS:
            res = {"error": f"未知工具 '{tname}'，允许工具：{sorted(self.ALLOWED_TOOLS)}"}
            self.tool_call_log.append({"tool": tname, "args": args, "ok": False})
            return res

        try:
            if tname == "switch_target_orf":
                res = self.base.tool_switch_target_orf(int(args.get("orf_idx", 0)))
            elif tname == "run_counterfactual_check":
                res = self.base.tool_run_counterfactual_check(int(args.get("orf_idx", self.base.active_orf_idx)))
            elif tname == "beam_search_boundary":
                orf_idx = int(args.get("orf_idx", self.base.active_orf_idx))
                side = str(args.get("side", "LE")).upper()
                fn = self.base.tool_beam_search_boundary
                params = inspect.signature(fn).parameters
                if "base_start" in params and "base_end" in params:
                    def_s, def_e = self._infer_default_base_span(orf_idx, side)
                    bs = int(args.get("base_start", def_s))
                    be = int(args.get("base_end", def_e))
                    step_bp = int(args.get("step_bp", 20))
                    res = fn(orf_idx=orf_idx, side=side, base_start=bs, base_end=be, step_bp=step_bp)
                else:
                    res = fn(
                        orf_idx=orf_idx,
                        side=side,
                        min_len=int(args.get("min_len", 110)),
                        max_len=int(args.get("max_len", 400)),
                    )
            elif tname == "inspect_sequence_and_fold":
                orf_idx = int(args.get("orf_idx", self.base.active_orf_idx))
                side = str(args.get("side", "LE")).upper()
                def_s, def_e = self._infer_default_base_span(orf_idx, side)
                res = self.base.tool_inspect_sequence_and_fold(
                    orf_idx=orf_idx,
                    side=side,
                    rna_start=int(args.get("rna_start", def_s)),
                    rna_end=int(args.get("rna_end", def_e)),
                )
            elif tname == "query_structure_foldseek":
                orf_idx = int(args.get("orf_idx", self.base.active_orf_idx))
                if self.foldseek_runner is not None:
                    res = self.foldseek_runner(orf_idx)
                    if isinstance(res, dict) and res.get("top1"):
                        self.last_foldseek_hit = res["top1"]
                else:
                    res = {"status": "skipped", "reason": "offline_foldseek_runner_not_configured"}
            elif tname == "design_wetlab_reprogramming":
                orf_idx = int(args.get("orf_idx", self.base.active_orf_idx))
                side = str(args.get("side", "LE")).upper()
                def_s, def_e = self._infer_default_base_span(orf_idx, side)
                rs = int(args.get("rna_start", def_s))
                re_ = int(args.get("rna_end", def_e))
                if self.wetlab_annotator is not None:
                    res = self.wetlab_annotator(orf_idx, side, rs, re_)
                else:
                    res = {"status": "not_configured"}
                self.last_wetlab_design = res
            else:
                res = {"error": f"未实现工具 {tname}"}
            ok = "error" not in res
        except Exception as exc:
            res = {"error": f"工具 {tname} 执行异常: {exc}"}
            ok = False

        self.tool_call_log.append({"tool": tname, "args": args, "ok": ok})
        return res


def run_guarded_react_locus(
    locus_id: str,
    assembly: str,
    primary_aa_seq: str,
    executor: GuardedReActExecutor,
    llm_call: Callable[[list[dict[str, str]]], str],
    verifier_fn: Callable[[int, dict[str, Any]], dict[str, Any]],
    pvs_fn: Callable[[int, dict[str, Any], dict[str, Any]], float] | None = None,
    memory: EpisodicMemoryStore | None = None,
    initial_nollm_ver: dict[str, Any] | None = None,
    max_turns: int = 4,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    paralog_flank_verifier: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    require_tool_before_abstain: bool = False,
) -> dict[str, Any]:
    """
    执行单基因座的 Guarded ReAct 闭环：
    1) 优先查 EpisodicMemoryStore 同基因组多拷贝签名：
       - 若未配置 `paralog_flank_verifier`（轻量单测模式），直接复用；
       - 若配置了 `paralog_flank_verifier`（真实基因组模式），毫秒级核验当前拷贝实际侧翼：
         * 通过 -> `paralog_verified_hit`（0 轮复用并附带当前拷贝真实坐标）；
         * 失败 -> `paralog_flank_degraded`（自动转入慢轨 Guarded ReAct 核查，绝不漏判退化拷贝）；
    2) 否则构建初始观察 + 历史反思记忆 + 首轮校验诊断（如有），进入最多 `max_turns` 轮 ReAct；
    3) 每次终态 JSON 经 `normalize_agent_decision` 补齐确定性字段后过 `verifier_fn` 硬校验，
       失败则把诊断码与建议工具喂回下一轮；
    4) 结束时按 PVS 单调安全兜底输出最终结果与完整可审计轨迹。
    """
    def emit(ev: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(ev)

    paralog_flank_note = ""
    paralog_status = "none"

    # Step 0: 跨位点多拷贝签名记忆检索（带生物学侧翼物理复核）
    if memory is not None:
        paralog_hit = memory.lookup_paralog(assembly, primary_aa_seq)
        if paralog_hit is not None:
            if paralog_flank_verifier is None:
                emit({"type": "memory_hit", "locus_id": locus_id, "hit": paralog_hit})
                return {
                    "locus_id": locus_id,
                    "mode": "episodic_memory_paralog_hit",
                    "paralog_flank_status": "paralog_verified_hit",
                    "paralog_of": paralog_hit["canonical_locus_id"],
                    "final_decision": {
                        "assigned_route": paralog_hit["route"],
                        "route": paralog_hit["route"],
                        "is_valid_is": paralog_hit["route"] in ("IS110", "IS1111"),
                        "ncr_side": paralog_hit["ncr_side"],
                        "rna_len": paralog_hit["rna_len"],
                    },
                    "verifier_passed": True,
                    "self_repaired": False,
                    "n_turns": 0,
                    "tool_calls": [],
                    "trajectory": [],
                }

            flank_chk = paralog_flank_verifier(paralog_hit)
            if flank_chk.get("passed"):
                dec = normalize_agent_decision(flank_chk["decision"], executor.base, flank_chk.get("orf_idx", 0))
                emit({"type": "memory_hit", "locus_id": locus_id, "hit": paralog_hit, "flank_verified": True})
                return {
                    "locus_id": locus_id,
                    "mode": "episodic_memory_paralog_hit",
                    "paralog_flank_status": "paralog_verified_hit",
                    "paralog_of": paralog_hit["canonical_locus_id"],
                    "orf_idx_used": int(flank_chk.get("orf_idx", 0)),
                    "final_decision": dec,
                    "pvs_score": float(flank_chk.get("pvs_score", 1.0)),
                    "verifier_passed": True,
                    "self_repaired": False,
                    "n_turns": 0,
                    "tool_calls": [],
                    "foldseek_hit": {"target": paralog_hit.get("foldseek_top1")} if paralog_hit.get("foldseek_top1") else None,
                    "trajectory": [],
                }
            # 蛋白完全相同但新拷贝侧翼退化/未过校验 -> 标记并进入慢轨复核
            paralog_status = "paralog_flank_degraded"
            paralog_flank_note = (
                f"注意：该位点蛋白与同基因组已确证拷贝 {paralog_hit['canonical_locus_id']} ({paralog_hit['route']}-{paralog_hit['ncr_side']}) "
                f"完全相同，但当前拷贝实际侧翼未通过快速物理校验（errors={flank_chk.get('error_codes')}），"
                "请用工具核查是否属于侧翼截短退化拷贝（NEGATIVE）或需束搜索重定位边界。"
            )
            emit({"type": "memory_flank_degraded", "locus_id": locus_id, "hit": paralog_hit, "errors": flank_chk.get("error_codes", [])})

    init_obs = executor.base.build_initial_observation()
    query_tags: list[str] = []
    if int(init_obs.get("n_pfam_orfs_available", 1)) > 1:
        query_tags.append("MULTI_ORF")
    if paralog_status == "paralog_flank_degraded":
        query_tags.append("PARALOG_FLANK_DEGRADED")
    initial_errors: list[str] = []
    if initial_nollm_ver and not initial_nollm_ver.get("passed", True):
        initial_errors = list(initial_nollm_ver.get("error_codes") or [])
        query_tags.extend(initial_errors)

    mem_prompt = memory.format_reflections_for_prompt(query_tags, top_k=2) if memory is not None else ""
    sys_msg = GUARDED_REACT_SYSTEM_PROMPT + ("\n\n" + mem_prompt if mem_prompt else "")

    user_payload: dict[str, Any] = {"initial_observation": init_obs}
    if initial_errors:
        user_payload["initial_nollm_verifier_feedback"] = build_verifier_feedback(initial_errors)
    if paralog_flank_note:
        user_payload["paralog_memory_warning"] = paralog_flank_note

    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]

    trajectory: list[dict[str, Any]] = []
    best_valid: dict[str, Any] | None = None
    best_pvs: float = -1e9
    ever_failed_verifier = bool(initial_errors)
    nudged_abstain = False

    for turn in range(1, max_turns + 1):
        reply = llm_call(messages)
        messages.append({"role": "assistant", "content": reply})

        tool_call, final_json = extract_tool_call_or_final_json(reply)
        step_rec: dict[str, Any] = {"turn": turn, "assistant_reply": reply}

        if tool_call is not None:
            tname = str(tool_call.get("tool") or "")
            targs = tool_call.get("args") or {}
            emit({"type": "tool_call", "turn": turn, "tool": tname, "args": targs})
            obs = executor.execute(tname, targs)
            step_rec["action_type"] = "tool_call"
            step_rec["tool"] = tname
            step_rec["args"] = targs
            step_rec["observation"] = obs
            trajectory.append(step_rec)
            emit({"type": "observation", "turn": turn, "tool": tname, "observation": obs})
            messages.append(
                {
                    "role": "user",
                    "content": json.dumps({"tool_observation": obs, "remaining_turns": max_turns - turn}, ensure_ascii=False),
                }
            )
            continue

        if final_json is not None:
            norm_json = normalize_agent_decision(final_json, executor.base)
            orf_idx = int(norm_json.get("orf_idx", executor.base.active_orf_idx))

            # 防止在首轮失败/多拷贝场景下未调用任何工具就草率判 NEGATIVE
            if (
                require_tool_before_abstain
                and not nudged_abstain
                and turn < max_turns
                and len(executor.tool_call_log) == 0
                and norm_json.get("assigned_route") == "NEGATIVE"
                and (initial_errors or int(init_obs.get("n_pfam_orfs_available", 1)) > 1)
            ):
                nudged_abstain = True
                step_rec["action_type"] = "abstain_nudge"
                step_rec["parsed"] = norm_json
                trajectory.append(step_rec)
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

            ver = verifier_fn(orf_idx, norm_json)
            passed = bool(ver.get("passed"))
            step_rec["action_type"] = "final_candidate"
            step_rec["parsed"] = norm_json
            step_rec["verification"] = ver
            trajectory.append(step_rec)
            emit({"type": "verify", "turn": turn, "passed": passed, "error_codes": ver.get("error_codes", [])})

            if passed:
                score = pvs_fn(orf_idx, norm_json, ver) if pvs_fn is not None else 1.0
                if score > best_pvs:
                    best_pvs = score
                    best_valid = {"orf_idx": orf_idx, "decision": norm_json, "verification": ver, "pvs": score}
                break

            ever_failed_verifier = True
            err_codes = list(ver.get("error_codes") or ["ERR_UNKNOWN"])
            fb = build_verifier_feedback(err_codes)
            messages.append(
                {
                    "role": "user",
                    "content": json.dumps({"verifier_feedback": fb, "remaining_turns": max_turns - turn}, ensure_ascii=False),
                }
            )
            continue

        # 既无 tool_call 也无合法 JSON -> 注入格式纠错反馈
        ever_failed_verifier = True
        fb = build_verifier_feedback(["ERR_INVALID_JSON"])
        step_rec["action_type"] = "invalid_format"
        step_rec["verification"] = fb
        trajectory.append(step_rec)
        emit({"type": "verify", "turn": turn, "passed": False, "error_codes": ["ERR_INVALID_JSON"]})
        messages.append(
            {
                "role": "user",
                "content": json.dumps({"verifier_feedback": fb, "remaining_turns": max_turns - turn}, ensure_ascii=False),
            }
        )

    tool_chain = [x["tool"] for x in executor.tool_call_log]
    self_repaired = bool(best_valid is not None and ever_failed_verifier and len(tool_chain) > 0)

    # 沉淀记忆
    if memory is not None and best_valid is not None:
        dec = best_valid["decision"]
        route = str(dec.get("assigned_route") or dec.get("route") or "NEGATIVE")
        if route in ("IS110", "IS1111") and dec.get("rna_start") is not None and dec.get("rna_end") is not None:
            memory.record_verified_locus(
                locus_id=locus_id,
                assembly=assembly,
                aa_seq=primary_aa_seq,
                route=route,
                ncr_side=str(dec.get("ncr_side") or ("LE" if route == "IS110" else "RE")),
                rna_len=abs(int(dec["rna_end"]) - int(dec["rna_start"])),
                foldseek_top1=(executor.last_foldseek_hit or {}).get("target"),
            )
        if self_repaired:
            memory.record_reflection(
                locus_id=locus_id,
                tags=query_tags + [route],
                initial_errors=initial_errors or ["MID_TRAJECTORY_ERROR"],
                tool_chain=tool_chain,
                outcome="REPAIRED_PASS",
                lesson=f"经工具链 {' -> '.join(tool_chain)} 成功修复校验错误并确证为 {route}。",
            )

    if best_valid is not None:
        return {
            "locus_id": locus_id,
            "mode": "guarded_react_pass",
            "paralog_flank_status": paralog_status,
            "final_decision": best_valid["decision"],
            "orf_idx_used": best_valid["orf_idx"],
            "pvs_score": best_valid["pvs"],
            "verifier_passed": True,
            "self_repaired": self_repaired,
            "n_turns": len(trajectory),
            "tool_calls": executor.tool_call_log,
            "foldseek_hit": executor.last_foldseek_hit,
            "wetlab_design": executor.last_wetlab_design,
            "trajectory": trajectory,
        }

    # 单调安全兜底：未通过校验则显式拒答，严禁输出未经校验坐标
    return {
        "locus_id": locus_id,
        "mode": "safe_abstain_fallback",
        "paralog_flank_status": paralog_status,
        "final_decision": {
            "assigned_route": "NEGATIVE",
            "route": "NEGATIVE",
            "is_valid_is": False,
            "orf_idx": executor.base.active_orf_idx,
            "ncr_side": None,
            "rna_start": None,
            "rna_end": None,
            "confidence": 0.0,
            "rationale": "多轮 Guarded ReAct 探索后仍未通过确定性物理校验，触发安全拒答。",
        },
        "orf_idx_used": executor.base.active_orf_idx,
        "pvs_score": 0.0,
        "verifier_passed": False,
        "self_repaired": False,
        "n_turns": len(trajectory),
        "tool_calls": executor.tool_call_log,
        "foldseek_hit": executor.last_foldseek_hit,
        "wetlab_design": None,
        "trajectory": trajectory,
    }


def run_guarded_react_bon(
    locus_id: str,
    assembly: str,
    primary_aa_seq: str,
    executor_factory: Callable[[], GuardedReActExecutor],
    llm_call_factory: Callable[[float], Callable[[list[dict[str, str]]], str]],
    verifier_fn_factory: Callable[[GuardedReActExecutor], Callable[[int, dict[str, Any]], dict[str, Any]]],
    pvs_fn_factory: Callable[[GuardedReActExecutor], Callable[[int, dict[str, Any], dict[str, Any]], float]] | None = None,
    memory: EpisodicMemoryStore | None = None,
    initial_nollm_ver: dict[str, Any] | None = None,
    max_turns: int = 4,
    n_bon: int = 2,
    temps: tuple[float, ...] = (0.15, 0.45),
    on_event: Callable[[dict[str, Any]], None] | None = None,
    paralog_flank_verifier: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    融合 Phase 1 PVS-BoN 与多轮 Guarded ReAct：
    - 若命中完好同源拷贝记忆，第 1 路 0 轮直接返回；
    - 否则运行 `n_bon` 路独立 Guarded ReAct 轨迹，统一按 `(verifier_passed, pvs_score)` 物理择优，
      同时避免单路过早收束或偷懒拒答。
    """
    rollouts: list[dict[str, Any]] = []
    for k in range(max(1, int(n_bon))):
        t = temps[min(k, len(temps) - 1)]
        ex = executor_factory()
        ver_fn = verifier_fn_factory(ex)
        pvs_fn = pvs_fn_factory(ex) if pvs_fn_factory is not None else None
        res = run_guarded_react_locus(
            locus_id=locus_id,
            assembly=assembly,
            primary_aa_seq=primary_aa_seq,
            executor=ex,
            llm_call=llm_call_factory(t),
            verifier_fn=ver_fn,
            pvs_fn=pvs_fn,
            memory=memory if k == 0 else None,  # 仅首路查/写记忆，避免第 2 路直接自命中
            initial_nollm_ver=initial_nollm_ver,
            max_turns=max_turns,
            on_event=on_event if k == 0 else None,
            paralog_flank_verifier=paralog_flank_verifier if k == 0 else None,
            require_tool_before_abstain=(k == 0),
        )
        rollouts.append(res)
        if res.get("mode") == "episodic_memory_paralog_hit":
            return res

    rollouts.sort(
        key=lambda r: (
            1 if r.get("verifier_passed") else 0,
            float(r.get("pvs_score", -1e9)),
        ),
        reverse=True,
    )
    best = dict(rollouts[0])
    best["n_bon_rollouts"] = len(rollouts)
    return best
