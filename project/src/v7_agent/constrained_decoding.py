"""
IS-RNA-Scout v7.2 — 零外部依赖 BPE 精确约束解码器（P2-1a）。

包含两个可组合的 HuggingFace `LogitsProcessor`：
1. `ThinkBudgetLogitsProcessor`：
   当模型在 `<think>` 内消耗超过 `max_think_tokens` 仍未闭合时，强制依次输出 `</think>\n```json\n`，
   确保为最终结构化 JSON 保留充足的生成预算，根治超长思考导致的 `ERR_MISSING_FIELDS` 截断。
2. `CounterfactualEnumLogitsProcessor`：
   在 JSON 块内检测到 `"assigned_route":"`、`"action":"`、`"ncr_side":"` 等枚举字段值内部时，
   精确匹配 BPE 词表中的两类合法续写 token：
   - 值内前缀 token：`partial + tok_str` 是任一合法枚举值的前缀（彻底拦截 `"LE"`/`"RE"` 漂移进入 `assigned_route`）；
   - 值尾闭合 token：`partial + tok_str` 以 `valid_val + '"'` 开头且后缀为合法 JSON 闭合标点
     （完整兼容 Qwen2.5/DeepSeek-R1 BPE 将 `","`、`",`、`"}` 合并为单 token 的真实切分行为！）。
"""
from __future__ import annotations

import re
from typing import Any

try:
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
except ImportError:  # pragma: no cover - 支持无 PyTorch 环境的纯逻辑单测
    torch = None  # type: ignore[assignment]

    class LogitsProcessor:  # type: ignore[no-redef]
        pass

    class LogitsProcessorList(list):  # type: ignore[no-redef]
        pass


ENUM_FIELD_VALUES: dict[str, list[str]] = {
    "assigned_route": ["IS110", "IS1111", "NEGATIVE"],
    "action": ["select_candidate", "trim_unpaired_tail", "reject_negative"],
    "ncr_side": ["LE", "RE"],
}

# JSON 字符串闭合后紧跟的合法单 token 后缀（完整覆盖 Qwen2.5 BPE 的 `","` 等合并 token）
VALID_JSON_CLOSING_SUFFIXES: tuple[str, ...] = (
    '"',
    '","',
    '",',
    '", ',
    '"}',
    '" }',
    '"\n',
    '",\n',
    '"\n}',
)


def compute_allowed_next_tokens(
    tokenizer: Any,
    generated_tail: str,
    field_values: dict[str, list[str]] | None = None,
) -> set[int] | None:
    """
    BPE 精确前缀匹配函数：检查当前生成尾串是否处于枚举字段值内部，若是则返回允许的下一步 token ID 集合；
    否则返回 None（不施加约束）。
    """
    if "</think>" not in generated_tail and "{" not in generated_tail:
        return None
    region = generated_tail.split("</think>")[-1] if "</think>" in generated_tail else generated_tail
    values_map = field_values or ENUM_FIELD_VALUES

    for field, valid_vals in values_map.items():
        m = re.search(rf'"{re.escape(field)}"\s*:\s*"([^"]*)$', region)
        if not m:
            continue
        partial = m.group(1)
        matching_vals = [v for v in valid_vals if v.startswith(partial)]
        if not matching_vals:
            return None

        allowed: set[int] = set()
        for v in matching_vals:
            rem = v[len(partial):]
            # Case A: 尚未写完枚举值 -> 放行剩余串的各种合法 BPE 前缀切分（含直接接闭合引号的合并 token）
            if rem:
                for close_suf in ("", '"', '","', '",'):
                    ids = tokenizer.encode(rem + close_suf, add_special_tokens=False)
                    if ids:
                        allowed.add(int(ids[0]))
                for k in range(1, min(len(rem), 12) + 1):
                    ids_sub = tokenizer.encode(rem[:k], add_special_tokens=False)
                    if len(ids_sub) == 1:
                        allowed.add(int(ids_sub[0]))
            else:
                # Case B: 枚举值已完整写完 -> 放行全部合法 JSON 字符串闭合 token（特别是 Qwen2.5 BPE 的 `","`！）
                for close_suf in VALID_JSON_CLOSING_SUFFIXES:
                    ids_c = tokenizer.encode(close_suf, add_special_tokens=False)
                    if ids_c:
                        allowed.add(int(ids_c[0]))
        return allowed if allowed else None
    return None


class ThinkBudgetLogitsProcessor(LogitsProcessor):
    """限制 `<think>` 思考预算，超时后强制依次吐出 `</think>\\n```json\\n` 保障 JSON 完整闭合。"""

    def __init__(self, tokenizer: Any, prompt_len: int, max_think_tokens: int = 280):
        self.tokenizer = tokenizer
        self.prompt_len = int(prompt_len)
        self.max_think_tokens = int(max_think_tokens)
        self.force_seq = tokenizer.encode("</think>\n```json\n", add_special_tokens=False)
        self._forcing = False
        self._force_idx = 0

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        gen_ids = input_ids[0][self.prompt_len:].tolist()
        if not self._forcing:
            if len(gen_ids) < self.max_think_tokens:
                return scores
            gen_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "</think>" in gen_txt or "```json" in gen_txt:
                return scores
            self._forcing = True
            self._force_idx = 0

        if self._forcing and self._force_idx < len(self.force_seq):
            target_id = self.force_seq[self._force_idx]
            self._force_idx += 1
            mask = torch.full_like(scores, float("-inf"))
            mask[:, target_id] = 0.0
            return scores + mask
        return scores


class CounterfactualEnumLogitsProcessor(LogitsProcessor):
    """对 JSON 关键枚举字段（assigned_route / action / ncr_side）实施 BPE 精确词表级零漂移约束。"""

    def __init__(
        self,
        tokenizer: Any,
        prompt_len: int,
        field_values: dict[str, list[str]] | None = None,
    ):
        self.tokenizer = tokenizer
        self.prompt_len = int(prompt_len)
        self.field_values = field_values or ENUM_FIELD_VALUES

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        gen_ids = input_ids[0][self.prompt_len:].tolist()
        if not gen_ids:
            return scores
        tail_txt = self.tokenizer.decode(gen_ids[-128:], skip_special_tokens=True)
        allowed = compute_allowed_next_tokens(self.tokenizer, tail_txt, self.field_values)
        if not allowed:
            return scores
        mask = torch.full_like(scores, float("-inf"))
        valid_ids = [tid for tid in allowed if 0 <= tid < scores.shape[-1]]
        if not valid_ids:
            return scores
        mask[:, valid_ids] = 0.0
        return scores + mask


def build_v7_2_logits_processors(
    tokenizer: Any,
    prompt_len: int,
    max_think_tokens: int = 280,
) -> Any:
    """构建 v7.2 默认约束解码处理器组合（思考预算护栏 + BPE 精确路由/动作枚举锁）。"""
    return LogitsProcessorList(
        [
            ThinkBudgetLogitsProcessor(tokenizer, prompt_len=prompt_len, max_think_tokens=max_think_tokens),
            CounterfactualEnumLogitsProcessor(tokenizer, prompt_len=prompt_len),
        ]
    )
