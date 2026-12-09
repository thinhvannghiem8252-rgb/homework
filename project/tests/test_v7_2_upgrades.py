"""IS-RNA-Scout v7.2 升级单元测试：约束解码器 (P2-1a)、紧凑提示词压缩 (P2-1b) 与离线 CLI Demo。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v7_1.demo_single_locus import verify_canonical_record
from src.v7_agent.compact_prompt_v7_2 import (
    COMPACT_SYSTEM_PROMPT_V7_2,
    build_compact_user_msg_v7_2,
    compress_counterfactual_packet_v7_2,
    extract_selected_cand_ids_from_messages,
    recompress_v7_1_user_msg,
)
from src.v7_agent.constrained_decoding import compute_allowed_next_tokens


class _CharTokenizer:
    """确定性单字符级模拟分词器，用于不依赖权重文件的约束解码单元测试。"""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(i) for i in ids)


def test_constrained_decoding_blocks_le_re_in_assigned_route():
    tok = _CharTokenizer()
    # 思考未结束且未出现 `{` 时不约束
    assert compute_allowed_next_tokens(tok, '<think>assigned_route":"') is None

    # JSON 内 `"assigned_route":"` 只能以 'I' (IS110/IS1111) 或 'N' (NEGATIVE) 开头，绝对拦截 'L'/'R'
    allowed = compute_allowed_next_tokens(tok, '</think>\n```json\n{"is_valid_is":true,"assigned_route":"')
    assert allowed is not None
    chars = {chr(i) for i in allowed}
    assert "I" in chars and "N" in chars
    assert "R" not in chars and "L" not in chars

    # 中间前缀 `"IS11"` 下一步只能是 '0' 或 '1'
    allowed_mid = compute_allowed_next_tokens(tok, '</think>\n{"assigned_route": "IS11')
    assert allowed_mid is not None
    assert {chr(i) for i in allowed_mid} == {"0", "1"}

    # 完整 `"IS1111` 后下一步必须是闭合引号 `"`
    allowed_end = compute_allowed_next_tokens(tok, '{"assigned_route":"IS1111')
    assert allowed_end is not None and ord('"') in allowed_end


def test_constrained_decoding_supports_qwen_bpe_merged_quote_comma():
    """回归测试：确保 Qwen2.5 BPE 的合并闭合 token `","` 在枚举值结束后被放行，杜绝截断。"""

    class _MockQwenBPETokenizer:
        _vocab = {
            'select': 1,
            '_candidate': 2,
            '","': 3,
            '",': 4,
            '"': 5,
            'IS': 6,
            '1': 7,
            '0': 8,
            'NEG': 9,
            'ATIVE': 10,
            'RE': 11,
            'LE': 12,
        }

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            out: list[int] = []
            i = 0
            keys = sorted(self._vocab.keys(), key=len, reverse=True)
            while i < len(text):
                matched = False
                for k in keys:
                    if text.startswith(k, i):
                        out.append(self._vocab[k])
                        i += len(k)
                        matched = True
                        break
                if not matched:
                    out.append(999)
                    i += 1
            return out

    tok = _MockQwenBPETokenizer()
    # 写完 select_candidate 后必须放行 `","` (id=3) 与 `",` (id=4) 与 `"` (id=5)
    allowed_close = compute_allowed_next_tokens(tok, '</think>\n{"action":"select_candidate')
    assert allowed_close is not None
    assert {3, 4, 5}.issubset(allowed_close)

    # 闭合 `","` 之后应立刻解除约束（返回 None）
    assert compute_allowed_next_tokens(tok, '</think>\n{"action":"select_candidate","') is None

    # assigned_route 起始位置必须放行 IS(6)/NEG(9) 并绝对拦截 RE(11)/LE(12)
    allowed_rt = compute_allowed_next_tokens(tok, '</think>\n{"assigned_route":"')
    assert allowed_rt is not None
    assert 6 in allowed_rt and 9 in allowed_rt
    assert 11 not in allowed_rt and 12 not in allowed_rt


def test_constrained_decoding_for_action_and_ncr_side():
    tok = _CharTokenizer()
    a_act = compute_allowed_next_tokens(tok, '</think>\n{"action":"')
    assert a_act is not None
    assert {chr(i) for i in a_act} == {"s", "t", "r"}

    a_side = compute_allowed_next_tokens(tok, '{"ncr_side":"')
    assert a_side is not None
    assert {chr(i) for i in a_side} == {"L", "R"}


def test_compact_prompt_v7_2_preserves_candidates_and_compresses():
    sample_pkt = {
        "locus_id": "L2_01274",
        "contig_id": "L2_01274",
        "seq_len": 4600,
        "n_orfs": 2,
        "orf_bags": [
            {
                "idx": idx,
                "orf": [2000 + idx * 1000, 2888 + idx * 1000, "+", 296, 6.990000477417494e-29],
                "dom": "DUAL_DOMAIN(PF01548+PF02371)",
                "esm2": {"NEG": 0.005, "IS110": 0.869, "IS1111": 0.126},
                "s2": {"conf": "low_ir_noisy_fallback", "empty": 0, "le": None, "re": None, "ir": [True, 13, 2]},
                "bayes": {"post": {"NEG": 0.01, "IS110": 0.367, "IS1111": 0.623}, "route": "IS1111", "ent": 0.708, "js": 0.266},
                "le_top3": [
                    {
                        "id": f"orf{idx}_LE_{j}",
                        "s": 1725 + j * 10,
                        "e": 2000,
                        "len": 275 - j * 10,
                        "src": "bg(-15,+0)",
                        "dna_anc": 0,
                        "sc": 3.1 - j * 0.2,
                        "ok": 1,
                        "mfe_nt": -0.27,
                        "pf": 0.64,
                        "st": 15,
                        "dots": [2, 5],
                        "c2d_fake": 0.304,
                        "c2d_110": 0.523,
                        "c2d_1111": 0.174,
                        "tpn": 7,
                        "tpn_d": 0.42,
                    }
                    for j in range(3)
                ],
                "re_top3": [
                    {
                        "id": f"orf{idx}_RE_{j}",
                        "s": 2888,
                        "e": 3100 + j * 10,
                        "len": 212 + j * 10,
                        "src": "bg(+0,+15)",
                        "dna_anc": 1 if j == 0 else 0,
                        "sc": 2.9,
                        "ok": 1,
                        "mfe_nt": -0.25,
                        "pf": 0.61,
                        "st": 10,
                        "dots": [1, 4],
                        "c2d_fake": 0.12,
                        "c2d_110": 0.11,
                        "c2d_1111": 0.77,
                        "tpn": 8,
                        "tpn_d": 0.5,
                    }
                    for j in range(3)
                ],
            }
            for idx in range(2)
        ],
    }

    raw_msg = "请对以下位点评估：\n" + json.dumps(sample_pkt, ensure_ascii=False, separators=(",", ":"))
    comp_msg = recompress_v7_1_user_msg(raw_msg, keep_cand_ids={"orf1_RE_0"})
    comp_pkt = compress_counterfactual_packet_v7_2(sample_pkt, keep_cand_ids={"orf1_RE_0"})

    # 显著压缩（>35% 字符缩减）且紧凑 System Prompt 远小于 v7.1 的 1,857 字符
    assert len(comp_msg) < len(raw_msg) * 0.70
    assert len(COMPACT_SYSTEM_PROMPT_V7_2) < 1150

    # 100% 保留全部候选 ID 与关键坐标/物理字段
    all_ids = {c["id"] for b in comp_pkt["bags"] for c in b["le"] + b["re"]}
    assert "orf0_LE_0" in all_ids and "orf1_RE_0" in all_ids
    assert comp_pkt["bags"][0]["dom"] == "DUAL"
    assert comp_pkt["bags"][0]["orf"][4] == "7e-29"

    # 测试提取助手消息中选中的 cand_id
    cids = extract_selected_cand_ids_from_messages(
        [{"role": "assistant", "content": '{"action":"select_candidate","selected_cand_id":"orf1_RE_0"}'}]
    )
    assert cids == {"orf1_RE_0"}


def test_demo_canonical_verifier_catches_drift_and_hallucination():
    good = '```json\n{"is_valid_is":true,"assigned_route":"IS1111","contig_id":"L2_00261","strand":"+","ncr_side":"RE","rna_start":3023,"rna_end":3297,"rna_len":274}\n```'
    v_ok = verify_canonical_record(good)
    assert v_ok["passed"] is True and v_ok["numeric_hallucination"] is False

    bad = '```json\n{"is_valid_is":true,"assigned_route":"RE","contig_id":"L2_00261","strand":"+","ncr_side":"RE","rna_start":3023,"rna_end":3297,"rna_len":291}\n```'
    v_bad = verify_canonical_record(bad)
    assert v_bad["passed"] is False
    assert "ERR_INVALID_ROUTE" in v_bad["error_codes"]
    assert "ERR_ARITHMETIC_MISMATCH" in v_bad["error_codes"]
    assert v_bad["numeric_hallucination"] is True
