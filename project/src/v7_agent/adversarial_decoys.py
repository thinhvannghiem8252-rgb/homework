"""
方向 4 核心算法：对抗性生物诱饵构造（严格物理重折版）+ 三角色多智能体互审。

修复 #5 科学严谨性要点：
1. 纯 Python Altschul-Erickson (1985) 二核苷酸保频洗牌（Eulerian Path on de Bruijn Graph），
   严格保持单碱基与 16 种二核苷酸堆叠频率完全不变；
2. `splice_shuffled_flank_sequence` 精确只替换非编码 RNA 侧翼 DNA（完整保留转座酶 ORF 编码区不变），
   供上游管线对其**真正重跑 ViennaRNA + 2D BPPM CNN + 1D CNN + TPN + 贝叶斯融合**，
   杜绝“只改文本提示词不重折物理证据”的循环论证；
3. DEDD 催化位点失活假基因构造器（PF01548 关键酸性残基 D/E -> A 突变）；
4. Proposer -> Critic -> Verifier Arbiter 三角仲裁闭环（评测时强制同时报告诱饵 FPR 与真阳性 TPR）。
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any, Callable


def dinucleotide_shuffle(seq: str, seed: int = 42) -> str:
    """
    Altschul-Erickson (1985) 保二核苷酸频率洗牌（基于 de Bruijn 图随机欧拉路径）。
    保证输出序列与原序列具有完全相同的长度、首尾碱基及 16 种二核苷酸频次。
    """
    s = seq.upper().strip()
    if len(s) <= 2:
        return s

    rng = random.Random(seed)
    edges: dict[str, list[str]] = defaultdict(list)
    for a, b in zip(s[:-1], s[1:]):
        edges[a].append(b)

    last_char = s[-1]
    nodes = sorted(set(s))

    for _ in range(80):
        last_edge: dict[str, str] = {}
        for u in nodes:
            if u == last_char or not edges[u]:
                continue
            last_edge[u] = rng.choice(edges[u])

        valid_tree = True
        for u in nodes:
            if u == last_char:
                continue
            cur = u
            visited = set()
            while cur != last_char:
                if cur in visited or cur not in last_edge:
                    valid_tree = False
                    break
                visited.add(cur)
                cur = last_edge[cur]
            if not valid_tree:
                break
        if not valid_tree:
            continue

        adj: dict[str, list[str]] = {}
        for u in nodes:
            pool = list(edges[u])
            if u in last_edge:
                pool.remove(last_edge[u])
                rng.shuffle(pool)
                pool.append(last_edge[u])
            else:
                rng.shuffle(pool)
            adj[u] = pool

        out = [s[0]]
        cur = s[0]
        while adj.get(cur):
            nxt = adj[cur].pop(0)
            out.append(nxt)
            cur = nxt

        if len(out) == len(s):
            return "".join(out)

    return s


def splice_shuffled_flank_sequence(
    full_seq: str,
    orf_start: int,
    orf_end: int,
    strand: str,
    ncr_side: str,
    flank_window_bp: int = 450,
    seed: int = 42,
) -> dict[str, Any]:
    """
    精确对完整基因座 DNA 的指定非编码侧翼（LE 或 RE，最多 `flank_window_bp` bp）执行
    Altschul-Erickson 二核苷酸保频洗牌，**100% 保持转座酶 ORF 编码区原封不动**。

    返回字典包含：
    - `decoy_seq`: 替换侧翼后的完整基因座序列（等长）；
    - `shuffle_start`, `shuffle_end`: 被洗牌的基因组局部坐标 `[start, end)`；
    - `orf_preserved`: bool，断言 ORF 区间逐碱基一致；
    - `dinuc_exact_match`: bool，断言洗牌窗口 16 种二核苷酸频次 100% 守恒；
    - `sequence_changed`: bool，确认洗牌窗口实际发生了重排。
    """
    seq = full_seq.upper().strip()
    n = len(seq)
    os_ = max(0, min(int(orf_start), n))
    oe_ = max(os_, min(int(orf_end), n))
    st = str(strand or "+").strip()
    side = str(ncr_side or "LE").upper().strip()

    # 决定物理侧翼坐标区间（正链 LE 在 ORF 左侧，RE 在右侧；负链相反）
    is_left_of_orf = (st == "+" and side == "LE") or (st == "-" and side == "RE")
    if is_left_of_orf:
        s_start = max(0, os_ - int(flank_window_bp))
        s_end = os_
    else:
        s_start = oe_
        s_end = min(n, oe_ + int(flank_window_bp))

    orig_flank = seq[s_start:s_end]
    shuf_flank = dinucleotide_shuffle(orig_flank, seed=seed) if len(orig_flank) >= 20 else orig_flank
    decoy_seq = seq[:s_start] + shuf_flank + seq[s_end:]

    dinuc_ok = (
        len(orig_flank) == len(shuf_flank)
        and Counter(zip(orig_flank[:-1], orig_flank[1:]))
        == Counter(zip(shuf_flank[:-1], shuf_flank[1:]))
    )
    return {
        "decoy_seq": decoy_seq,
        "shuffle_start": s_start,
        "shuffle_end": s_end,
        "shuffle_len": s_end - s_start,
        "orf_preserved": decoy_seq[os_:oe_] == seq[os_:oe_],
        "dinuc_exact_match": bool(dinuc_ok),
        "sequence_changed": shuf_flank != orig_flank,
    }


def mutate_dedd_catalytic_motif(aa_seq: str, seed: int = 42) -> tuple[str, list[int]]:
    """
    在蛋白 N 端 DEDD 催化域窗口（前 60% 区域）选取 4 个保守 D/E 残基突变为 A，
    构造催化失活假基因诱饵。
    """
    seq_list = list(aa_seq.upper().strip())
    limit = max(1, int(len(seq_list) * 0.6))
    de_positions = [i for i in range(limit) if seq_list[i] in ("D", "E")]
    if len(de_positions) < 4:
        de_positions = [i for i, c in enumerate(seq_list) if c in ("D", "E")]
    rng = random.Random(seed)
    chosen = sorted(rng.sample(de_positions, min(4, len(de_positions))))
    for idx in chosen:
        seq_list[idx] = "A"
    return "".join(seq_list), chosen


CRITIC_SYSTEM_PROMPT = (
    "你是一名严格的 IS110/IS1111 生物物理审稿人（Biophysicist Critic）。"
    "你的任务是审视 Proposer 对候选基因座的分类与边界提案，重点排查以下四类假阳性陷阱：\n"
    "1) 催化失活假基因或单域碎片（缺少完整 PF01548 DEDD + PF02371 Tnp_20）；\n"
    "2) 二核苷酸洗牌/非特异性侧翼假发夹（cnn2d_fake_prob 偏高或 TPN 双环配对显著性不足）；\n"
    "3) IS200/605 TnpB / IscB 远亲误判；\n"
    "4) IS110 与 IS1111 极性（LE/RE 主侧翼）或亚型混淆。\n"
    "请仅输出紧凑 JSON：{\"verdict\": \"APPROVE\"|\"CHALLENGE\", \"risk_flags\": [...], \"critique\": \"...\", \"suggested_route\": \"IS110\"|\"IS1111\"|\"NEGATIVE\"}。"
)


def run_multi_agent_critique(
    locus_evidence_summary: str,
    proposer_decision: dict[str, Any],
    critic_llm_call: Callable[[list[dict[str, str]]], str],
    arbiter_llm_call: Callable[[list[dict[str, str]]], str],
    verifier_fn: Callable[[dict[str, Any]], dict[str, Any]],
    parse_json_fn: Callable[[str], dict[str, Any] | None],
) -> dict[str, Any]:
    """执行 Proposer -> Biophysicist Critic -> Arbiter + Verifier 三角对抗审计。"""
    critic_msgs = [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"【基因座物理证据摘要】\n{locus_evidence_summary}\n\n"
                f"【Proposer 提案】\n{proposer_decision}\n\n"
                "请以严苛审稿人视角给出质疑或批准 JSON。"
            ),
        },
    ]
    critic_raw = critic_llm_call(critic_msgs)
    critic_obj = parse_json_fn(critic_raw) or {
        "verdict": "CHALLENGE",
        "risk_flags": ["critic_parse_fallback"],
        "critique": critic_raw[:300],
    }

    if critic_obj.get("verdict") == "APPROVE":
        ver = verifier_fn(proposer_decision)
        return {
            "final_decision": proposer_decision,
            "critic": critic_obj,
            "arbiter_invoked": False,
            "verifier": ver,
        }

    arbiter_msgs = [
        {
            "role": "system",
            "content": (
                "你是 IS-RNA-Scout 终审仲裁者（Arbiter）。请综合原始物理证据、Proposer 提案与 Critic 质疑，"
                "给出最终确定性 JSON 决策（若存在假阳性/洗牌侧翼/失活风险，必须果断判为 NEGATIVE）。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"【证据摘要】\n{locus_evidence_summary}\n\n"
                f"【Proposer】\n{proposer_decision}\n\n"
                f"【Critic 质疑】\n{critic_obj}\n\n"
                "请输出最终决策 JSON。"
            ),
        },
    ]
    arbiter_raw = arbiter_llm_call(arbiter_msgs)
    final_dec = parse_json_fn(arbiter_raw) or proposer_decision
    ver = verifier_fn(final_dec)
    return {
        "final_decision": final_dec,
        "critic": critic_obj,
        "arbiter_invoked": True,
        "verifier": ver,
    }
