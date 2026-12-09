"""
Step 2 确定性工具（v4.0 —— 全线聚焦 IS110 / IS1111 Bridge RNA & seekRNA）：
1) 主引擎：minimap2 -x asm10 -c -f 0 -N 200 -r 5000,20000 空位–占位分解
   - 单条 PAF CIGAR 大插入检测（完整修复负链 strand=='-' 坐标翻转）
   - Split-alignment 配对检测（覆盖跨菌株大插入被拆分为两段局部比对的场景）
   - 左右 ±4 bp Core/TSD 侧翼序列提取与公共 2–4 bp TSD 基序推断
   - 支持口径 B 自拷贝排除名单（exclude_contigs），避免盲测时自比对污染
2) 无空位降级引擎：IS1111 亚末端反向重复（sub-terminal inverted repeat, sub-terminal IR）扫描
   - 当参考库未检出近缘空位时，在转座酶 ORF 两侧扫描 11–15 bp（允许 <=2 错配）亚末端反向重复，
     提供 IS1111 亚型鉴别与候选边界估计。
"""
from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from Bio import SeqIO
from Bio.Seq import Seq

from src.tools.tpn_mechanistic_scorer import classify_insert_cargo_scale

CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


def parse_large_insertion_from_cigar(
    cigar: str,
    q_start: int,
    q_end: int | None = None,
    strand: str = "+",
    min_insert_bp: int = 500,
) -> tuple[int, int] | None:
    """
    从 minimap2 PAF 的 cg:Z: CIGAR 提取最大插入区间（返回 query 正链 0-based [start, end)）。
    - 当 strand == '+'：CIGAR 沿 query 正链从 q_start 向 q_end 递增。
    - 当 strand == '-'：PAF CIGAR 沿 target 正链书写，对应 query 从 q_end 向 q_start 反向递减。
    """
    if strand == "-" and q_end is None:
        raise ValueError("q_end is required when strand == '-'")

    q_consumed = 0
    best_span: tuple[int, int] | None = None
    best_len = 0
    for length_str, op in CIGAR_RE.findall(cigar):
        length = int(length_str)
        if op == "I":
            if length >= min_insert_bp and length > best_len:
                best_len = length
                if strand == "+":
                    best_span = (q_start + q_consumed, q_start + q_consumed + length)
                else:
                    assert q_end is not None
                    best_span = (q_end - q_consumed - length, q_end - q_consumed)
            q_consumed += length
        elif op in ("M", "=", "X", "S"):
            q_consumed += length
    return best_span


def parse_paf_empty_site_candidates(
    paf_lines: list[str],
    min_insert_bp: int = 500,
    max_insert_bp: int = 25000,
    max_target_gap: int = 30,
    exclude_contigs: set[str] | None = None,
) -> list[dict]:
    """
    同时支持两种空位–占位检测策略：
    1) 单条 PAF CIGAR 内部大片段 I 操作（兼容正负链坐标翻转）；
    2) Split-alignment 配对检测（同一 target + 同链方向，target 坐标紧邻而 query 出现大插入）。
    支持 exclude_contigs 以在盲测时落实“去自身留空位”口径 B。
    """
    candidates: list[dict] = []
    seen_keys: set[tuple[str, str, int, int]] = set()
    grouped_alns: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for line in paf_lines:
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        t_name = cols[5]
        if exclude_contigs and t_name in exclude_contigs:
            continue

        q_start, q_end = int(cols[2]), int(cols[3])
        strand = cols[4]
        t_start, t_end = int(cols[7]), int(cols[8])
        mapq = int(cols[11])
        cigar = next((t[5:] for t in cols[12:] if t.startswith("cg:Z:")), "")

        grouped_alns[(t_name, strand)].append({
            "q_start": q_start,
            "q_end": q_end,
            "t_start": t_start,
            "t_end": t_end,
            "mapq": mapq,
        })

        if cigar:
            span = parse_large_insertion_from_cigar(
                cigar, q_start=q_start, q_end=q_end, strand=strand, min_insert_bp=min_insert_bp
            )
            if span and (min_insert_bp <= span[1] - span[0] <= max_insert_bp):
                key = (t_name, strand, span[0] // 5, span[1] // 5)
                if key not in seen_keys:
                    seen_keys.add(key)
                    candidates.append({
                        "empty_site_contig": t_name,
                        "strand": strand,
                        "source": "cigar",
                        "insert_start": span[0],
                        "insert_end": span[1],
                        "insert_len": span[1] - span[0],
                        "mapq": mapq,
                    })

    # 2) Split-alignment 配对（按 target 坐标升序配对相邻片段）
    for (t_name, strand), alns in grouped_alns.items():
        if len(alns) < 2:
            continue
        alns.sort(key=lambda x: (x["t_start"], x["t_end"]))
        for i in range(len(alns)):
            a = alns[i]
            for j in range(i + 1, len(alns)):
                b = alns[j]
                t_gap = b["t_start"] - a["t_end"]
                if t_gap > max_target_gap:
                    break
                if t_gap < -max_target_gap:
                    continue
                if strand == "+":
                    ins_s, ins_e = a["q_end"], b["q_start"]
                else:
                    ins_s, ins_e = b["q_end"], a["q_start"]
                ins_len = ins_e - ins_s
                if min_insert_bp <= ins_len <= max_insert_bp:
                    key = (t_name, strand, ins_s // 5, ins_e // 5)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        candidates.append({
                            "empty_site_contig": t_name,
                            "strand": strand,
                            "source": "split_alignment",
                            "insert_start": ins_s,
                            "insert_end": ins_e,
                            "insert_len": ins_len,
                            "mapq": min(a["mapq"], b["mapq"]),
                        })

    return candidates


def infer_tsd_core_motif(left_flank: str, right_flank: str, max_k: int = 4) -> str | None:
    """在左右 ±4 bp 侧翼中检索公共 2–4 bp Core/TSD 重复基序（优先最长匹配）。"""
    for k in range(max_k, 1, -1):
        for i in range(0, len(left_flank) - k + 1):
            sub = left_flank[i : i + k]
            if len(sub) == k and sub in right_flank:
                return sub
    return None


def extract_core_flanks(seq: str, ins_start: int, ins_end: int, pad: int = 4) -> dict:
    """提取插入左右边界 ±pad bp 侧翼及推断的 Core/TSD 基序，容忍比对器 1–2 bp 偏移。"""
    n = len(seq)
    left_pm = seq[max(0, ins_start - pad) : min(n, ins_start + pad)]
    right_pm = seq[max(0, ins_end - pad) : min(n, ins_end + pad)]
    return {
        "core_dinucleotide_left": seq[ins_start : ins_start + 2],
        "core_dinucleotide_right": seq[ins_end : ins_end + 2],
        "core_flank_left_pm4": left_pm,
        "core_flank_right_pm4": right_pm,
        "inferred_tsd_motif": infer_tsd_core_motif(left_pm, right_pm, max_k=4),
    }


def _compute_le_re_lens(insert_start: int, insert_end: int, orf_start: int, orf_end: int, strand: str) -> tuple[int, int]:
    """根据转座酶编码链方向将左右侧翼跨度映射为 (le_len, re_len)。"""
    left_span = max(0, orf_start - insert_start)
    right_span = max(0, insert_end - orf_end)
    if strand == "+":
        return left_span, right_span
    return right_span, left_span


def scan_is1111_subterminal_ir(
    seq: str,
    orf_start: int,
    orf_end: int,
    strand: str = "+",
    min_ir_len: int = 11,
    max_ir_len: int = 15,
    max_mismatches: int = 2,
    left_search: tuple[int, int] = (20, 600),
    right_search: tuple[int, int] = (20, 600),
    subterminal_pad: int = 4,
) -> dict:
    """
    IS1111 亚末端反向重复（sub-terminal inverted repeat, sub-terminal IR）确定性扫描器：
    当参考库中缺失近缘空位时，在转座酶 ORF 左侧 [orf_start - left_search[1], orf_start - left_search[0]]
    与右侧 [orf_end + right_search[0], orf_end + right_search[1]] 中扫描 11–15 bp（允许 <=2 错配）
    的反向互补重复对，并据此估算候选元件边界及 LE/RE 长度。
    """
    s_up = seq.upper()
    n = len(s_up)
    l_lo = max(0, orf_start - left_search[1])
    l_hi = max(l_lo, orf_start - left_search[0])
    r_lo = min(n, orf_end + right_search[0])
    r_hi = min(n, orf_end + right_search[1])

    if (l_hi - l_lo) < min_ir_len or (r_hi - r_lo) < min_ir_len:
        return {"found": False, "reason": "flanks_too_short"}

    # 用 3-mer 种子索引右侧窗口的反向互补（按鸽巢原理：长度 >=11 允许 <=2 错配必含至少 1 个精确 3-mer）
    r_win = s_up[r_lo:r_hi]
    rc_r_win = str(Seq(r_win).reverse_complement())
    seed_k = 3
    rc_index: dict[str, list[int]] = defaultdict(list)
    for idx in range(0, len(rc_r_win) - seed_k + 1):
        kmer = rc_r_win[idx : idx + seed_k]
        if set(kmer) <= {"A", "C", "G", "T"}:
            rc_index[kmer].append(idx)

    best_hit: dict | None = None
    best_score: tuple[int, int, int] = (-1, -1, -10**9)

    l_win = s_up[l_lo:l_hi]
    checked_pairs: set[tuple[int, int]] = set()

    for li in range(0, len(l_win) - min_ir_len + 1):
        # 在偏移 0, 4, 8 处抽样 3-mer 种子覆盖任意 <=2 错配组合
        candidate_rci: set[int] = set()
        for off in (0, 4, 8):
            if li + off + seed_k <= len(l_win):
                seed = l_win[li + off : li + off + seed_k]
                for rpos in rc_index.get(seed, ()):
                    base_rc = rpos - off
                    if 0 <= base_rc <= len(rc_r_win) - min_ir_len:
                        candidate_rci.add(base_rc)

        for rci in candidate_rci:
            if (li, rci) in checked_pairs:
                continue
            checked_pairs.add((li, rci))

            # 从 min_ir_len 尝试延长到 max_ir_len，找出最佳错配容忍长度
            max_avail = min(max_ir_len, len(l_win) - li, len(rc_r_win) - rci)
            if max_avail < min_ir_len:
                continue

            mm = 0
            best_local_len = 0
            best_local_mm = max_mismatches + 1
            for k in range(max_avail):
                a = l_win[li + k]
                b = rc_r_win[rci + k]
                if a not in "ACGT" or b not in "ACGT":
                    mm = max_mismatches + 1
                    break
                if a != b:
                    mm += 1
                    if mm > max_mismatches:
                        break
                cur_len = k + 1
                if cur_len >= min_ir_len:
                    best_local_len = cur_len
                    best_local_mm = mm

            if best_local_len < min_ir_len:
                continue

            # 映射回原序列 0-based 坐标：rc_r_win[rci : rci + L] 对应 r_win[len(r_win) - (rci + L) : len(r_win) - rci]
            abs_l_start = l_lo + li
            abs_l_end = abs_l_start + best_local_len
            abs_r_start = r_lo + (len(r_win) - (rci + best_local_len))
            abs_r_end = abs_r_start + best_local_len

            est_ins_s = max(0, abs_l_start - subterminal_pad)
            est_ins_e = min(n, abs_r_end + subterminal_pad)
            le_l, re_l = _compute_le_re_lens(est_ins_s, est_ins_e, orf_start, orf_end, strand)

            # 评分：优先最长匹配、最少错配，其次偏好典型非对称 IS1111 长度（RE 较长且总长合理）
            re_bonus = 1 if (120 <= re_l <= 500 and re_l > le_l) else 0
            score = (best_local_len - best_local_mm * 2, -best_local_mm, re_bonus * 10 - abs(re_l - 270))
            if score > best_score:
                best_score = score
                best_hit = {
                    "found": True,
                    "ir_len": best_local_len,
                    "mismatches": best_local_mm,
                    "ir_confidence": "high" if best_local_mm <= 1 else "low",
                    "left_ir_start": abs_l_start,
                    "left_ir_end": abs_l_end,
                    "right_ir_start": abs_r_start,
                    "right_ir_end": abs_r_end,
                    "left_ir_seq": s_up[abs_l_start:abs_l_end],
                    "right_ir_seq": s_up[abs_r_start:abs_r_end],
                    "est_insert_start": est_ins_s,
                    "est_insert_end": est_ins_e,
                    "le_len": le_l,
                    "re_len": re_l,
                }

    if best_hit is None:
        return {"found": False, "ir_confidence": "none", "reason": "no_subterminal_ir_matched"}
    return best_hit


def run_is110_minimap2(
    filled_locus_fa: str,
    compact_db_fa: str,
    orf_start: int | None = None,
    orf_end: int | None = None,
    strand: str = "+",
    min_insert_bp: int = 500,
    max_insert_bp: int = 25000,
    exclude_contigs: set[str] | None = None,
    allow_2mm_ir: bool = False,
) -> dict:
    """
    IS110/IS1111 统一 DNA 边界定位引擎（v5.1）：
    1) 利用 minimap2 大带宽（-r 5000,20000）+ CIGAR/Split-Alignment 双引擎检测近缘无插入空位，
       支持 4–25 kb 大载货扩展型 IS110 标记（expanded_cargo_is110）而不直接丢弃；
    2) 无空位降级执行 IS1111 亚末端 IR 扫描，严格区分高置信 IR（mismatches<=1）与低置信 IR（mismatches==2），
       禁止 2-mm 伪 IR 覆盖 IS110 侧翼边界。
    """
    cmd = [
        "minimap2",
        "-x",
        "asm10",
        "-c",
        "-f",
        "0",
        "-N",
        "200",
        "-r",
        "5000,20000",
        compact_db_fa,
        filled_locus_fa,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    candidates = parse_paf_empty_site_candidates(
        proc.stdout.splitlines(),
        min_insert_bp=min_insert_bp,
        max_insert_bp=max_insert_bp,
        exclude_contigs=exclude_contigs,
    )

    rec = next(SeqIO.parse(filled_locus_fa, "fasta"))
    seq = str(rec.seq).upper()

    if not candidates:
        sub_ir: dict = {"found": False, "ir_confidence": "none", "reason": "orf_coords_not_provided"}
        if orf_start is not None and orf_end is not None:
            sub_ir = scan_is1111_subterminal_ir(seq, orf_start=orf_start, orf_end=orf_end, strand=strand)

        # v5.1/v6.0：默认仅高置信 IR (mismatches <= 1) 直接定位；当显式 allow_2mm_ir=True 时亦放行 2-mm 亚末端 IR
        ir_is_high = sub_ir.get("found") and sub_ir.get("ir_confidence") == "high"
        ir_is_cond_2mm = (
            allow_2mm_ir
            and sub_ir.get("found")
            and int(sub_ir.get("mismatches", 99)) == 2
        )
        if ir_is_high or ir_is_cond_2mm:
            ins_s, ins_e = sub_ir["est_insert_start"], sub_ir["est_insert_end"]
            flank_info = extract_core_flanks(seq, ins_s, ins_e, pad=4)
            cargo = classify_insert_cargo_scale(ins_e - ins_s)
            return {
                "method": "subterminal_ir_high_conf_fallback" if ir_is_high else "subterminal_ir_cond_2mm_fallback",
                "confidence": "subterminal_ir_high_conf" if ir_is_high else "subterminal_ir_cond_2mm",
                "empty_site_hits": 0,
                "insert_start": ins_s,
                "insert_end": ins_e,
                "insert_len": ins_e - ins_s,
                "le_len": sub_ir["le_len"],
                "re_len": sub_ir["re_len"],
                "subterminal_ir": sub_ir,
                "cargo_scale": cargo,
                **flank_info,
                "candidate_spans": [],
            }

        return {
            "method": "no_empty_site_low_ir_fallback" if sub_ir.get("found") else "minimap2_cigar_and_split_empty_site",
            "confidence": "low_ir_noisy_fallback" if sub_ir.get("found") else "no_empty_site_fallback",
            "empty_site_hits": 0,
            "insert_start": None,
            "insert_end": None,
            "insert_len": None,
            "le_len": None,
            "re_len": None,
            "subterminal_ir": sub_ir,
            "cargo_scale": {"cargo_mode": "unknown", "expanded_cargo_is110": False, "valid_range": False},
            "candidate_spans": [],
        }

    candidates.sort(key=lambda x: (x["mapq"], 1 if x["source"] == "cigar" else 0), reverse=True)
    top_cands = candidates[:15]
    starts = sorted(c["insert_start"] for c in top_cands)
    ends = sorted(c["insert_end"] for c in top_cands)
    med_s, med_e = starts[len(starts) // 2], ends[len(ends) // 2]

    flank_info = extract_core_flanks(seq, med_s, med_e, pad=4)
    cargo = classify_insert_cargo_scale(med_e - med_s)
    res: dict = {
        "method": "minimap2_cigar_and_split_empty_site",
        "confidence": "high" if len(candidates) >= 3 else "medium",
        "empty_site_hits": len(candidates),
        "insert_start": med_s,
        "insert_end": med_e,
        "insert_len": med_e - med_s,
        "cargo_scale": cargo,
        "expanded_cargo_is110": cargo["expanded_cargo_is110"],
        **flank_info,
        "candidate_spans": top_cands[:3],
    }
    if orf_start is not None and orf_end is not None:
        le_l, re_l = _compute_le_re_lens(med_s, med_e, orf_start, orf_end, strand)
        res["le_len"] = le_l
        res["re_len"] = re_l
        # 若检测到空位的同时 RE 占优，顺带扫描亚末端 IR 作为 IS1111 佐证
        res["subterminal_ir"] = scan_is1111_subterminal_ir(seq, orf_start=orf_start, orf_end=orf_end, strand=strand)
    return res


def apply_subtype_conditional_ir_gate(
    s2: dict,
    posterior: dict | None,
    seq: str | None = None,
) -> dict:
    """
    IS-RNA-Scout v6.0 后置式亚型条件 2-mm 亚末端 IR 门控（打破 Step 2 与贝叶斯融合之间的循环依赖）：
    - 若 Step 2 已命中空位（empty_site_hits > 0）或已锁定 0–1 mm 高置信 IR，原样保留；
    - 若无空位但检测到 2-mm 亚末端 IR：
      * 当贝叶斯融合后验倾向 IS1111（p_is1111 >= p_is110 且 p_is1111 > 0）时，放行并提升为合法 RE 边界候选；
      * 当倾向 IS110（p_is110 > p_is1111）时，严格拦截该 2-mm 伪 IR，避免覆盖 IS110 LE 侧翼。
    """
    out = dict(s2 or {})
    if int(out.get("empty_site_hits", 0) or 0) > 0 or out.get("confidence") == "subterminal_ir_high_conf":
        out["ir_gate_decision"] = "kept_existing_high_conf"
        return out

    sub_ir = out.get("subterminal_ir") or {}
    if (
        sub_ir.get("found")
        and int(sub_ir.get("mismatches", 99)) == 2
        and sub_ir.get("est_insert_start") is not None
        and sub_ir.get("est_insert_end") is not None
    ):
        post = posterior or {}
        p_is1111 = float(post.get("IS1111", 0.0) or 0.0)
        p_is110 = float(post.get("IS110", 0.0) or 0.0)
        if p_is1111 >= p_is110 and p_is1111 > 0.0:
            ins_s = int(sub_ir["est_insert_start"])
            ins_e = int(sub_ir["est_insert_end"])
            out.update(
                {
                    "method": "subterminal_ir_cond_2mm_fallback",
                    "confidence": "subterminal_ir_cond_2mm",
                    "insert_start": ins_s,
                    "insert_end": ins_e,
                    "insert_len": ins_e - ins_s,
                    "le_len": sub_ir.get("le_len"),
                    "re_len": sub_ir.get("re_len"),
                    "cargo_scale": classify_insert_cargo_scale(ins_e - ins_s),
                    "ir_gate_decision": "promoted_2mm_ir_for_is1111",
                }
            )
            if seq:
                out.update(extract_core_flanks(seq, ins_s, ins_e, pad=4))
            return out

        out.update(
            {
                "insert_start": None,
                "insert_end": None,
                "insert_len": None,
                "le_len": None,
                "re_len": None,
                "ir_gate_decision": "blocked_2mm_ir_for_is110",
            }
        )
        return out

    out["ir_gate_decision"] = "no_2mm_ir_candidate"
    return out


# 向后兼容别名
run_route_b_minimap2 = run_is110_minimap2
