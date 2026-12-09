"""
IS-RNA-Scout v5.1 — 机制级 TPN（Total Pairing Number）与大载货半匹配（Half-Match）验证器
文献借鉴：
1) COMPASS / Evo-PIN (Arc Institute, bioRxiv Oct 2026)：使用 TPN（TBL+DBL 与靶标/供体 DNA 总配对碱基数，>28 为高特异性潜力）
   筛选超长识别环新同源物；
2) Large-Cargo IS110 (bioRxiv Aug/Oct 2026)：天然扩展型大载货 IS110 常携带耐药基因（4–25 kb），边界常表现为 bRNA–DNA 半匹配（half-match），
   且存在比经典 177 nt 更紧凑（70–99 nt）的 putative Bridge RNA。
"""
from __future__ import annotations

from typing import Any

WC_GU = {
    ("A", "T"), ("T", "A"), ("A", "U"), ("U", "A"),
    ("G", "C"), ("C", "G"), ("G", "T"), ("T", "G"), ("G", "U"), ("U", "G"),
}


def extract_internal_loop_segments(rna_seq: str, dot_bracket: str, min_loop_len: int = 6) -> list[str]:
    """从 ViennaRNA 点括号串中提取单链环区段（用于 TBL/DBL 互补配对扫描）。"""
    seq = rna_seq.upper().replace("T", "U")
    segs: list[str] = []
    cur: list[str] = []
    for ch, db in zip(seq, dot_bracket):
        if db == ".":
            cur.append(ch)
        else:
            if len(cur) >= min_loop_len:
                segs.append("".join(cur))
            cur = []
    if len(cur) >= min_loop_len:
        segs.append("".join(cur))
    return segs


def best_antiparallel_duplex_bp(rna_seg: str, dna_seq: str, max_mm: int = 2) -> dict[str, Any]:
    """无外依赖快速反向平行 RNA–DNA 互补配对扫描（支持 Watson-Crick 与 G-U 摆动配对及半匹配识别）。"""
    r = rna_seg.upper().replace("T", "U")
    d = dna_seq.upper().replace("U", "T")
    best_bp = 0
    best_span = 0
    best_pos = -1

    # 反向互补方向滑窗：r[0..] 对应 d[j..][::-1]
    for win in range(min(len(r), len(d), 22), 5, -1):
        for i in range(0, len(r) - win + 1):
            r_sub = r[i:i + win]
            for j in range(0, len(d) - win + 1):
                d_rev = d[j:j + win][::-1]
                matches = sum(1 for a, b in zip(r_sub, d_rev) if (a, b) in WC_GU)
                if (win - matches) <= max_mm and matches > best_bp:
                    best_bp = matches
                    best_span = win
                    best_pos = j
        if best_bp >= win - 1:
            break
    return {"paired_bp": best_bp, "span_len": best_span, "dna_offset": best_pos}


def compute_tpn_and_halfmatch(
    rna_seq: str,
    dot_bracket: str,
    donor_junction_dna: str,
    target_dna: str | None = None,
) -> dict[str, Any]:
    """
    计算候选 Bridge/seekRNA 的机制级 TPN（Total Pairing Number）与半匹配状态：
    - donor_pairing_bp：所有内环区段与环化 LE-Core-RE 供体接头的最佳互补配对数；
    - target_pairing_bp：若提供空位靶标 DNA，计算另一独立内环与靶标 DNA 的最佳互补配对数（否则仅计 donor）；
    - half_match_detected：单侧配对 >= 7 bp 但另一侧弱/缺失，提示大载货 IS110 常见的半匹配边界模式。
    """
    loops = extract_internal_loop_segments(rna_seq, dot_bracket, min_loop_len=6)
    if not loops:
        return {
            "n_loops_scanned": 0,
            "donor_pairing_bp": 0,
            "target_pairing_bp": 0,
            "tpn_total": 0,
            "half_match_detected": False,
            "edit_potential_tier": "WEAK",
        }

    donor_hits = [best_antiparallel_duplex_bp(lp, donor_junction_dna) for lp in loops]
    best_d_idx = max(range(len(donor_hits)), key=lambda k: donor_hits[k]["paired_bp"])
    donor_bp = donor_hits[best_d_idx]["paired_bp"]

    target_bp = 0
    if target_dna:
        other_indices = [k for k in range(len(loops)) if k != best_d_idx] or [best_d_idx]
        target_hits = [best_antiparallel_duplex_bp(loops[k], target_dna) for k in other_indices]
        target_bp = max(h["paired_bp"] for h in target_hits)

    tpn = donor_bp + target_bp
    if target_dna:
        half_match = (donor_bp >= 7 and target_bp < 6) or (target_bp >= 7 and donor_bp < 6)
        if tpn >= 28:
            tier = "HIGH_TPN_EDITING_CANDIDATE"
        elif tpn >= 14 or donor_bp >= 9:
            tier = "STANDARD_BRIDGE_MATCH"
        elif half_match:
            tier = "HALF_MATCH_EXPANDED_CANDIDATE"
        else:
            tier = "WEAK"
    else:
        # 无空位单侧供体模式（仅拼接环化供体 LE_tip + Core + RE_tip，不含靶标空位 DNA）
        half_match = donor_bp >= 7
        if donor_bp >= 11:
            tier = "HIGH_DONOR_MATCH_NO_EMPTY_SITE"
        elif donor_bp >= 9:
            tier = "STANDARD_DONOR_MATCH_NO_EMPTY_SITE"
        elif half_match:
            tier = "HALF_MATCH_EXPANDED_CANDIDATE"
        else:
            tier = "WEAK"

    return {
        "n_loops_scanned": len(loops),
        "donor_pairing_bp": int(donor_bp),
        "target_pairing_bp": int(target_bp),
        "tpn_total": int(tpn),
        "has_target_dna": bool(target_dna),
        "half_match_detected": bool(half_match),
        "edit_potential_tier": tier,
    }


def build_donor_junction_dna(seq: str, ins_start: int, ins_end: int, tip_len: int = 24) -> str:
    """构造环化 IS110/IS1111 供体接头 DNA（RE_tip + Core + LE_tip），供无空位场景下的单侧 TPN 扫描。"""
    s = seq.upper()
    n = len(s)
    a = max(0, min(n, int(ins_start)))
    b = max(a, min(n, int(ins_end)))
    le_tip = s[a : min(n, a + tip_len)]
    re_tip = s[max(0, b - tip_len) : b]
    return re_tip + le_tip


def classify_insert_cargo_scale(insert_len: int) -> dict[str, Any]:
    """区分经典极简 IS110/IS1111（1.0–4.0 kb）与大载货扩展型 IS110（4.0–25.0 kb）。"""
    if 500 <= insert_len <= 4000:
        return {"cargo_mode": "canonical_minimal", "expanded_cargo_is110": False, "valid_range": True}
    if 4000 < insert_len <= 25000:
        return {"cargo_mode": "expanded_large_cargo", "expanded_cargo_is110": True, "valid_range": True}
    return {"cargo_mode": "out_of_range", "expanded_cargo_is110": False, "valid_range": False}
