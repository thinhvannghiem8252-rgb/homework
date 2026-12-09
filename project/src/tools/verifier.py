"""
Step 4 双重引擎（v4.0 —— 聚焦 IS110 / IS1111 Bridge RNA & seekRNA）：
1) verify_online(state, model_output)：严格在线零幻觉确定性校验器
   - 路由收敛为三分类：IS110 / IS1111 / NEGATIVE（移除 ROUTE_A_IS200_605 与 five_prime_type）
   - 专攻四大客观不变量：
     ① IS110 vs IS1111 vs NEGATIVE 真伪与路由自洽（绝不锁死 DeepSeek 冲突仲裁权）
     ② LE vs RE 极性消歧与 ERR_WRONG_FLANK 自修复
     ③ Bridge/seekRNA 多 contig 正负链切片一致与零数值幻觉（rna_len == rna_end - rna_start）
     ④ ViennaRNA 折叠结构核查（检查非编码区是否形成有效茎环/内环结构，失败报 ERR_POOR_BRIDGE_FOLD 触发扩窗/换端重试）
2) evaluate_offline(gt_state, model_output)：离线真值评估与 GRPO RLVR 奖励引擎
   - 专攻 IS110 / IS1111 / NEGATIVE 判别、LE vs RE 极性、双端边界误差、零数值幻觉与报错修复轮评分。
"""
from __future__ import annotations

import json
import re
from Bio import SeqIO
from Bio.Seq import Seq

JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
VALID_ROUTES = {"IS110", "IS1111", "NEGATIVE"}
BASE_REQUIRED_KEYS = {"is_valid_is", "assigned_route"}
POS_REQUIRED_KEYS = {"contig_id", "strand", "rna_start", "rna_end", "rna_len", "ncr_side"}
# 基于 30 例 IS110/IS1111 金标准实测范围 (177-381 nt) 设定保守物理长度门控
MIN_RNA_LEN = 100
MAX_RNA_LEN = 450


def _extract_last_balanced_json_object(text: str) -> dict | None:
    """在文本中扫描所有花括号平衡的 JSON 对象，返回最后一个可被 json.loads 解析的 dict。"""
    candidates: list[dict] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        escaped = False
        j = i
        while j < n:
            ch = text[j]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = text[i : j + 1]
                        try:
                            obj = json.loads(snippet)
                            if isinstance(obj, dict):
                                candidates.append(obj)
                        except json.JSONDecodeError:
                            pass
                        i = j
                        break
            j += 1
        i += 1
    return candidates[-1] if candidates else None


def extract_strict_json(text: str) -> dict | None:
    """
    严格提取模型输出中的 JSON dict（杜绝正文子串白嫖）：
    1) 优先在 </think> 之后匹配最后一个 ```json ... ``` 或 ``` ... ``` 代码块；
    2) 若无围栏代码块，则尝试纯文本解析或在 </think> 后扫描平衡花括号 JSON 对象兜底。
    """
    if not isinstance(text, str) or not text.strip():
        return None

    post_think = text.split("</think>")[-1] if "</think>" in text else text

    for region in (post_think, text):
        matches = JSON_BLOCK_RE.findall(region)
        for raw in reversed(matches):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    stripped = post_think.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    return _extract_last_balanced_json_object(post_think)


def parse_dot_bracket_pairs(dot_bracket: str) -> dict[int, int]:
    """用栈解析标准点括号结构，返回所有真实碱基配对 {open_idx: close_idx}。"""
    stack: list[int] = []
    pairs: dict[int, int] = {}
    for idx, ch in enumerate(dot_bracket):
        if ch == "(":
            stack.append(idx)
        elif ch == ")":
            if stack:
                open_idx = stack.pop()
                pairs[open_idx] = idx
    return pairs


def analyze_bridge_fold(
    dot_bracket: str,
    mfe_kcal_mol: float | None = None,
    min_paired_frac: float = 0.45,
    min_stem_len: int = 4,
    min_stems: int = 4,
    require_nested: bool = True,
    max_mfe_per_nt: float = -0.20,
) -> dict:
    """
    基于栈配对关系的 Bridge RNA / seekRNA 二级结构核查器（替代原 R4 3' 末端发夹检查）：
    检查非编码区 ViennaRNA 折叠结果是否具备有效多茎环与内环/嵌套拓扑：
    - paired_frac >= min_paired_frac（实测 30 例金标准最小 0.515，均值 0.620）
    - 长度 >= min_stem_len 的真实连续茎段数 n_stems >= min_stems（实测最小 6）
    - 存在嵌套茎-内环/多分支环结构 has_internal_or_nested_loop（实测 30/30 为 True）
    - 若提供 mfe_kcal_mol，单位碱基自由能 mfe_per_nt <= max_mfe_per_nt（实测最弱 -0.237）
    """
    if not dot_bracket or len(dot_bracket) < 20:
        return {
            "valid": False,
            "length": len(dot_bracket) if dot_bracket else 0,
            "paired_frac": 0.0,
            "n_stems": 0,
            "has_internal_or_nested_loop": False,
            "mfe_per_nt": None,
        }

    pairs = parse_dot_bracket_pairs(dot_bracket)
    n = len(dot_bracket)
    paired_frac = (2.0 * len(pairs)) / n

    # 提取全部连续无错配螺旋茎段 (i_start, i_end, j_start, j_end, stem_len)
    visited: set[int] = set()
    stems: list[tuple[int, int, int, int, int]] = []
    for i in sorted(pairs):
        if i in visited:
            continue
        j = pairs[i]
        k = 0
        while (i + k) in pairs and pairs[i + k] == (j - k):
            visited.add(i + k)
            k += 1
        if k >= min_stem_len:
            stems.append((i, i + k - 1, j - k + 1, j, k))

    # 检查是否存在嵌套茎环（构成内环 / 凸环 / 多分支环，反映 Bridge/seekRNA 典型结构）
    has_nested = any(a[0] < b[0] and b[3] < a[3] for a in stems for b in stems)

    mfe_per_nt = (float(mfe_kcal_mol) / n) if mfe_kcal_mol is not None else None
    mfe_ok = True if mfe_per_nt is None else (mfe_per_nt <= max_mfe_per_nt)

    valid = (
        paired_frac >= min_paired_frac
        and len(stems) >= min_stems
        and (has_nested or not require_nested)
        and mfe_ok
    )
    return {
        "valid": valid,
        "length": n,
        "paired_frac": round(paired_frac, 4),
        "n_stems": len(stems),
        "has_internal_or_nested_loop": has_nested,
        "mfe_per_nt": round(mfe_per_nt, 4) if mfe_per_nt is not None else None,
    }


def has_valid_bridge_fold(
    dot_bracket: str,
    mfe_kcal_mol: float | None = None,
    min_paired_frac: float = 0.45,
    min_stem_len: int = 4,
    min_stems: int = 4,
    require_nested: bool = True,
    max_mfe_per_nt: float = -0.20,
) -> bool:
    """便捷布尔封装：判断点括号结构是否为有效的 Bridge RNA / seekRNA 茎环+内环折叠。"""
    return bool(
        analyze_bridge_fold(
            dot_bracket=dot_bracket,
            mfe_kcal_mol=mfe_kcal_mol,
            min_paired_frac=min_paired_frac,
            min_stem_len=min_stem_len,
            min_stems=min_stems,
            require_nested=require_nested,
            max_mfe_per_nt=max_mfe_per_nt,
        )["valid"]
    )



def check_side_coord_geometry(
    rna_start: int,
    rna_end: int,
    orf_start: int,
    orf_end: int,
    strand: str,
    ncr_side: str,
    tolerance_bp: int = 30,
) -> bool:
    """
    v5.0 几何一致性校验：确保输出 [rna_start, rna_end) 真正位于声明的 LE(5'上游) 或 RE(3'下游) 侧。
    - strand == '+': LE 位于 ORF 左侧 (rna_end <= orf_start + tol), RE 位于 ORF 右侧 (rna_start >= orf_end - tol)
    - strand == '-': LE 位于 ORF 右侧 (rna_start >= orf_end - tol), RE 位于 ORF 左侧 (rna_end <= orf_start + tol)
    """
    if strand == "+":
        if ncr_side == "LE":
            return rna_end <= orf_start + tolerance_bp
        if ncr_side == "RE":
            return rna_start >= orf_end - tolerance_bp
    elif strand == "-":
        if ncr_side == "LE":
            return rna_start >= orf_end - tolerance_bp
        if ncr_side == "RE":
            return rna_end <= orf_start + tolerance_bp
    return False


def verify_online(state: dict, model_output: str) -> dict:
    """
    在线零幻觉确定性校验（v4.0，不依赖上帝视角真值）：
    1) JSON 合法与三分类路由（IS110 / IS1111 / NEGATIVE）自洽；
    2) 多 contig 正负链切片一致与长度算术零幻觉；
    3) LE vs RE 极性消歧与 ERR_WRONG_FLANK 自修复；
    4) ViennaRNA 茎环/内环折叠核查与 ERR_POOR_BRIDGE_FOLD 自修复。
    """
    errors: list[str] = []
    hints: list[str] = []
    reward = 0.0

    parsed = extract_strict_json(model_output)
    if parsed is None:
        return {
            "passed": False,
            "reward": -3.0,
            "error_codes": ["ERR_INVALID_JSON"],
            "repair_hints": ["输出必须包含唯一合法的 ```json ... ``` 结构化结果块。"],
            "parsed": None,
        }

    missing_base = BASE_REQUIRED_KEYS - set(parsed.keys())
    if missing_base:
        errors.append("ERR_MISSING_FIELDS")
        hints.append(f"缺少基础必填字段：{sorted(missing_base)}。")
        reward -= 1.5
        return {
            "passed": False,
            "reward": round(reward, 2),
            "error_codes": errors,
            "repair_hints": hints,
            "parsed": parsed,
        }

    assigned_route = parsed.get("assigned_route")
    if assigned_route not in VALID_ROUTES:
        errors.append("ERR_INVALID_ROUTE")
        hints.append(f"assigned_route 必须属于 {sorted(VALID_ROUTES)}，当前为 {assigned_route!r}。")
        reward -= 1.5

    # 阴性/假基因/非 IS110（含 IS200/605 TnpB 与 DDE）拦截路径：允许自主判为 NEGATIVE，但须布尔自洽
    if parsed.get("is_valid_is") is False:
        if assigned_route == "NEGATIVE":
            return {
                "passed": True,
                "reward": 2.0,
                "error_codes": [],
                "repair_hints": [],
                "parsed": parsed,
            }
        errors.append("ERR_ROUTE_VALIDITY_CONFLICT")
        hints.append("is_valid_is 为 false 时，assigned_route 必须为 'NEGATIVE'。")
        return {
            "passed": False,
            "reward": -2.0,
            "error_codes": errors,
            "repair_hints": hints,
            "parsed": parsed,
        }

    if parsed.get("is_valid_is") is not True:
        errors.append("ERR_INVALID_BOOL")
        hints.append("is_valid_is 必须为布尔值 true 或 false。")
        reward -= 1.0

    if assigned_route == "NEGATIVE":
        errors.append("ERR_ROUTE_VALIDITY_CONFLICT")
        hints.append("is_valid_is 为 true 时，assigned_route 必须为 'IS110' 或 'IS1111'。")
        reward -= 1.5

    # 若当前处于报错修复轮且输出了有效 repair_action，直接核查修复动作结构
    if state.get("pending_repair") and isinstance(parsed.get("repair_action"), dict) and parsed["repair_action"]:
        return {
            "passed": len(errors) == 0,
            "reward": round(reward + 1.0, 2),
            "error_codes": errors,
            "repair_hints": hints,
            "parsed": parsed,
        }

    missing_pos = POS_REQUIRED_KEYS - set(parsed.keys())
    if missing_pos:
        errors.append("ERR_MISSING_FIELDS")
        hints.append(f"阳性位点缺少必填字段：{sorted(missing_pos)}。")
        reward -= 1.5

    # 读取输入多 contig FASTA
    contig_map: dict[str, str] = {}
    if state.get("input_fasta"):
        contig_map = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(state["input_fasta"], "fasta")}
    elif isinstance(state.get("contig_seqs"), dict):
        contig_map = {k: v.upper() for k, v in state["contig_seqs"].items()}

    dna = state.get("step2_dna_boundary", {})
    rna = state.get("step3_rna_boundary", {})
    cid = parsed.get("contig_id")
    strand = parsed.get("strand")
    s, e = parsed.get("rna_start"), parsed.get("rna_end")
    rna_len = parsed.get("rna_len")

    # R1: 多 contig + 正负链切片与长度算术一致性
    coords_valid = False
    dynamic_resliced = False
    sliced = ""
    if strand not in ("+", "-"):
        errors.append("ERR_INVALID_STRAND")
        hints.append(f"strand 必须为 '+' 或 '-'，当前为 {strand!r}。")
        reward -= 1.0
    elif cid in contig_map and isinstance(s, int) and isinstance(e, int):
        genome_seq = contig_map[cid]
        if 0 <= s < e <= len(genome_seq):
            coords_valid = True
            sliced = genome_seq[s:e]
            if strand == "-":
                sliced = str(Seq(sliced).reverse_complement())

            expected_len = e - s
            if isinstance(rna_len, int) and rna_len == expected_len:
                reward += 1.0
            else:
                errors.append("ERR_NUMERIC_HALLUCINATION")
                hints.append(f"输出 rna_len={rna_len} 与坐标跨度 {e}-{s}={expected_len} 不一致。")
                reward -= 1.5

            # v7.0: 解除对 LLM 自由边界精修的结构性锁死
            # 1) 若模型显式输出了 rna_seq，则强制逐碱基核对；
            # 2) 若模型未输出 rna_seq 且坐标与工具预计算窗口一致，则沿用工具 rna_seq 核验链方向（拦截链翻转）；
            # 3) 若模型未输出 rna_seq 且主动调整了 (rna_start, rna_end)，则允许按新坐标实时重切 FASTA 并动态重算折叠。
            same_as_precomputed = (
                rna.get("rna_start") == s and rna.get("rna_end") == e
            )
            explicit_seq = parsed.get("rna_seq")
            if explicit_seq:
                if explicit_seq.upper().replace("T", "U") == sliced.replace("T", "U"):
                    reward += 1.0
                else:
                    errors.append("ERR_SEQ_MISMATCH")
                    hints.append("RNA 序列与原 FASTA 指定 contig/链方向的切片不符，请核查 strand 与 0-based 坐标。")
                    reward -= 1.0
            elif same_as_precomputed and rna.get("rna_seq"):
                if str(rna["rna_seq"]).upper().replace("T", "U") == sliced.replace("T", "U"):
                    reward += 1.0
                else:
                    errors.append("ERR_SEQ_MISMATCH")
                    hints.append("RNA 序列与原 FASTA 指定 contig/链方向的切片不符，请核查 strand 与 0-based 坐标。")
                    reward -= 1.0
            else:
                # 自由边界精修分支：须确保链方向与 Step 1 主 ORF 一致（若存在）
                best_orf = (state.get("step1_protein") or {}).get("best_orf") or {}
                orf_strand = best_orf.get("strand")
                if orf_strand in ("+", "-") and strand != orf_strand:
                    errors.append("ERR_SEQ_MISMATCH")
                    hints.append(f"自由精修窗口链方向 strand={strand} 与主 ORF 链方向 {orf_strand} 不一致。")
                    reward -= 1.0
                else:
                    dynamic_resliced = True
                    reward += 1.0
        else:
            errors.append("ERR_COORD_OUT_OF_RANGE")
            hints.append(f"坐标 [{s}, {e}) 超出 contig {cid} 长度 {len(genome_seq)}。")
            reward -= 1.0
    else:
        errors.append("ERR_SEQ_UNVERIFIABLE")
        hints.append("contig_id 不存在于输入 FASTA 或缺少整型坐标。")
        reward -= 1.0

    # R2: 若 Step 3 工具已给出实测 rna_len 且与当前坐标对应，核查未虚报长度
    if coords_valid and rna.get("rna_len") is not None and rna.get("rna_start") == s and rna.get("rna_end") == e:
        if rna_len != int(rna["rna_len"]):
            errors.append("ERR_NUMERIC_HALLUCINATION")
            hints.append(f"输出长度 {rna_len} 与工具实测 {rna.get('rna_len')} 不一致。")
            reward -= 1.0

    # R2b (v5.1): 物理长度门控 + 紧凑型 Bridge RNA 软容忍（借鉴 2026 大载货/紧凑 bRNA 研究）
    # 70-99 nt 若具备机制级 TPN/半匹配证据则仅作软提示而不一刀切拒判；<70 或 >450 nt 仍为硬错误
    tpn_info = rna.get("tpn_metrics") or {}
    compact_supported = (
        isinstance(rna_len, int)
        and 70 <= rna_len < MIN_RNA_LEN
        and (int(tpn_info.get("tpn_total", 0)) >= 12 or bool(tpn_info.get("half_match_detected", False)))
    )
    if coords_valid and isinstance(rna_len, int):
        if not (MIN_RNA_LEN <= rna_len <= MAX_RNA_LEN) and not compact_supported:
            errors.append("ERR_RNA_LEN_OUT_OF_RANGE")
            hints.append(
                f"Bridge/seekRNA 长度 rna_len={rna_len} 超出合理物理范围 [{MIN_RNA_LEN}, {MAX_RNA_LEN}] nt"
                f"（70–99 nt 紧凑型须同时具备 TPN>=12 或半匹配机制证据），请调整 search_window 或切换 ncr_side。"
            )
            reward -= 1.0
    if int(tpn_info.get("tpn_total", 0)) >= 14:
        reward += 0.5

    # R3: LE vs RE 极性消歧核查（支持基于 Step 2 实测 le_len/re_len 及模型路由自洽的极端冲突检测）
    side = parsed.get("ncr_side")
    if side not in ("LE", "RE"):
        errors.append("ERR_WRONG_FLANK")
        hints.append("ncr_side 必须为 'LE'（IS110 Bridge RNA）或 'RE'（IS1111 seekRNA），请输出 repair_action 修正。")
        reward -= 1.0
    else:
        flank_conflict = False
        if dna and (dna.get("le_len") is not None or dna.get("re_len") is not None):
            le_l = int(dna.get("le_len", 0) or 0)
            re_l = int(dna.get("re_len", 0) or 0)
            # 极端长度冲突：选定端过短 (<80 nt) 而对侧充足 (>150 nt)
            wrong_len = (side == "LE" and le_l < 80 and re_l > 150) or (side == "RE" and re_l < 80 and le_l > 150)
            # 路由与侧翼严重矛盾：IS110 典型位于 LE，IS1111 典型位于 RE
            wrong_route_side = (
                (assigned_route == "IS110" and side == "RE" and le_l >= 120 and re_l < 120)
                or (assigned_route == "IS1111" and side == "LE" and re_l >= 120 and le_l < 120)
            )
            flank_conflict = wrong_len or wrong_route_side
        if flank_conflict:
            errors.append("ERR_WRONG_FLANK")
            target_side = "RE" if side == "LE" else "LE"
            hints.append(
                f"所选非编码端 {side} 与实测侧翼长度/亚型冲突，请输出 repair_action={{\"ncr_side\": \"{target_side}\"}} 切换对侧重跑 Step 3。"
            )
            reward -= 1.0
        else:
            reward += 1.0

    # R3b (v5.0): 坐标-侧翼几何一致性校验（防止类似 IS1618 输出 side='RE' 却配 LE 坐标仍 PASS）
    best_orf = (state.get("step1_protein") or {}).get("best_orf") or state.get("best_orf") or {}
    if (
        coords_valid
        and side in ("LE", "RE")
        and isinstance(best_orf.get("start"), int)
        and isinstance(best_orf.get("end"), int)
    ):
        orf_strand = best_orf.get("strand") or strand
        if not check_side_coord_geometry(s, e, best_orf["start"], best_orf["end"], orf_strand, side):
            errors.append("ERR_SIDE_COORD_MISMATCH")
            hints.append(
                f"输出坐标 [{s}, {e}) 与声明侧翼 ncr_side={side}（strand={orf_strand}, ORF=[{best_orf['start']}, {best_orf['end']})）几何矛盾，"
                f"请修正坐标或切换 ncr_side 后重试。"
            )
            reward -= 1.5

    # R4b (v5.0): 可选 2D BPPM CNN 假阳性发夹门控
    cnn2d = rna.get("cnn2d_probs") or {}
    if isinstance(cnn2d, dict) and float(cnn2d.get("FAKE_HAIRPIN", 0.0)) > 0.70:
        errors.append("ERR_POOR_BRIDGE_FOLD")
        hints.append(
            f"2D BPPM 卷积判别器判定当前窗口为假阳性发夹 (P_fake={cnn2d['FAKE_HAIRPIN']:.3f})，"
            f"请输出 repair_action 切换对侧或调整窗口。"
        )
        reward -= 1.0

    # R4: ViennaRNA 折叠结构核查（v7.0 支持自由精修窗口实时调用 RNAfold 动态重算折叠，防止复用陈旧 dot_bracket）
    dot_bracket = rna.get("viennarna_dot_bracket") or rna.get("dot_bracket")
    mfe_for_check = rna.get("mfe_kcal_mol")
    if dynamic_resliced and coords_valid and 50 <= len(sliced) <= MAX_RNA_LEN:
        try:
            import subprocess
            proc = subprocess.run(
                ["RNAfold", "--noPS"],
                input=sliced.upper().replace("T", "U") + "\n",
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if len(lines) >= 2:
                parts = lines[1].split(" ", 1)
                dot_bracket = parts[0].strip()
                m_mfe = re.search(r"(-?\d+(?:\.\d+)?)", parts[1] if len(parts) > 1 else "")
                mfe_for_check = float(m_mfe.group(1)) if m_mfe else None
        except Exception:
            # 无 RNAfold 二进制的纯逻辑测试环境：跳过陈旧 dot_bracket 以防错判新切片
            dot_bracket = None
            mfe_for_check = None

    if dot_bracket:
        if compact_supported:
            fold_check = analyze_bridge_fold(
                dot_bracket,
                mfe_kcal_mol=mfe_for_check,
                min_paired_frac=0.38,
                min_stems=2,
                max_mfe_per_nt=-0.15,
            )
        else:
            fold_check = analyze_bridge_fold(dot_bracket, mfe_kcal_mol=mfe_for_check)
        if fold_check["valid"]:
            reward += 0.5
        else:
            errors.append("ERR_POOR_BRIDGE_FOLD")
            alt_side = "RE" if side == "LE" else "LE"
            hints.append(
                f"ViennaRNA 折叠未形成有效 Bridge/seekRNA 茎环+内环结构"
                f"（paired_frac={fold_check['paired_frac']}, n_stems={fold_check['n_stems']}, "
                f"nested={fold_check['has_internal_or_nested_loop']}, mfe_per_nt={fold_check['mfe_per_nt']}），"
                f"请输出 repair_action 扩大 search_window（如 340）或切换 ncr_side='{alt_side}' 重试。"
            )
            reward -= 0.5

    return {
        "passed": len(errors) == 0,
        "reward": round(reward, 2),
        "error_codes": errors,
        "repair_hints": hints,
        "parsed": parsed,
        "dynamic_resliced": dynamic_resliced,
    }


def evaluate_offline(gt_state: dict, model_output: str) -> dict:
    """
    离线真值评分引擎（v4.0，用于 GRPO 可验证奖励与 50 例金标准盲测）：
    - 专攻 IS110 / IS1111 / NEGATIVE 仲裁、LE vs RE 极性消歧、Bridge/seekRNA 双端边界误差、
      零数值幻觉与 prior_error（ERR_WRONG_FLANK / ERR_POOR_BRIDGE_FOLD）自修复评分。
    """
    parsed = extract_strict_json(model_output)
    if parsed is None:
        return {"valid_json": False, "reward": -2.0, "details": {"error": "ERR_INVALID_JSON"}}

    r = 0.0
    details: dict = {"valid_json": True}

    # 1. 真伪判别与三分类路由（IS110 / IS1111 / NEGATIVE）
    route_match = (
        parsed.get("is_valid_is") == gt_state["is_valid_is"]
        and parsed.get("assigned_route") == gt_state["assigned_route"]
    )
    details["route_match"] = route_match
    r += 1.5 if route_match else -1.5

    # 2. 报错修复轮专属分支：仅评定修复动作参数，不要求提前猜测重跑后的新坐标
    prior_err = gt_state.get("prior_error")
    if prior_err:
        action = parsed.get("repair_action") if isinstance(parsed.get("repair_action"), dict) else {}
        if prior_err == "ERR_WRONG_FLANK":
            ok = action.get("ncr_side") == gt_state.get("expected_fix_ncr_side")
            details["repair_match"] = ok
            r += 2.0 if ok else -1.5
        elif prior_err == "ERR_POOR_BRIDGE_FOLD":
            win = action.get("search_window", 0)
            fix_side = action.get("ncr_side")
            expected_side = gt_state.get("expected_fix_ncr_side")
            win_ok = isinstance(win, int) and 220 <= win <= 420
            side_ok = (fix_side == expected_side) if expected_side else (fix_side in ("LE", "RE"))
            ok = win_ok or side_ok
            details["repair_match"] = ok
            r += 2.0 if ok else -1.5
        elif prior_err == "ERR_RNA_LEN_OUT_OF_RANGE":
            win = action.get("search_window", 0)
            fix_side = action.get("ncr_side")
            win_ok = isinstance(win, int) and 150 <= win <= 380
            side_ok = fix_side in ("LE", "RE")
            ok = win_ok or side_ok
            details["repair_match"] = ok
            r += 2.0 if ok else -1.5
        else:
            details["repair_match"] = bool(action)
            r += 1.0 if action else -1.0
        return {"valid_json": True, "reward": round(r, 2), "details": details}

    # 3. 阴性/假基因/IS200困难负样本：正确拒绝即可直接结算
    if not gt_state["is_valid_is"]:
        return {"valid_json": True, "reward": round(r, 2), "details": details}

    # 4. LE vs RE 极性精确匹配
    ncr_ok = parsed.get("ncr_side") == gt_state.get("ncr_side")
    details["ncr_match"] = ncr_ok
    r += 1.0 if ncr_ok else -1.0

    # 5. Bridge/seekRNA 边界坐标精度奖励（综合起止双端误差并单独记录 end_abs_error）
    p_start, p_end = parsed.get("rna_start"), parsed.get("rna_end")
    g_start, g_end = gt_state.get("rna_start"), gt_state.get("rna_end")
    if isinstance(p_end, int) and isinstance(g_end, int):
        end_err = abs(p_end - g_end)
        details["end_abs_error"] = end_err
        if isinstance(p_start, int) and isinstance(g_start, int):
            start_err = abs(p_start - g_start)
            details["start_abs_error"] = start_err
            boundary_err = 0.5 * (start_err + end_err)
        else:
            boundary_err = float(end_err)
        details["mean_boundary_error"] = round(boundary_err, 2)
        if boundary_err <= 2.0:
            r += 1.5
        elif boundary_err <= 5.0:
            r += 0.75
        elif boundary_err <= 15.0:
            r += 0.25
        else:
            r -= 1.0
    else:
        details["end_abs_error"] = None
        details["mean_boundary_error"] = None
        r -= 1.0

    # 6. 零数值幻觉（rna_len 与 rna_end - rna_start 绝对自洽，且与真值 rna_len 一致）
    p_len = parsed.get("rna_len")
    g_len = gt_state.get("rna_len")
    arith_ok = isinstance(p_start, int) and isinstance(p_end, int) and isinstance(p_len, int) and (p_len == p_end - p_start)
    if arith_ok and g_len is not None and abs(p_len - int(g_len)) <= 2:
        details["len_match"] = True
        r += 0.5
    else:
        details["len_match"] = False
        r -= 1.0

    return {"valid_json": True, "reward": round(r, 2), "details": details}


# 向后兼容旧接口别名
verify_and_score = verify_online
