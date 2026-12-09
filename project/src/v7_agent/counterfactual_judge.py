"""
IS-RNA-Scout v7.1 任务二：全袋双侧反事实云端仲裁（Counterfactual Full-Bag Cloud Judge）。

核心设计（严格替代单侧静态二选一，且不向 LLM 喂长段原始 ACGT 序列防坐标幻觉）：
1. 支持 --cloud_mode all | selective：
   - selective 仅在高熵/JS 冲突（来自 Layer 2 校准锁定阈值）、多拷贝 ORF (>1) 或零 API 候选未通过 verifier 时触发；
   - all 对所有含潜在 Pfam 信号（或全量样本）运行 PVS-BoN-3，测算不计 API 成本时的天花板；
2. 将所有候选 ORF 的 LE Top-3 窗 + RE Top-3 窗（含完整 cnn2d_probs, mfe_per_nt, paired_frac, n_stems,
   tpn_bp, tpn_density, 0/1/2-mm IR 与 empty_site 信息，但不含原始长 ACGT 序列）并排输入模型；
3. 强制模型先独立评估三个竞争假设：H1 (IS110-LE)、H2 (IS1111-RE)、H0 (NEGATIVE/Pseudogene) 的支持与反证，
   执行 ESM-2 >= 0.85 防误翻硬护栏，再从候选袋或合法 `trim_unpaired_tail` 动作输出最终 JSON，
   接入 v7.0 verifier（动态重切检验）与 balanced PVS-BoN-3 择优。
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

from src.tools.verifier import extract_strict_json, verify_online
from src.v6_scaling.evidence_v6 import compute_pvs
from src.v7_agent.multi_orf_evidence import (
    evaluate_windows_batch,
    is_dna_anchor_source,
    select_best_nollm_v7_1_locus,
)
from src.v7_agent.react_cloud_agent import annotate_mechanistic_wetlab_design

V7_1_CF_SYSTEM_PROMPT = """你是 IS-RNA-Scout v7.1 反事实仲裁智能体，负责鉴定原核 IS110(LE Bridge RNA) 与 IS1111(RE seekRNA)。
规则：
1. `orf_bags` 列出所有合格 ORF 的 LE/RE Top-3 物理窗：注意 **`c2d_fake` 为假发夹概率（越接近 0 越真实！<0.20 为优质真实折叠，>0.65 为假阳性发夹）**，`c2d_110`/`c2d_1111` 分别为 IS110/IS1111 折叠概率；`dna_anc=1` 表示该窗直接命中空位或 RE 侧 0-2mm 亚末端 IR 物理锚点；另有 `mfe_nt`、`pf`、`st`(茎数)、`dots=[5',3']`、`tpn` 与 `s2` 信息。故意省略长原始 ACGT 序列防幻觉。
2. 先在 `<think>...</think>`(<=150 tok) 依次简评 `H1(IS110-LE)`、`H2(IS1111-RE)`、`H0(NEGATIVE)` 支持与反证，再输出唯一合法 `json` 块。
3. **生物学与 ESM-2 护栏**：
   - 无反转空位证据（`s2.empty==0`）时，**`IS110` 必须选 `LE`（`orf*_LE_*`），`IS1111` 必须选 `RE`（`orf*_RE_*`），严禁跨侧翼混配**。
   - 若 `dna_anc==1` 且 `ok==1`，其边界达 DNA 级精度，即使因单链导引尾导致 `c2d_fake` 偏高也应优先直接 `select_candidate`，且**严禁对 `dna_anc==1` 候选执行 `trim_unpaired_tail`**。
   - 若 `s2` 出现 `0-2 mm` IR 且 `re >= 200` 并明显长于 `le`（`re > le + 60`），除非 RE 全部 `ok==0`，否则强烈支持 `H2(IS1111-RE)`。
   - 若 ORF 上 ESM-2 对某亚型>=0.85，仅当 ① 主推侧最佳窗 `c2d_fake>0.55`、`ok==0` 或本亚型折叠极弱（`c2d_110`/`c2d_1111 < 0.15` 且对侧本亚型 `>=0.75, c2d_fake<=0.10` 且无 `s2` 主侧锁定），或 ② 对侧 `ok==1, c2d_fake<=0.30` 且比主侧低>=0.25、同时 `s2` 未以 `high/medium/0-1mm IR` 锁定主推侧时，方许改判对侧。
4. **动作**：`select_candidate`(选 `selected_cand_id`)、`trim_unpaired_tail`（仅当 `dna_anc==0` 且 `dots>=20` 时合法剪尾并保持 `[100,450]` nt）或 `reject_negative`（仅无 Pfam 或所有侧翼均无效/高 `c2d_fake` 时判阴）。
输出格式：
```json
{"hypotheses":{"H1_IS110_LE":{"support":"...","counter_evidence":"..."},"H2_IS1111_RE":{"support":"...","counter_evidence":"..."},"H0_NEGATIVE":{"support":"...","counter_evidence":"..."}},"action":"select_candidate","selected_cand_id":"orf0_LE_0","trim_5p":0,"trim_3p":0,"is_valid_is":true,"assigned_route":"IS110","orf_idx":0,"contig_id":"CTG","strand":"+","ncr_side":"LE","rna_start":100,"rna_end":320,"rna_len":220}
```
阴性时 `action="reject_negative", selected_cand_id=null, is_valid_is=false, assigned_route="NEGATIVE", strand/ncr_side/rna_start/rna_end/rna_len` 全 `null`。"""


def _summarize_bag_candidate(cand_id: str, orf_idx: int, c: dict[str, Any], s2_conf: str = "") -> dict[str, Any]:
    cp = c.get("cnn2d_probs") or {}
    tm = c.get("tpn_metrics") or {}
    fm = c.get("bridge_fold_metrics") or {}
    db = str(c.get("viennarna_dot_bracket") or "")
    lead_dots = len(db) - len(db.lstrip(".")) if db else 0
    trail_dots = len(db) - len(db.rstrip(".")) if db else 0
    src_short = (
        str(c.get("source") or "")
        .replace("beam_grid", "bg")
        .replace("subterminal_ir_", "ir_")
        .replace("minimap2_cigar_and_split_empty_site", "mm2")
        .replace("multi_orf_local_scan", "mloc")
    )
    eff_conf = str(s2_conf or c.get("s2_confidence", "") or "")
    return {
        "id": cand_id,
        "s": int(c["rna_start"]),
        "e": int(c["rna_end"]),
        "len": int(c["rna_len"]),
        "src": src_short,
        "dna_anc": 1 if is_dna_anchor_source(c.get("source", ""), c.get("ncr_side", ""), eff_conf) else 0,
        "sc": round(float(c.get("beam_score") or 0.0), 2),
        "ok": 1 if c.get("bridge_fold_valid") else 0,
        "mfe_nt": round(float(fm.get("mfe_per_nt") or 0.0), 2),
        "pf": round(float(fm.get("paired_frac") or 0.0), 2),
        "st": fm.get("n_stems"),
        "dots": [lead_dots, trail_dots],
        "c2d_fake": round(float(cp.get("FAKE_HAIRPIN", 1.0)), 3),
        "c2d_110": round(float(cp.get("IS110_FOLD", 0.0)), 3),
        "c2d_1111": round(float(cp.get("IS1111_FOLD", 0.0)), 3),
        "tpn": tm.get("tpn_total"),
        "tpn_d": round(float(c.get("tpn_density") or 0.0), 2),
    }


def _compact_s2_no_raw_seq(s2: dict[str, Any]) -> dict[str, Any]:
    ir = s2.get("subterminal_ir") or {}
    return {
        "conf": s2.get("confidence"),
        "empty": int(s2.get("empty_site_hits", 0) or 0),
        "le": s2.get("le_len"),
        "re": s2.get("re_len"),
        "ir": [bool(ir.get("found")), ir.get("ir_len"), ir.get("mismatches")] if ir.get("found") else [False],
    }


def build_counterfactual_packet(
    locus_id: str,
    contig_id: str,
    seq_len: int,
    profiles: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, tuple[int, dict[str, Any]]]]:
    """
    构建不含长段原始 ACGT 序列的全袋双侧反事实推理数据包（紧凑且保留语义明确字段），并返回 cand_id 索引表。
    """
    cand_lookup: dict[str, tuple[int, dict[str, Any]]] = {}
    orf_blocks: list[dict[str, Any]] = []

    for prof in profiles:
        o_idx = int(prof["orf_idx"])
        s2_conf_p = str((prof.get("step2") or {}).get("confidence", "") or "")
        le_summaries = []
        for c_i, c in enumerate(prof.get("le_candidates") or []):
            cid = f"orf{o_idx}_LE_{c_i}"
            cand_lookup[cid] = (o_idx, c)
            le_summaries.append(_summarize_bag_candidate(cid, o_idx, c, s2_conf=s2_conf_p))

        re_summaries = []
        for c_i, c in enumerate(prof.get("re_candidates") or []):
            cid = f"orf{o_idx}_RE_{c_i}"
            cand_lookup[cid] = (o_idx, c)
            re_summaries.append(_summarize_bag_candidate(cid, o_idx, c, s2_conf=s2_conf_p))

        s1 = prof["step1"]
        orf_o = prof["orf"]
        bf = prof["bayesian_fusion"]
        esm = s1.get("esm2_probs") or {}
        post = bf.get("posterior") or {}
        orf_blocks.append({
            "idx": o_idx,
            "orf": [orf_o.get("start"), orf_o.get("end"), orf_o.get("strand"), orf_o.get("aa_len"), orf_o.get("hmm_evalue")],
            "dom": prof.get("domain_status"),
            "esm2": {
                "NEG": round(float(esm.get("OTHER_OR_NEG", 0.0)), 3),
                "IS110": round(float(esm.get("IS110", 0.0)), 3),
                "IS1111": round(float(esm.get("IS1111", 0.0)), 3),
            },
            "s2": _compact_s2_no_raw_seq(prof["step2"]),
            "bayes": {
                "post": {
                    "NEG": round(float(post.get("OTHER_OR_NEG", 0.0)), 3),
                    "IS110": round(float(post.get("IS110", 0.0)), 3),
                    "IS1111": round(float(post.get("IS1111", 0.0)), 3),
                },
                "route": bf.get("recommended_route"),
                "ent": round(float(bf.get("entropy_total") or 0.0), 3),
                "js": round(float(bf.get("modal_js") or 0.0), 3),
            },
            "le_top3": le_summaries,
            "re_top3": re_summaries,
        })

    packet = {
        "locus_id": locus_id,
        "contig_id": contig_id,
        "seq_len": int(seq_len),
        "n_orfs": len(profiles),
        "orf_bags": orf_blocks,
    }
    return packet, cand_lookup


def decide_escalation_v7_1(
    profiles: list[dict[str, Any]],
    nollm_ver: dict[str, Any],
    cloud_mode: str = "selective",
) -> tuple[bool, list[str]]:
    """
    判定当前位点是否进入云端反事实仲裁：
    - cloud_mode == 'all': 对所有位点运行全量仲裁（测算性能上限）；
    - cloud_mode == 'selective': 高熵/JS 冲突、多拷贝 ORF (>1)、NoLLM 未过校验，或蛋白(ESM-2)与 RNA 侧翼拓扑直接冲突时升级。
    """
    if cloud_mode == "all":
        return True, ["CLOUD_MODE_ALL"]

    reasons: list[str] = []
    if not nollm_ver.get("passed"):
        codes = nollm_ver.get("error_codes") or []
        reasons.append(f"NOLLM_VERIFIER_FAILED({','.join(codes)})")
    if len(profiles) > 1:
        reasons.append(f"MULTI_COPY_ORF(n={len(profiles)})")
    for p in profiles:
        bf = p.get("bayesian_fusion") or {}
        if bf.get("escalate_to_cloud"):
            r_tags = ",".join(str(x) for x in (bf.get("escalation_reasons") or []))
            reasons.append(f"ORF{p['orf_idx']}:{r_tags}")

        # 补充蛋白与 RNA 侧翼拓扑直接冲突检测：防止低置信 2-mm IR 掩盖 ESM-2 vs CNN2D 分歧
        s1 = p.get("step1") or {}
        if s1.get("top_hmm_hits") and p.get("le_candidates") and p.get("re_candidates"):
            esm = s1.get("esm2_probs") or {}
            p110, p1111 = float(esm.get("IS110", 0.0)), float(esm.get("IS1111", 0.0))
            if max(p110, p1111) >= 0.50:
                esm_side = "LE" if p110 >= p1111 else "RE"
                opp_side = "RE" if esm_side == "LE" else "LE"
                m0 = (p["le_candidates"] if esm_side == "LE" else p["re_candidates"])[0]
                o0 = (p["re_candidates"] if esm_side == "LE" else p["le_candidates"])[0]
                m_sub_k = "IS110_FOLD" if esm_side == "LE" else "IS1111_FOLD"
                o_sub_k = "IS1111_FOLD" if esm_side == "LE" else "IS110_FOLD"
                m_cp = m0.get("cnn2d_probs") or {}
                o_cp = o0.get("cnn2d_probs") or {}
                m_fake = float(m_cp.get("FAKE_HAIRPIN", 1.0))
                o_fake = float(o_cp.get("FAKE_HAIRPIN", 1.0))
                m_sub = float(m_cp.get(m_sub_k, 0.0))
                o_sub = float(o_cp.get(o_sub_k, 0.0))
                if bool(o0.get("bridge_fold_valid")) and (
                    (o_sub > m_sub + 0.20 and o_fake <= 0.30)
                    or (float(o0.get("beam_score", 0.0)) > float(m0.get("beam_score", 0.0)) + 0.15 and o_fake + 0.02 < m_fake)
                ):
                    reasons.append(f"ORF{p['orf_idx']}:FLANK_TOPOLOGY_VS_ESM_CONFLICT({opp_side}_beats_{esm_side})")
    return len(reasons) > 0, reasons


def check_counterfactual_esm2_guardrail(
    prof: dict[str, Any],
    parsed: dict[str, Any] | None,
) -> tuple[bool, str | None]:
    """
    执行 ESM-2 >= 0.85 反事实改判硬护栏：
    若 ESM-2 对某一阳性亚型 S 置信度 >= 0.85，而模型试图翻判对侧 S_opp，
    则必须满足：
      ① 主推侧最佳窗 FAKE_HAIRPIN > 0.55 或 bridge_fold_valid == False；或
      ② 对侧呈现物理拓扑反转（对侧 fold valid & FAKE<=0.30 & 主侧本亚型折叠极弱 c2d_sub<0.25 或比对侧明显劣质，且 Step2 未用 high/medium/0-1mm IR 锁定主侧）。
    """
    if not isinstance(parsed, dict) or not parsed.get("is_valid_is"):
        return True, None
    pred_route = str(parsed.get("assigned_route", ""))
    if pred_route not in ("IS110", "IS1111"):
        return True, None

    esm = prof["step1"].get("esm2_probs") or {}
    p110 = float(esm.get("IS110", 0.0))
    p1111 = float(esm.get("IS1111", 0.0))
    if p110 >= 0.85 and p110 > p1111:
        esm_route = "IS110"
        esm_conf = p110
    elif p1111 >= 0.85 and p1111 > p110:
        esm_route = "IS1111"
        esm_conf = p1111
    else:
        return True, None

    if pred_route == esm_route:
        return True, None

    main_bag = prof.get("le_candidates" if esm_route == "IS110" else "re_candidates") or []
    opp_bag = prof.get("re_candidates" if esm_route == "IS110" else "le_candidates") or []
    if not main_bag:
        return True, None

    m0 = main_bag[0]
    m_cp = m0.get("cnn2d_probs") or {}
    m_fake = float(m_cp.get("FAKE_HAIRPIN", 1.0))
    m_valid = bool(m0.get("bridge_fold_valid"))
    m_sub = float(m_cp.get("IS110_FOLD" if esm_route == "IS110" else "IS1111_FOLD", 0.0))

    s2_conf = str((prof.get("step2") or {}).get("confidence", ""))
    ir_sub = (prof.get("step2") or {}).get("subterminal_ir") or {}
    s2_locked_main = (
        (esm_route == "IS1111" and ir_sub.get("found") and int(ir_sub.get("mismatches", 2)) <= 1)
        or (s2_conf in ("high", "medium") and (
            (esm_route == "IS110" and ((prof["step2"].get("le_len") or 0) > (prof["step2"].get("re_len") or 0) + 50))
            or (esm_route == "IS1111" and ((prof["step2"].get("re_len") or 0) > (prof["step2"].get("le_len") or 0) + 50))
        ))
    )

    cond1 = (m_fake > 0.55) or (not m_valid)
    cond2 = False
    if opp_bag:
        o0 = opp_bag[0]
        o_cp = o0.get("cnn2d_probs") or {}
        o_fake = float(o_cp.get("FAKE_HAIRPIN", 1.0))
        o_valid = bool(o0.get("bridge_fold_valid"))
        o_sub = float(o_cp.get("IS1111_FOLD" if esm_route == "IS110" else "IS110_FOLD", 0.0))
        strong_topo_flip = o_fake <= 0.30 and (m_fake - o_fake) >= 0.25
        # 若主侧本亚型专属折叠极弱 (<0.15) 且对侧呈现压倒性高纯度对应亚型折叠 (>=0.75, fake<=0.10)，同时无 DNA 锚定主侧
        subtype_fold_collapse = (m_sub < 0.15) and o_valid and (o_sub >= 0.75) and (o_fake <= 0.10) and not (
            esm_route == "IS1111" and ((prof.get("step2") or {}).get("re_len") or 0) >= 220 and s2_conf == "subterminal_ir_cond_2mm"
        )
        if o_valid and (strong_topo_flip or subtype_fold_collapse) and not s2_locked_main:
            cond2 = True

    if cond1 or cond2:
        return True, None

    return False, (
        f"ERR_ESM2_COUNTERFACTUAL_GUARDRAIL: 当前 ORF 的 ESM-2={esm_conf:.3f} 强支持 {esm_route}，"
        f"主推侧最佳窗 fold_valid={m_valid}, c2d_fake={m_fake:.3f}, c2d_sub={m_sub:.3f} 未发生折叠崩塌，且对侧不构成压倒性反转，"
        f"禁止盲目改判为 {pred_route}。请核实主推侧候选窗或检查其他 ORF 拷贝（如有）。"
    )


def check_route_side_consistency(
    prof: dict[str, Any],
    parsed: dict[str, Any] | None,
) -> tuple[bool, str | None]:
    """核验 IS110->LE、IS1111->RE 极性一致性（仅实测 empty_site 显式反转侧翼时放行对侧）。"""
    if not isinstance(parsed, dict) or not parsed.get("is_valid_is"):
        return True, None
    route = str(parsed.get("assigned_route") or "")
    side = str(parsed.get("ncr_side") or "")
    if route not in ("IS110", "IS1111") or side not in ("LE", "RE"):
        return True, None
    expected_side = "LE" if route == "IS110" else "RE"
    if side == expected_side:
        return True, None

    s2 = prof.get("step2") or {}
    empty_hits = int(s2.get("empty_site_hits", 0) or 0)
    le_l = s2.get("le_len") or 0
    re_l = s2.get("re_len") or 0
    inverted_by_empty = empty_hits > 0 and (
        (route == "IS110" and re_l > le_l + 80)
        or (route == "IS1111" and le_l > re_l + 80)
    )
    if inverted_by_empty:
        return True, None
    return False, (
        f"ERR_ROUTE_SIDE_MISMATCH: 无空位反转证据时 {route} 必须对应 {expected_side} 侧，"
        f"禁止将 assigned_route={route} 与 ncr_side={side}（{parsed.get('selected_cand_id')}）混配。"
    )


def materialize_counterfactual_action(
    seq: str,
    contig_id: str,
    input_fasta: str,
    profiles: list[dict[str, Any]],
    cand_lookup: dict[str, tuple[int, dict[str, Any]]],
    parsed: dict[str, Any] | None,
    raw_output: str,
    cnn2d: Any,
    device: str,
) -> tuple[int, dict[str, Any], dict[str, Any], str]:
    """
    将模型输出中的动作（select_candidate / trim_unpaired_tail / reject_negative）映射为真实候选与 verifier 状态，
    并执行 v7.0 verify_online 校验及 ESM-2 高置信反事实护栏检查。
    """
    prof0 = profiles[0]
    if not isinstance(parsed, dict):
        state = {
            "input_fasta": input_fasta,
            "contig_seqs": {contig_id: seq},
            "step1_protein": prof0["step1"],
            "step2_dna_boundary": prof0["step2"],
            "step3_rna_boundary": {"status": "not_applicable_negative"},
        }
        ver = verify_online(state, raw_output)
        pvs_item = {
            "bayesian_fusion": prof0["bayesian_fusion"],
            "step1": prof0["step1"],
            "step2": prof0["step2"],
            "le_candidates": prof0["le_candidates"],
            "re_candidates": prof0["re_candidates"],
        }
        return 0, pvs_item, ver, raw_output

    action = str(parsed.get("action") or "").strip()
    sel_id = parsed.get("selected_cand_id")

    # 若模型选择了合法候选 ID，锁定对应 ORF 与候选窗（支持后续 trim_unpaired_tail 合法裁剪）
    chosen_orf_idx = int(parsed.get("orf_idx", 0) or 0)
    chosen_orf_idx = max(0, min(len(profiles) - 1, chosen_orf_idx))
    chosen_cand: dict[str, Any] | None = None

    if isinstance(sel_id, str) and sel_id in cand_lookup:
        chosen_orf_idx, chosen_cand = cand_lookup[sel_id]

    prof = profiles[chosen_orf_idx]
    step3_cand: dict[str, Any] | None = None
    canonical_ans = dict(parsed)
    custom_guardrail_err: str | None = None

    if (not parsed.get("is_valid_is")) or action == "reject_negative" or parsed.get("assigned_route") == "NEGATIVE":
        step3_cand = {"status": "not_applicable_negative"}
    else:
        side = str(parsed.get("ncr_side") or (chosen_cand.get("ncr_side") if chosen_cand else ("RE" if parsed.get("assigned_route") == "IS1111" else "LE")))
        bag = prof["le_candidates"] if side == "LE" else prof["re_candidates"]
        if chosen_cand is None and bag:
            ps, pe = parsed.get("rna_start"), parsed.get("rna_end")
            if isinstance(ps, int) and isinstance(pe, int):
                chosen_cand = next((c for c in bag if int(c["rna_start"]) == ps and int(c["rna_end"]) == pe), None)
            if chosen_cand is None:
                chosen_cand = bag[0]

        if chosen_cand is not None:
            t5 = max(0, int(parsed.get("trim_5p") or 0))
            t3 = max(0, int(parsed.get("trim_3p") or 0))
            if action == "trim_unpaired_tail" and (t5 > 0 or t3 > 0):
                s2_conf_m = str((prof.get("step2") or {}).get("confidence", "") or "")
                if is_dna_anchor_source(chosen_cand.get("source", ""), side, s2_conf_m) and chosen_cand.get("bridge_fold_valid"):
                    custom_guardrail_err = (
                        "ERR_TRIM_DNA_ANCHOR: 所选候选窗已由高可信空位或亚末端 IR DNA 物理边界精准锚定，"
                        "单链末端为功能导引区，严禁执行 trim_unpaired_tail 裁剪。"
                    )
                    step3_cand = chosen_cand
                else:
                    base_s, base_e = int(chosen_cand["rna_start"]), int(chosen_cand["rna_end"])
                    strand = str(chosen_cand["strand"])
                    if strand == "+":
                        new_s, new_e = base_s + t5, base_e - t3
                    else:
                        # 负链 RNA 的 5' 端位于基因组大坐标侧（rna_end），3' 端位于小坐标侧（rna_start）
                        new_s, new_e = base_s + t3, base_e - t5

                    orf = prof["orf"]
                    orf_s, orf_e = int(orf["start"]), int(orf["end"])
                    use_left = (strand == "+" and side == "LE") or (strand == "-" and side == "RE")
                    bound_lo, bound_hi = (0, orf_s) if use_left else (orf_e, len(seq))
                    if not (bound_lo <= new_s < new_e <= bound_hi) or not (100 <= (new_e - new_s) <= 450):
                        custom_guardrail_err = (
                            f"ERR_ILLEGAL_TRIM: trim_unpaired_tail(trim_5p={t5}, trim_3p={t3}) 产生 [{new_s}, {new_e})，"
                            f"越界或超出长度合法范围 [100, 450] nt。"
                        )
                        step3_cand = chosen_cand
                    else:
                        trimmed_batch = evaluate_windows_batch(
                            seq=seq, contig_id=contig_id, orf_s=orf_s, orf_e=orf_e, strand=strand,
                            side=side, coords=[(new_s, new_e, f"trim_unpaired_tail({t5},{t3})", None)],
                            cnn2d=cnn2d, device=device,
                        )
                        step3_cand = trimmed_batch[0]
                        canonical_ans.update({
                            "contig_id": contig_id,
                            "strand": strand,
                            "ncr_side": side,
                            "rna_start": int(step3_cand["rna_start"]),
                            "rna_end": int(step3_cand["rna_end"]),
                            "rna_len": int(step3_cand["rna_len"]),
                        })
            else:
                step3_cand = chosen_cand
                if action == "select_candidate":
                    # 以选中袋坐标对齐字段，防止转录手滑
                    canonical_ans.update({
                        "contig_id": chosen_cand["contig_id"],
                        "strand": chosen_cand["strand"],
                        "ncr_side": chosen_cand["ncr_side"],
                        "rna_start": int(chosen_cand["rna_start"]),
                        "rna_end": int(chosen_cand["rna_end"]),
                        "rna_len": int(chosen_cand["rna_len"]),
                    })

        # 亚型-极性一致性 + 反事实 ESM-2 护栏检查
        ok_side, side_msg = check_route_side_consistency(prof, canonical_ans)
        if not ok_side:
            custom_guardrail_err = side_msg
        else:
            ok_guard, guard_msg = check_counterfactual_esm2_guardrail(prof, canonical_ans)
            if not ok_guard:
                custom_guardrail_err = guard_msg

    # 确保传递给 verify_online 的 payload 包含标准字段
    json_for_verify = json.dumps(canonical_ans, ensure_ascii=False)
    state = {
        "input_fasta": input_fasta,
        "contig_seqs": {contig_id: seq},
        "step1_protein": prof["step1"],
        "step2_dna_boundary": prof["step2"],
        "step3_rna_boundary": step3_cand or {"status": "not_applicable_negative"},
    }
    ver = verify_online(state, json_for_verify)
    if custom_guardrail_err:
        ver = dict(ver)
        ver["passed"] = False
        err_tag = custom_guardrail_err.split(":", 1)[0]
        ver["error_codes"] = list(ver.get("error_codes") or []) + [err_tag]
        ver["repair_hints"] = list(ver.get("repair_hints") or []) + [custom_guardrail_err]
        ver["reward"] = min(float(ver.get("reward", 0.0)), -1.0)

    le_pool = list(prof["le_candidates"])
    re_pool = list(prof["re_candidates"])
    if isinstance(step3_cand, dict) and step3_cand.get("rna_start") is not None:
        if step3_cand.get("ncr_side") == "LE" and step3_cand not in le_pool:
            le_pool = [step3_cand] + le_pool
        elif step3_cand.get("ncr_side") == "RE" and step3_cand not in re_pool:
            re_pool = [step3_cand] + re_pool

    pvs_item = {
        "bayesian_fusion": prof["bayesian_fusion"],
        "step1": prof["step1"],
        "step2": prof["step2"],
        "le_candidates": le_pool,
        "re_candidates": re_pool,
    }
    return chosen_orf_idx, pvs_item, ver, raw_output


def build_counterfactual_user_msg(packet: dict[str, Any]) -> str:
    """构建标准化的全袋反事实推理用户提示词（供云端仲裁、Phase B 蒸馏与本地 7B 评测共用）。"""
    return (
        "请对以下位点的全部候选 ORF（含 LE Top-3 与 RE Top-3 完整物理折叠袋，无长原始序列）"
        "分别评估 H1(IS110-LE)、H2(IS1111-RE) 与 H0(NEGATIVE) 假设并做出反事实裁决：\n"
        + json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
    )


def run_counterfactual_single_trajectory(
    client: Any,
    locus_id: str,
    contig_id: str,
    seq: str,
    input_fasta: str,
    profiles: list[dict[str, Any]],
    cnn2d: Any,
    device: str,
    temperature: float = 0.2,
    max_repair_retries: int = 1,
    system_prompt: str = V7_1_CF_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """执行单条全袋双侧反事实云端推理（含护栏/校验失败自修复）。"""
    packet, cand_lookup = build_counterfactual_packet(locus_id, contig_id, len(seq), profiles)
    user_msg = build_counterfactual_user_msg(packet)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]

    api_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_sec": 0.0}
    last_result: tuple[int, dict[str, Any], dict[str, Any], str] | None = None

    for att in range(1 + max_repair_retries):
        meta = client.chat_with_meta(messages, temperature=temperature if att == 0 else 0.0, max_tokens=1400)
        api_usage["calls"] += 1
        api_usage["prompt_tokens"] += int(meta.get("prompt_tokens", 0) or 0)
        api_usage["completion_tokens"] += int(meta.get("completion_tokens", 0) or 0)
        api_usage["latency_sec"] += float(meta.get("latency_sec", 0.0) or 0.0)
        raw_txt = meta["text"]
        messages.append({"role": "assistant", "content": raw_txt})

        parsed = extract_strict_json(raw_txt)
        o_idx, pvs_item, ver, _ = materialize_counterfactual_action(
            seq=seq, contig_id=contig_id, input_fasta=input_fasta,
            profiles=profiles, cand_lookup=cand_lookup, parsed=parsed,
            raw_output=raw_txt, cnn2d=cnn2d, device=device,
        )
        last_result = (o_idx, pvs_item, ver, raw_txt)
        if ver.get("passed"):
            break

        messages.append({
            "role": "user",
            "content": (
                f"[VERIFIER_OR_GUARDRAIL_FAILED] error_codes={ver.get('error_codes')} "
                f"hints={ver.get('repair_hints')}。\n请严格遵守 ESM-2 护栏与候选袋边界范围，"
                "重新输出包含 H1/H2/H0 评估与唯一合法 ```json``` 的修正裁决。"
            ),
        })

    assert last_result is not None
    o_idx, pvs_item, ver, raw_txt = last_result
    return {
        "orf_idx_used": o_idx,
        "pvs_item": pvs_item,
        "verification": ver,
        "raw_output": raw_txt,
        "api_usage": api_usage,
        "messages": messages,
    }


def run_v7_1_locus(
    locus_id: str,
    contig_id: str,
    seq: str,
    input_fasta: str,
    profiles: list[dict[str, Any]],
    cnn2d: Any,
    device: str,
    client: Any | None = None,
    cloud_mode: str = "selective",
    n_bon: int = 3,
) -> dict[str, Any]:
    """
    v7.1 统一单基因座裁决入口（支持 NoLLM / Selective-CF-BoN3 / Full-CF-BoN3）：
    1) 先跑零 API 多拷贝 + 束搜索最优候选 `select_best_nollm_v7_1_locus` 并验证；
    2) 按 `cloud_mode` 决策是否触发云端全袋反事实 `PVS-BoN-3` 仲裁；
    3) 对所有有效云端 rollout 用去偏 `balanced PVS` + 多数投票自洽择优，返回完整可审计轨迹。
    """
    nollm_orf_idx, nollm_ans, nollm_cand = select_best_nollm_v7_1_locus(profiles, contig_id)
    prof_nl = profiles[nollm_orf_idx]
    nollm_raw = json.dumps(nollm_ans, ensure_ascii=False)
    nollm_state = {
        "input_fasta": input_fasta,
        "contig_seqs": {contig_id: seq},
        "step1_protein": prof_nl["step1"],
        "step2_dna_boundary": prof_nl["step2"],
        "step3_rna_boundary": nollm_cand if nollm_cand is not None else {"status": "not_applicable_negative"},
    }
    nollm_ver = verify_online(nollm_state, nollm_raw)
    nollm_pvs_item = {
        "bayesian_fusion": prof_nl["bayesian_fusion"],
        "step1": prof_nl["step1"],
        "step2": prof_nl["step2"],
        "le_candidates": prof_nl["le_candidates"],
        "re_candidates": prof_nl["re_candidates"],
    }
    nollm_pvs = compute_pvs(nollm_pvs_item, nollm_ver, nollm_raw, vote_frac=1.0, balanced_neg_scale=True)

    escalated, esc_reasons = decide_escalation_v7_1(profiles, nollm_ver, cloud_mode=cloud_mode)

    if client is None or not escalated:
        wetlab = annotate_mechanistic_wetlab_design(
            seq, prof_nl["orf"],
            nollm_cand if (nollm_ver.get("parsed") or {}).get("is_valid_is") else None,
        )
        return {
            "locus_id": locus_id,
            "brain_used": "no_llm",
            "cloud_escalated": False,
            "escalation_reasons": esc_reasons,
            "n_orfs_scanned": len(profiles),
            "n_rollouts": 0,
            "orf_idx_used": nollm_orf_idx,
            "pvs_balanced": nollm_pvs,
            "final_verification": nollm_ver,
            "final_raw_output": nollm_raw,
            "attempts": [{"verification": nollm_ver, "raw_output": nollm_raw}],
            "wetlab_design": wetlab,
            "api_usage": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_sec": 0.0},
        }

    # 云端全袋双侧反事实 PVS-BoN-K (默认 K=3)
    temps = [0.15, 0.40, 0.65]
    rollouts: list[dict[str, Any]] = []
    for k_i in range(max(1, n_bon)):
        tr = run_counterfactual_single_trajectory(
            client=client, locus_id=locus_id, contig_id=contig_id, seq=seq,
            input_fasta=input_fasta, profiles=profiles, cnn2d=cnn2d, device=device,
            temperature=temps[min(k_i, len(temps) - 1)], max_repair_retries=1,
        )
        rollouts.append(tr)

    # 先统计通过校验的投票分布以计算去偏 vote_frac
    votes: Counter[tuple[Any, Any]] = Counter()
    for tr in rollouts:
        v = tr["verification"]
        p = v.get("parsed")
        if v.get("passed") and isinstance(p, dict):
            votes[(p.get("assigned_route"), p.get("ncr_side"))] += 1
    tot_valid = max(sum(votes.values()), 1)

    for tr in rollouts:
        v = tr["verification"]
        p = v.get("parsed")
        vf = (votes[(p.get("assigned_route"), p.get("ncr_side"))] / tot_valid) if (v.get("passed") and isinstance(p, dict)) else 0.0
        base_pvs = compute_pvs(
            tr["pvs_item"], v, tr["raw_output"], vote_frac=vf, balanced_neg_scale=True,
        )
        # DNA 物理锚点补偿：空位全侧授予 +0.85；亚末端 IR 仅锁定 RE 侧（0-1mm=+0.85, 2mm=+0.45），严禁外溢到 LE
        dna_pvs_bonus = 0.0
        if v.get("passed") and isinstance(p, dict) and p.get("is_valid_is"):
            ps, pe, pside = p.get("rna_start"), p.get("rna_end"), str(p.get("ncr_side") or "")
            pool = tr["pvs_item"].get("le_candidates" if pside == "LE" else "re_candidates") or []
            matched = next((c for c in pool if c.get("rna_start") == ps and c.get("rna_end") == pe), None)
            if matched and matched.get("bridge_fold_valid"):
                msrc = str(matched.get("source", ""))
                if "minimap2" in msrc or ("high_conf" in msrc and "subterminal_ir" not in msrc):
                    dna_pvs_bonus = 0.85
                elif pside == "RE" and any(tag in msrc for tag in ("subterminal_ir_high_conf", "subterminal_ir_mm0", "subterminal_ir_mm1")):
                    dna_pvs_bonus = 0.85
                elif pside == "RE" and any(tag in msrc for tag in ("subterminal_ir_mm2", "cond_2mm")):
                    dna_pvs_bonus = 0.45
        tr["pvs_balanced"] = round(base_pvs + dna_pvs_bonus, 6)

    best_tr = max(
        rollouts,
        key=lambda r: (1 if r["verification"].get("passed") else 0, float(r.get("pvs_balanced", -99.0))),
    )

    # 若全部云端 rollout 都未能通过物理校验，安全回退到已过校验的 NoLLM（或保留最优错误信息）
    if not best_tr["verification"].get("passed") and nollm_ver.get("passed"):
        fin_ver = nollm_ver
        fin_raw = nollm_raw
        fin_orf = nollm_orf_idx
        fin_pvs = nollm_pvs
        fin_cand = nollm_cand
    else:
        fin_ver = best_tr["verification"]
        fin_raw = best_tr["raw_output"]
        fin_orf = best_tr["orf_idx_used"]
        fin_pvs = best_tr["pvs_balanced"]
        fp = fin_ver.get("parsed") or {}
        if not fp.get("is_valid_is"):
            fin_cand = None
        else:
            side_cands = profiles[fin_orf]["le_candidates"] + profiles[fin_orf]["re_candidates"]
            fin_cand = next(
                (c for c in side_cands if c.get("rna_start") == fp.get("rna_start") and c.get("rna_end") == fp.get("rna_end")),
                None,
            )
            if fin_cand is None:
                fallback_pool = best_tr["pvs_item"].get("le_candidates" if fp.get("ncr_side") == "LE" else "re_candidates") or []
                fin_cand = fallback_pool[0] if fallback_pool else None

    wetlab = annotate_mechanistic_wetlab_design(
        seq, profiles[fin_orf]["orf"],
        fin_cand if (fin_ver.get("parsed") or {}).get("is_valid_is") else None,
    )
    return {
        "locus_id": locus_id,
        "brain_used": "cloud_escalated",
        "strategy": "cloud_counterfactual_bon3",
        "cloud_escalated": True,
        "escalation_reasons": esc_reasons,
        "n_orfs_scanned": len(profiles),
        "n_rollouts": len(rollouts),
        "orf_idx_used": fin_orf,
        "pvs_balanced": fin_pvs,
        "final_verification": fin_ver,
        "final_raw_output": fin_raw,
        "attempts": [{"verification": fin_ver, "raw_output": fin_raw}],
        "best_messages": best_tr["messages"],
        "wetlab_design": wetlab,
        "api_usage": {
            "calls": sum(r["api_usage"]["calls"] for r in rollouts),
            "prompt_tokens": sum(r["api_usage"]["prompt_tokens"] for r in rollouts),
            "completion_tokens": sum(r["api_usage"]["completion_tokens"] for r in rollouts),
            "latency_sec": round(sum(r["api_usage"]["latency_sec"] for r in rollouts), 2),
        },
    }
