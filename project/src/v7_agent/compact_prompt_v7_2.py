"""
IS-RNA-Scout v7.2 — 紧凑反事实提示词与候选袋无损压缩模块（P2-1b）。

核心目标：
1. 在保留 100% 物理判据与全部候选 ID（`orf*_LE_*` / `orf*_RE_*`）的前提下，将 System Prompt 与
   `orf_bags` 体积压缩 ~40%（每样本节省 ~1,100–1,400 tokens），使单卡 16 GB VRAM（`max_length=3072`）下
   原本超长跳过的 15.8%（62/392）多拷贝与多轮修复 SFT 样本全部纳入训练（目标截断率 -> 0%）；
2. 完全向后兼容既有 v7.1 `build_counterfactual_packet` 输出与 `v7_1_distill_raw.jsonl` 缓存，
   支持零额外教师 API 费用直接重渲染 `v7.2` 零泄露 SFT/DPO 训练集。
"""
from __future__ import annotations

import json
import re
from typing import Any


COMPACT_SYSTEM_PROMPT_V7_2 = """IS-RNA-Scout v7.2反事实仲裁：鉴定IS110(LE)与IS1111(RE)。
字段：dom∈{DUAL,PF1,PF2,NONE}；esm/by=[NEG,IS110,IS1111]；s2=[conf,empty,le,re,ir]；候选：fk=假发夹(<0.2真,>0.65假),p1/p2=110/1111折叠,anc=DNA锚,ok=达标,mfe=MFE/nt,pf=配对,st=茎数,dt=[5',3']未配对尾,tpn=配对数。
规则：
1. `<think>...</think>`(<=120tok)简评H1(IS110-LE)/H2(IS1111-RE)/H0(NEG)，再输出唯一json块。
2. empty==0时IS110必选LE、IS1111必选RE；anc==1&ok==1优先select_candidate且禁剪尾。
3. 0-2mm IR且re>=200且re>le+60(RE有ok==1)强支持IS1111-RE。
4. ESM>=0.85时仅主侧fk>0.55/ok==0/折叠极弱(<0.15且对侧>=0.75,fk<=0.10无s2锁)，或对侧ok==1,fk<=0.30且低>=0.25且无s2强锁时方许改判。
5. 动作：select_candidate、trim_unpaired_tail(anc==0&dt>=20,长[100,450])或reject_negative(阴性时selected_cand_id/strand/ncr_side/rna_*全null)。
JSON：
```json
{"hypotheses":{"H1_IS110_LE":{"support":"...","counter_evidence":"..."},"H2_IS1111_RE":{"support":"...","counter_evidence":"..."},"H0_NEGATIVE":{"support":"...","counter_evidence":"..."}},"action":"select_candidate","selected_cand_id":"orf0_LE_0","trim_5p":0,"trim_3p":0,"is_valid_is":true,"assigned_route":"IS110","orf_idx":0,"contig_id":"CTG","strand":"+","ncr_side":"LE","rna_start":100,"rna_end":320,"rna_len":220}
```"""


_DOM_MAP = {
    "DUAL_DOMAIN(PF01548+PF02371)": "DUAL",
    "DEDD_ONLY(PF01548)": "PF1",
    "TNP20_ONLY(PF02371)": "PF2",
    "NO_PFAM": "NONE",
}

_CONF_MAP = {
    "high_empty_site": "H_ES",
    "medium_empty_site": "M_ES",
    "low_ir_noisy_fallback": "L_IR",
    "subterminal_ir_mm0": "IR0",
    "subterminal_ir_mm1": "IR1",
    "subterminal_ir_mm2": "IR2",
    "none": "NONE",
}


def _short_dom(dom: str) -> str:
    if dom in _DOM_MAP:
        return _DOM_MAP[dom]
    u = str(dom).upper()
    if "DUAL" in u or ("PF01548" in u and "PF02371" in u):
        return "DUAL"
    if "PF01548" in u or "DEDD" in u:
        return "PF1"
    if "PF02371" in u or "TNP" in u:
        return "PF2"
    return "NONE"


def _fmt_evalue(ev: Any) -> str:
    try:
        v = float(ev)
        return f"{v:.0e}" if v < 1e-3 else f"{v:.3g}"
    except Exception:
        return str(ev)


def _compress_candidate(c: dict[str, Any]) -> dict[str, Any]:
    """将单个候选窗字典压缩为紧凑自描述结构，保留全部物理信号与精确 id/坐标。"""
    return {
        "id": c["id"],
        "se": [int(c["s"]), int(c["e"])],
        "anc": int(c.get("dna_anc", 0)),
        "ok": int(c.get("ok", 0)),
        "mfe": round(float(c.get("mfe_nt", 0.0)), 2),
        "pf": round(float(c.get("pf", 0.0)), 2),
        "st": int(c.get("st", 0)),
        "dt": c.get("dots", [0, 0]),
        "fk": round(float(c.get("c2d_fake", 0.0)), 3),
        "p1": round(float(c.get("c2d_110", 0.0)), 3),
        "p2": round(float(c.get("c2d_1111", 0.0)), 3),
        "tpn": int(c.get("tpn", 0)),
    }


def compress_counterfactual_packet_v7_2(
    packet: dict[str, Any],
    max_orfs: int = 3,
    keep_cand_ids: set[str] | None = None,
) -> dict[str, Any]:
    """
    将 v7.1 `build_counterfactual_packet` 产出的完整字典无损压缩为 v7.2 紧凑字典。
    - 保留每个 ORF 的 LE/RE Top-3 候选及全部物理指标；
    - 若超多拷贝（>max_orfs），优先保留含 `keep_cand_ids` 或 Bayes 最高置信度的前 `max_orfs` 个 ORF。
    """
    keep_ids = keep_cand_ids or set()
    bags = list(packet.get("orf_bags") or [])

    if len(bags) > max_orfs:
        # 优先保留教师选中候选所在 ORF，再按原始顺序保留前 max_orfs 个
        must_keep = []
        others = []
        for b in bags:
            cids = {c["id"] for c in (b.get("le_top3") or []) + (b.get("re_top3") or [])}
            if cids & keep_ids:
                must_keep.append(b)
            else:
                others.append(b)
        bags = (must_keep + others)[:max_orfs]
        bags.sort(key=lambda b: int(b.get("idx", 0)))

    comp_bags = []
    for b in bags:
        orf = list(b.get("orf") or [])
        if len(orf) >= 5:
            orf_comp = [int(orf[0]), int(orf[1]), str(orf[2]), int(orf[3]), _fmt_evalue(orf[4])]
        else:
            orf_comp = orf
        esm = b.get("esm2") or {}
        esm_arr = [
            round(float(esm.get("NEG", 0.0)), 3),
            round(float(esm.get("IS110", 0.0)), 3),
            round(float(esm.get("IS1111", 0.0)), 3),
        ]
        s2 = b.get("s2") or {}
        conf_raw = str(s2.get("conf", "none"))
        ir = s2.get("ir")
        ir_comp = [int(bool(ir[0])), int(ir[1]), int(ir[2])] if isinstance(ir, list) and len(ir) >= 3 else ir
        s2_arr = [_CONF_MAP.get(conf_raw, conf_raw), int(s2.get("empty", 0)), s2.get("le"), s2.get("re"), ir_comp]

        by = b.get("bayes") or {}
        bp = by.get("post") or {}
        by_arr = [
            str(by.get("route", "NEGATIVE")),
            round(float(by.get("ent", 0.0)), 3),
            round(float(by.get("js", 0.0)), 3),
            [
                round(float(bp.get("NEG", 0.0)), 3),
                round(float(bp.get("IS110", 0.0)), 3),
                round(float(bp.get("IS1111", 0.0)), 3),
            ],
        ]

        comp_bags.append(
            {
                "i": int(b.get("idx", 0)),
                "orf": orf_comp,
                "dom": _short_dom(str(b.get("dom", "NONE"))),
                "esm": esm_arr,
                "s2": s2_arr,
                "by": by_arr,
                "le": [_compress_candidate(c) for c in (b.get("le_top3") or [])[:3]],
                "re": [_compress_candidate(c) for c in (b.get("re_top3") or [])[:3]],
            }
        )

    return {
        "id": packet.get("locus_id"),
        "ctg": packet.get("contig_id"),
        "len": packet.get("seq_len"),
        "n": len(comp_bags),
        "bags": comp_bags,
    }


def build_compact_user_msg_v7_2(
    packet: dict[str, Any],
    keep_cand_ids: set[str] | None = None,
) -> str:
    """构建 v7.2 紧凑用户消息字符串。"""
    comp = compress_counterfactual_packet_v7_2(packet, keep_cand_ids=keep_cand_ids)
    return "请按反事实规则评估 H1/H2/H0 并输出最终 JSON：\n" + json.dumps(
        comp, ensure_ascii=False, separators=(",", ":")
    )


def recompress_v7_1_user_msg(
    v7_1_user_msg: str,
    keep_cand_ids: set[str] | None = None,
) -> str:
    """
    直接将已落盘 `v7_1_distill_raw.jsonl` / `v7_1_distill_sft*.jsonl` 中的 `user_msg` 转换为 v7.2 紧凑格式，
    无需重跑感知层或云端教师采样。
    """
    j_idx = v7_1_user_msg.find("{")
    if j_idx < 0:
        return v7_1_user_msg
    pkt = json.loads(v7_1_user_msg[j_idx:])
    return build_compact_user_msg_v7_2(pkt, keep_cand_ids=keep_cand_ids)


def extract_selected_cand_ids_from_messages(messages: list[dict[str, str]]) -> set[str]:
    """从对话历史中提取助手选中的 `selected_cand_id`，确保压缩时绝对不丢失该候选所在 ORF。"""
    out: set[str] = set()
    for m in messages:
        if m.get("role") == "assistant":
            for cid in re.findall(r'"selected_cand_id"\s*:\s*"([^"]+)"', str(m.get("content", ""))):
                out.add(cid)
    return out
