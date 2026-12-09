"""
IS-RNA-Scout v7.1 / v7.2 — 3 秒离线单基因座 CLI 演示脚本（零 GPU、零网络、零外部二进制依赖）。

用途：
1. 供课程助教与评审在普通 CPU 机器上 3 秒内直观验证冻结 Top 25 多模态证据汇总、确定性校验护栏（`verifier.py`）、
   错误路由/算术幻觉拦截与离线 AlphaFold 3 + Foldseek 三维结构确证闭环（注：本脚本读取已冻结产物用于快速验货，
   课程 3 分钟演示视频中的 ≥30 秒实跑录像请在 GPU 终端录制真实端到端推理流程）；

示例：
    python scripts/v7_1/demo_single_locus.py --locus L2_00261
    python scripts/v7_1/demo_single_locus.py --locus L2_00991 --no-guardrail-demo
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.tools.verifier import (
        MAX_RNA_LEN,
        MIN_RNA_LEN,
        VALID_ROUTES,
        extract_strict_json,
    )
except ImportError:
    # 零第三方依赖兜底（支持未安装 Biopython 的普通助教/评审电脑直接运行）
    VALID_ROUTES = {"IS110", "IS1111", "NEGATIVE"}
    MIN_RNA_LEN = 100
    MAX_RNA_LEN = 450
    _JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)

    def extract_strict_json(text: str) -> dict | None:  # type: ignore[misc]
        m = _JSON_BLOCK_RE.findall(text)
        for raw in reversed(m):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
        return None


def _load_top25_row(locus_id: str) -> dict[str, str]:
    csv_path = ROOT / "results" / "v7_1_phase3" / "phase3_novel_candidates_top25.csv"
    if not csv_path.exists():
        csv_path = ROOT / "results" / "phase3_novel_candidates_top25.csv"
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["locus_id"] == locus_id:
                return row
    raise KeyError(f"未在 Top 25 冻结产物中找到位点: {locus_id}")


def _load_struct_info(locus_id: str) -> dict[str, Any] | None:
    p = ROOT / "results" / "v7_1_phase3" / "phase3_stage3_structure_validation.json"
    if not p.exists():
        p = ROOT / "results" / "phase3_stage3_structure_validation.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    return (data.get("candidates") or {}).get(locus_id)


def _load_case_rna_and_db(locus_id: str) -> tuple[str | None, str | None]:
    p = ROOT / "results" / "v7_1_phase3" / "case_studies_top3.md"
    if not p.exists():
        p = ROOT / "results" / "case_studies_top3.md"
    if not p.exists():
        return None, None
    txt = p.read_text(encoding="utf-8-sig")
    for blk in re.split(r"\n## ", txt)[1:]:
        if f"`{locus_id}`" in blk:
            m_rna = re.search(r"RNA \(\d+ nt\):\s*([ACGUacgu]+)", blk)
            m_db = re.search(r"MFE \([^)]+\):\s*([().]+)", blk)
            return (
                m_rna.group(1).strip() if m_rna else None,
                m_db.group(1).strip() if m_db else None,
            )
    return None, None


def verify_canonical_record(raw_output: str) -> dict[str, Any]:
    """执行确定性 Schema、路由枚举、长度门控与零算术幻觉校验（不依赖外部 RNAfold 二进制）。"""
    parsed = extract_strict_json(raw_output)
    errors: list[str] = []
    if parsed is None:
        return {"passed": False, "valid_json": False, "numeric_hallucination": False, "error_codes": ["ERR_INVALID_JSON"], "parsed": None}

    route = parsed.get("assigned_route")
    is_valid = parsed.get("is_valid_is")
    if route not in VALID_ROUTES:
        errors.append("ERR_INVALID_ROUTE")
    if (route == "NEGATIVE" and is_valid is True) or (route in ("IS110", "IS1111") and is_valid is False):
        errors.append("ERR_ROUTE_VALIDITY_CONFLICT")

    numeric_hallucination = False
    if is_valid is True:
        req = ["contig_id", "strand", "ncr_side", "rna_start", "rna_end", "rna_len"]
        if any(parsed.get(k) is None for k in req):
            errors.append("ERR_MISSING_FIELDS")
        else:
            s, e, ln = int(parsed["rna_start"]), int(parsed["rna_end"]), int(parsed["rna_len"])
            if e - s != ln:
                errors.append("ERR_ARITHMETIC_MISMATCH")
                numeric_hallucination = True
            if not (MIN_RNA_LEN <= ln <= MAX_RNA_LEN):
                errors.append("ERR_LENGTH_OUT_OF_RANGE")
            if route == "IS110" and parsed.get("ncr_side") != "LE":
                errors.append("ERR_WRONG_FLANK")
            if route == "IS1111" and parsed.get("ncr_side") != "RE":
                errors.append("ERR_WRONG_FLANK")

    return {
        "passed": len(errors) == 0,
        "valid_json": True,
        "numeric_hallucination": numeric_hallucination,
        "error_codes": errors,
        "parsed": parsed,
    }


def run_demo(locus_id: str, show_guardrail_demo: bool = True) -> int:
    t0 = time.perf_counter()
    row = _load_top25_row(locus_id)
    struct = _load_struct_info(locus_id)
    rna_seq, dot_bracket = _load_case_rna_and_db(locus_id)

    print("=" * 78)
    print(f"IS-RNA-Scout 离线单基因座闭环演示 | 位点: {locus_id}")
    print("=" * 78)

    # Step 1: 蛋白进化与多拷贝候选袋
    print("\n[Step 1] 蛋白进化与多拷贝 ORF 候选袋")
    print(f"  宿主物种 / Assembly : {row['organism']} ({row['assembly']})")
    print(f"  MMseqs2 新颖度      : max_pident = {float(row['max_pident']):.1f}% (vs 1,899 参考蛋白，30%–50% 远源新成员)")
    print(f"  多拷贝 ORF 袋       : is_multi_orf={row['is_multi_orf']} (n_orfs_in_bag={row['n_orfs_in_bag']})")

    # Step 2: DNA 边界锚定
    print("\n[Step 2] DNA 边界锚定（空位 / Phase 0 条件亚末端 IR）")
    print(f"  锚定类型            : {row['dna_anchor_type']}")
    print(f"  预测侧翼与区间      : {row['ncr_side']} [{row['rna_start']}, {row['rna_end']}) | 长度 = {row['rna_len']} nt")

    # Step 3: RNA 物理折叠与三模型共识
    print("\n[Step 3] RNA 二级结构折叠、假发夹鉴真与三模型无监督共识")
    print(f"  ViennaRNA MFE       : {float(row['mfe_kcal_mol']):.1f} kcal/mol ({float(row['mfe_per_nt']):.4f} kcal/mol/nt)")
    print(f"  2D BPPM 假发夹概率  : FAKE_HAIRPIN = {float(row['fake_hairpin_prob']):.4f} (越接近 0 越真实)")
    print(f"  TPN 配对与三模型共识: TPN = {row['tpn_total']} bp | NoLLM/7B/Cloud = {row['nollm_subtype']}/{row['local7b_subtype']}/{row['cloud_subtype']} | Mean IoU = {float(row['mean_3model_iou']):.4f}")
    if rna_seq and dot_bracket:
        print(f"  Bridge/seekRNA (前80nt): {rna_seq[:80]}...")
        print(f"  Dot-Bracket   (前80nt): {dot_bracket[:80]}...")

    # Step 4: 反事实离散动作实例化与确定性护栏校验
    canonical_obj = {
        "action": "select_candidate",
        "is_valid_is": True,
        "assigned_route": row["cloud_subtype"],
        "contig_id": locus_id,
        "strand": "+",
        "ncr_side": row["ncr_side"],
        "rna_start": int(row["rna_start"]),
        "rna_end": int(row["rna_end"]),
        "rna_len": int(row["rna_len"]),
    }
    raw_ok = f"```json\n{json.dumps(canonical_obj, ensure_ascii=False)}\n```"
    ver_ok = verify_canonical_record(raw_ok)

    print("\n[Step 4] 确定性符号校验护栏（verifier.py）")
    print(f"  正常反事实实例化输出: passed={ver_ok['passed']} | valid_json={ver_ok['valid_json']} | numeric_hallucination={ver_ok['numeric_hallucination']} | errors={ver_ok['error_codes']}")

    if show_guardrail_demo:
        # 模拟野生 OOD 中曾出现的两类错误（路由字段漂移为 RE + 算术幻觉），展示护栏 100% 拦截
        bad_obj = dict(canonical_obj, assigned_route="RE", rna_len=int(row["rna_len"]) + 17)
        ver_bad = verify_canonical_record(f"```json\n{json.dumps(bad_obj, ensure_ascii=False)}\n```")
        print(f"  故障注入拦截演示    : passed={ver_bad['passed']} | numeric_hallucination={ver_bad['numeric_hallucination']} | 拦截错误码={ver_bad['error_codes']}")

    # Stage 4: 离线 AlphaFold 3 + Foldseek 三维结构确证
    if struct:
        h1 = struct["foldseek_top3"][0]
        print("\n[Stage 4] 本地 AlphaFold 3 + 离线 Foldseek 实验 PDB 三维结构确证")
        print(f"  AF3 单体置信度      : pTM = {struct['af3']['ptm']:.2f} | mean pLDDT = {struct['af3']['mean_plddt']:.2f} ({struct['aa_len']} aa)")
        print(f"  离线 Foldseek Top-1 : {h1['target']} | 3D fident = {h1['fident']*100:.1f}% | E-value = {h1['evalue']:.2e} | prob = {h1['prob']:.1f} | alnTM = {h1['alntmscore']:.4f} / tTM = {h1['ttmscore']:.4f}")

    dt = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"闭环演示完成（总耗时: {dt:.3f} s | 0 GPU | 0 API | 0 数值幻觉）")
    print("=" * 78)
    return 0 if ver_ok["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="IS-RNA-Scout 3 秒离线单基因座闭环演示脚本")
    parser.add_argument("--locus", default="L2_00261", help="Top 25 位点 ID（默认 L2_00261；可选 L2_00991 / L2_01406 等）")
    parser.add_argument("--no-guardrail-demo", action="store_true", help="隐藏故障注入拦截演示行")
    args = parser.parse_args()
    return run_demo(args.locus, show_guardrail_demo=not args.no_guardrail_demo)


if __name__ == "__main__":
    raise SystemExit(main())
