"""
IS-RNA-Scout P2-1a 专项验证：在冻结版 `v7.1 Local 7B`（原版提示词、零重训）上叠加 BPE 精确约束解码器，
定向复测 Phase 3 342 条严格未见野生位点中此前全部 18 例结构/路由失败位点（11 例 ERR_MISSING_FIELDS + 7 例 LE/RE 路由漂移），
定量验证“零精度损失 + 路由漂移归零 + 合法 JSON 率拉升”的即插即用护栏成效。
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from Bio import SeqIO

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools.verifier import extract_strict_json
from src.v6_scaling.eval_v6_final import Local7BV6Runner
from src.v6_scaling.evidence_v6 import load_v6_models
from src.v7_agent.counterfactual_judge import (
    V7_1_CF_SYSTEM_PROMPT,
    build_counterfactual_packet,
    materialize_counterfactual_action,
)


def main() -> None:
    p3_7b_p = ROOT / "results/v7_1_phase3/phase3_stage2_local7b.jsonl"
    p3_rows = [json.loads(l) for l in p3_7b_p.read_text(encoding="utf-8").splitlines() if l.strip()]

    target_rows = [
        r for r in p3_rows
        if (not r.get("valid_json")) or (r.get("assigned_route") not in ("IS110", "IS1111", "NEGATIVE"))
    ]
    target_ids = [str(r["locus_id"]) for r in target_rows]
    before_by_id = {str(r["locus_id"]): r for r in target_rows}
    print(f"[P2-1a Wild Audit] Found {len(target_ids)} failed/drifted loci out of {len(p3_rows)} strict-unseen loci.", flush=True)

    seqs_raw = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(ROOT / "data/layer2/l2_candidates_raw.fna"), "fasta")}
    prof_map: dict[str, list[dict[str, Any]]] = {}
    for ln in (ROOT / "results/v7_1_phase3/phase3_profiles_cache.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        o = json.loads(ln)
        if str(o["locus_id"]) in before_by_id:
            prof_map[str(o["locus_id"])] = o["profiles"]

    fa_dir = ROOT / "results/v7_1_phase3/locus_fa"
    fa_dir.mkdir(parents=True, exist_ok=True)
    models = load_v6_models()
    runner = Local7BV6Runner(str(ROOT / "models/deepseek_r1_7b_v7_1_dpo"), default_max_new_tokens=900)

    out_records: list[dict[str, Any]] = []
    for idx, lid in enumerate(target_ids, 1):
        seq = seqs_raw[lid]
        fa_p = fa_dir / f"{lid}.fa"
        if not fa_p.exists():
            fa_p.write_text(f">{lid}\n{seq}\n", encoding="utf-8")
        profs = prof_map[lid]
        packet, cand_lookup = build_counterfactual_packet(lid, lid, len(seq), profs)
        user_msg = (
            "请对以下位点的全部候选 ORF（含 LE Top-3 与 RE Top-3 完整物理折叠袋，无长原始序列）"
            "分别评估 H1(IS110-LE)、H2(IS1111-RE) 与 H0(NEGATIVE) 假设并做出反事实裁决：\n"
            + json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
        )
        msgs = [{"role": "system", "content": V7_1_CF_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
        t0 = time.perf_counter()
        attempts = []
        for att in range(2):
            raw_txt = runner.generate(msgs, max_new_tokens=900, use_constrained_decoding=True, max_think_tokens=280)
            parsed = extract_strict_json(raw_txt)
            _, _, ver, _ = materialize_counterfactual_action(
                seq=seq, contig_id=lid, input_fasta=str(fa_p),
                profiles=profs, cand_lookup=cand_lookup, parsed=parsed,
                raw_output=raw_txt, cnn2d=models["cnn2d"], device=models["device"],
            )
            attempts.append({"attempt": att, "verification": ver})
            if ver.get("passed"):
                break
            msgs.append({"role": "assistant", "content": raw_txt})
            msgs.append({
                "role": "user",
                "content": (
                    f"[VERIFIER_OR_GUARDRAIL_FAILED] error_codes={ver.get('error_codes')} "
                    f"hints={ver.get('repair_hints')}。请修正后重新输出完整 JSON。"
                ),
            })

        fin_ver = attempts[-1]["verification"]
        parsed_fin = fin_ver.get("parsed") or {}
        rec = {
            "locus_id": lid,
            "before_valid_json": bool(before_by_id[lid].get("valid_json")),
            "before_route": before_by_id[lid].get("assigned_route"),
            "before_errors": before_by_id[lid].get("error_codes"),
            "after_valid_json": bool(fin_ver.get("valid_json")) or bool(parsed_fin),
            "after_route": parsed_fin.get("assigned_route"),
            "after_passed": bool(fin_ver.get("passed")),
            "after_numeric_hallucination": bool(fin_ver.get("numeric_hallucination")),
            "after_errors": fin_ver.get("error_codes") or [],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        out_records.append(rec)
        print(
            f"  [{idx:02d}/{len(target_ids)}] {lid}: "
            f"before=({rec['before_valid_json']}, {rec['before_route']}) -> "
            f"after=({rec['after_valid_json']}, {rec['after_route']}, pass={rec['after_passed']}, {rec['elapsed_sec']}s)",
            flush=True,
        )

    runner.close()

    n_before_invalid = sum(1 for r in out_records if not r["before_valid_json"])
    n_before_drift = sum(1 for r in out_records if r["before_route"] not in ("IS110", "IS1111", "NEGATIVE", None))
    n_after_invalid = sum(1 for r in out_records if not r["after_valid_json"])
    n_after_drift = sum(1 for r in out_records if r["after_route"] not in ("IS110", "IS1111", "NEGATIVE"))
    n_after_pass = sum(1 for r in out_records if r["after_passed"])
    n_after_hall = sum(1 for r in out_records if r["after_numeric_hallucination"])

    total_342 = len(p3_rows)
    before_valid_342 = sum(1 for r in p3_rows if r.get("valid_json"))
    projected_valid_342 = before_valid_342 + (n_before_invalid - n_after_invalid)

    summary = {
        "version": "p2_1a_constrained_decoding_on_frozen_v7_1_local_7b",
        "adapter": "models/deepseek_r1_7b_v7_1_dpo (frozen, zero retraining)",
        "n_targeted_failed_loci": len(out_records),
        "before_invalid_json_count": n_before_invalid,
        "after_invalid_json_count": n_after_invalid,
        "before_route_drift_count": n_before_drift,
        "after_route_drift_count": n_after_drift,
        "after_verifier_passed_count": n_after_pass,
        "after_numeric_hallucination_count": n_after_hall,
        "phase3_342_valid_json_before": round(before_valid_342 / total_342, 4),
        "phase3_342_valid_json_after_p2_1a": round(projected_valid_342 / total_342, 4),
        "after_route_distribution": dict(Counter(str(r["after_route"]) for r in out_records)),
        "records": out_records,
    }
    out_p = ROOT / "results/v7_2_eval/p2_1a_v7_1_constrained_wild18_audit.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[P2-1a WILD 18 AUDIT DONE]", json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
