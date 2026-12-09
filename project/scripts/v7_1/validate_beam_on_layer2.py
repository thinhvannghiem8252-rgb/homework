"""
Pure Layer 2 validation of v7.1 Multi-ORF + Boundary Beam Search IoU & classification
on `data/v6_rft_pool_300.jsonl` (139 exact boundary loci + 100 negatives).
Strictly zero access to Layer 3 or Layer 3b.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer
from src.v6_scaling.evidence_v6 import load_v6_models, pick_best_window_v6
from src.v7_agent.counterfactual_judge import (
    V7_1_CF_SYSTEM_PROMPT,
    build_counterfactual_packet,
    build_counterfactual_user_msg,
)
from src.v7_agent.multi_orf_evidence import (
    build_v7_1_fusion,
    build_v7_1_multi_orf_profiles,
    select_best_nollm_v7_1_locus,
)


def _iou(ps: int, pe: int, ts: int, te: int) -> float:
    inter = max(0, min(pe, te) - max(ps, ts))
    union = max(1, max(pe, te) - min(ps, ts))
    return inter / union


def main():
    pool = [json.loads(l) for l in Path("data/v6_rft_pool_300.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = json.loads(Path("results/v6_cache/v6_evidence_rft_pool_300.json").read_text(encoding="utf-8"))
    # 取 60 条带精确边界且兼含 IS110/IS1111/NEG 的代表样本做快速纯 Layer 2 验证
    exact_110 = [r for r in pool if r["gt_subtype"] == "IS110" and r.get("has_exact_boundary")][:20]
    exact_1111 = [r for r in pool if r["gt_subtype"] == "IS1111" and r.get("has_exact_boundary")][:20]
    negs = [r for r in pool if r["gt_subtype"] == "NEGATIVE"][:20]
    sub = exact_110 + exact_1111 + negs

    models = load_v6_models()
    emp_tables = json.loads(Path("models/bayesian_empirical_params.json").read_text(encoding="utf-8"))
    fusion = build_v7_1_fusion(emp_tables=emp_tables)
    tok = AutoTokenizer.from_pretrained("unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit", local_files_only=True)

    ious_v6, ious_v71, lens_v71, toks = [], [], [], []
    cls_ok, neg_fp = 0, 0
    tmp_dir = Path("data/_tmp_l2_val")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for r in sub:
        lid = r["locus_id"]
        it = dict(ev[lid])
        fa = tmp_dir / f"{lid}.fa"
        if not fa.exists():
            fa.write_text(f">{r['contig_id']}\n{r['seq']}\n", encoding="utf-8")
        it["input_fasta"] = str(fa)

        profs = build_v7_1_multi_orf_profiles(
            it, r["seq"], models["cnn1d"], models["cnn2d"], models["ppo"], fusion, models["device"], max_orfs=3,
        )
        _, ans, _ = select_best_nollm_v7_1_locus(profs, r["contig_id"])
        pred = ans["assigned_route"] if ans.get("is_valid_is") else "NEGATIVE"
        if pred == r["gt_subtype"]:
            cls_ok += 1
        if r["gt_subtype"] == "NEGATIVE" and pred != "NEGATIVE":
            neg_fp += 1

        if r.get("has_exact_boundary"):
            ts, te = int(r["gt_rna_start"]), int(r["gt_rna_end"])
            # v6 baseline window
            w6 = pick_best_window_v6(it, r["gt_side"], use_ppo=True)
            ious_v6.append(_iou(int(w6["rna_start"]), int(w6["rna_end"]), ts, te) if w6.get("rna_start") is not None else 0.0)
            # v7.1 NoLLM window
            if ans.get("is_valid_is") and ans.get("rna_start") is not None:
                ious_v71.append(_iou(int(ans["rna_start"]), int(ans["rna_end"]), ts, te))
                lens_v71.append(int(ans["rna_len"]))
            else:
                ious_v71.append(0.0)

        pkt, _ = build_counterfactual_packet(lid, r["contig_id"], len(r["seq"]), profs)
        pt = tok.apply_chat_template(
            [{"role": "system", "content": V7_1_CF_SYSTEM_PROMPT}, {"role": "user", "content": build_counterfactual_user_msg(pkt)}],
            tokenize=False, add_generation_prompt=True,
        )
        toks.append(len(tok.encode(pt, add_special_tokens=False)))

    dt = time.perf_counter() - t0
    print(f"[Layer 2 Pool60 Exact Check] time={dt:.1f}s ({dt/len(sub):.2f}s/locus)")
    print(f"  Cls Acc = {cls_ok}/{len(sub)} ({cls_ok/len(sub):.4f}) | Neg FP = {neg_fp}/20")
    print(f"  Exact-Boundary Mean IoU: v6={sum(ious_v6)/len(ious_v6):.4f} vs v7.1-NoLLM={sum(ious_v71)/len(ious_v71):.4f}")
    print(f"  v7.1 Pos rna_len min/med/max = {min(lens_v71)}/{sorted(lens_v71)[len(lens_v71)//2]}/{max(lens_v71)}")
    print(f"  Prompt tokens min/med/max = {min(toks)}/{sorted(toks)[len(toks)//2]}/{max(toks)}")


if __name__ == "__main__":
    main()
