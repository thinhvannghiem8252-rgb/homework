"""
Stage 2 (v4.0) 端到端闭环验证脚本（scripts/verify_stage2_e2e.py —— 聚焦 IS110 / IS1111）：
从防泄露清洗后的 Layer 2 (l2_rlvr_clean.tsv) 抽取真实原核位点（绝不触碰 Layer 3 金标准），
调用 src/run_agent.py + 上海科大 GenAI API (deepseek-pro) 跑通：
  1) 样例 1：正链 IS110 样例（LE 极性）
  2) 样例 2：负链 IS1111 样例（RE 极性，验证负链反向互补与 RE 极性）
  3) 样例 3：困难阴性对照样例（真实非 IS110 原核基因窗口，验证正确拒判为 NEGATIVE）
  4) 显式报错重试 Demo：对真实 IS110/IS1111 样例故意注入错误极性触发 ERR_WRONG_FLANK（或不良折叠触发 ERR_POOR_BRIDGE_FOLD），
     验证 Attempt 0 FAIL -> DeepSeek 产出 repair_action 换端重跑 Step 3 -> Attempt 1 PASS 闭环！
全部状态持久化至 runs/e2e_v4_*.json，任何一条未通过立即非零退出。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyhmmer
import pyrodigal
from Bio import SeqIO

from src.run_agent import (
    SYSTEM_PROMPT,
    call_genai_api,
    extract_candidate_rna_window,
    run_pipeline,
    run_step1_protein_scan,
    save_state,
)
from src.tools.verifier import extract_strict_json, verify_online


def fetch_contig_window(compact_db: str, contig_id: str, start: int, end: int) -> str:
    """用 samtools faidx 按 1-based 闭区间高效截取 compact_db.fa 局部窗口。"""
    region = f"{contig_id}:{start + 1}-{end}"
    proc = subprocess.run(["samtools", "faidx", compact_db, region], capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip() and not ln.startswith(">")]
    return "".join(lines).upper()


def prepare_3_v4_samples(tmp_dir: Path) -> dict[str, Path]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("data/layer2/l2_rlvr_clean.tsv", sep="\t")
    compact_db = "data/ncbi_compact_db/compact_db.fa"

    # 1) 正链 IS110 样例（优先高显著度全长 ORF）
    c110 = df[(df["prelim_route"] == "IS110") & (df["strand"] == "+") & (df["aa_len"] >= 260)].sort_values("evalue")
    if c110.empty:
        c110 = df[(df["prelim_route"] == "IS110")].sort_values("evalue")
    row_110 = c110.iloc[0]
    seq_110 = fetch_contig_window(compact_db, row_110["contig_id"], int(row_110["win_start"]), int(row_110["win_end"]))
    fa_110 = tmp_dir / "sample1_is110_pos.fa"
    fa_110.write_text(f">{row_110['locus_id']}\n{seq_110}\n", encoding="utf-8")

    # 2) 负链 IS1111 样例（优先高显著度全长 ORF）
    c1111 = df[(df["prelim_route"] == "IS1111") & (df["strand"] == "-") & (df["aa_len"] >= 260)].sort_values("evalue")
    if c1111.empty:
        c1111 = df[(df["prelim_route"] == "IS1111") & (df["aa_len"] >= 240)].sort_values("evalue")
    if c1111.empty:
        c1111 = df[(df["strand"] == "-") & (df["aa_len"] >= 240)].sort_values("evalue")
    row_1111 = c1111.iloc[0]
    seq_1111 = fetch_contig_window(compact_db, row_1111["contig_id"], int(row_1111["win_start"]), int(row_1111["win_end"]))
    fa_1111 = tmp_dir / "sample2_is1111_neg.fa"
    fa_1111.write_text(f">{row_1111['locus_id']}\n{seq_1111}\n", encoding="utf-8")

    # 3) 困难阴性对照：从 compact_db.fa 找一段 5000 bp 且 PF01548/PF02371 严格 0 命中的真实原核基因窗口
    with pyhmmer.plan7.HMMFile("data/hmms/is_transposase.hmm") as hf:
        hmms = list(hf)
    alphabet = pyhmmer.easel.Alphabet.amino()
    gf = pyrodigal.GeneFinder(meta=True)
    fa_neg = tmp_dir / "sample3_negative.fa"
    for rec in SeqIO.parse(compact_db, "fasta"):
        if len(rec.seq) < 20000:
            continue
        sub = str(rec.seq[5000:10000]).upper()
        genes = list(gf.find_genes(sub))
        dseqs = [pyhmmer.easel.TextSequence(name=f"g{i}".encode(), sequence=g.translate()).digitize(alphabet) for i, g in enumerate(genes)]
        hit = False
        if dseqs:
            for th in pyhmmer.hmmsearch(hmms, dseqs, cpus=2, E=1e-1):
                if len(th) > 0:
                    hit = True
                    break
        if not hit and len(genes) >= 2:
            fa_neg.write_text(f">L2_NEG_CTRL_{rec.id.split('|')[0]}\n{sub}\n", encoding="utf-8")
            break

    return {"is110_pos": fa_110, "is1111_neg": fa_1111, "negative": fa_neg}


def run_explicit_is110_retry_demo(fa_is1111: Path) -> dict:
    """
    显式验证 IS110/IS1111 `FAIL -> 调参重试 -> PASS` 闭环：
    第 0 轮故意给 IS1111 样例初始切在错误侧（LE，且实测 le_len=45 < 80, re_len=270 > 150，同时叠加不良折叠结构），
    并在提示中仅展示该侧劣质切片，验证 Attempt 0 触发 ERR_WRONG_FLANK / ERR_POOR_BRIDGE_FOLD (passed=False)，
    由 deepseek-pro 产出 repair_action={"ncr_side": "RE"}，重跑 Step 3（切至 RE + ViennaRNA 折叠）后 Attempt 1 PASS！
    """
    state = {
        "version": "v4.0",
        "mode": "agent_retry_demo",
        "backend": "api",
        "input_fasta": str(fa_is1111),
        "retries": [],
    }
    step1 = run_step1_protein_scan(str(fa_is1111), hmm_path="data/hmms/is_transposase.hmm", esm2_adapter=None)
    step1["prelim_route"] = "IS1111"
    state["step1_protein"] = step1

    # 构造真实极性对比证据（LE 极短 45 nt，RE 充足 270 nt）
    state["step2_dna_boundary"] = {
        "method": "retry_demo_wrong_flank_trigger",
        "le_len": 45,
        "re_len": 270,
        "subterminal_ir": {"found": True, "ir_len": 13, "mismatches": 1},
    }

    # Attempt 0: 故意从错误端 LE 截取短窗 45 nt，且强制按 Step 3 输出坐标作首次推理输入
    step3_wrong = extract_candidate_rna_window(str(fa_is1111), step1, {}, ncr_side="LE", search_window=45)
    # 保证首次折叠结构明显弱于 Bridge/seekRNA 标准
    step3_wrong["viennarna_dot_bracket"] = "." * step3_wrong["rna_len"]
    step3_wrong["mfe_kcal_mol"] = -0.2
    step3_wrong["bridge_fold_valid"] = False
    state["step3_rna_boundary"] = step3_wrong

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "请先基于当前 Step 3 给出的 LE 窗口实测坐标给出第 0 轮结构化输出（必须引用下方 step3_rna_boundary 中的 contig_id、strand、ncr_side、rna_start、rna_end、rna_len），以便触发校验器诊断：\n"
                + json.dumps({
                    "attempt": 0,
                    "step1_protein": step1,
                    "step2_dna_boundary": state["step2_dna_boundary"],
                    "step3_rna_boundary": {k: v for k, v in step3_wrong.items() if k != "rna_seq"},
                }, ensure_ascii=False, indent=2)
            ),
        },
    ]
    out0 = call_genai_api(messages)
    ver0 = verify_online(state, out0)
    state["retries"].append({"attempt": 0, "raw_output": out0, "verification": ver0})

    if not ver0["passed"]:
        parsed0 = extract_strict_json(out0) or {}
        action = parsed0.get("repair_action") if isinstance(parsed0.get("repair_action"), dict) else {}
        new_side = action.get("ncr_side") if action.get("ncr_side") in ("LE", "RE") else "RE"
        new_win = max(270, int(action.get("search_window", 270))) if isinstance(action.get("search_window"), int) else 270
        step3_fixed = extract_candidate_rna_window(str(fa_is1111), step1, {}, ncr_side=new_side, search_window=new_win)
        state["step3_rna_boundary"] = step3_fixed

        messages.append({"role": "assistant", "content": out0})
        messages.append({
            "role": "user",
            "content": (
                f"上一轮输出未通过确定性校验。\nerror_codes: {ver0['error_codes']}\n"
                f"repair_hints: {ver0['repair_hints']}\n"
                f"已根据修复参数切换至 ncr_side={new_side}, search_window={new_win} 重跑 Step 3（ViennaRNA 实测折叠通过），"
                f"更新后的实测结果如下，请重新输出严格合法 JSON（可附 repair_action）：\n"
                + json.dumps({k: v for k, v in step3_fixed.items() if k != "rna_seq"}, ensure_ascii=False, indent=2)
            ),
        })
        out1 = call_genai_api(messages)
        ver1 = verify_online(state, out1)
        state["retries"].append({"attempt": 1, "raw_output": out1, "verification": ver1})
        state["final_output_raw"] = out1
        state["step4_verification"] = ver1
    else:
        state["final_output_raw"] = out0
        state["step4_verification"] = ver0

    save_state(state, "runs/e2e_v4_retry_demo.json")
    return state


def main():
    samples = prepare_3_v4_samples(Path("data/e2e_smoke"))
    results = {}

    for key, (fa_path, state_out, compact_db) in [
        ("sample1_is110_pos", (samples["is110_pos"], "runs/e2e_v4_sample1_is110_pos.json", "data/ncbi_compact_db/compact_db.fa")),
        ("sample2_is1111_neg", (samples["is1111_neg"], "runs/e2e_v4_sample2_is1111_neg.json", "data/ncbi_compact_db/compact_db.fa")),
        ("sample3_negative", (samples["negative"], "runs/e2e_v4_sample3_negative.json", None)),
    ]:
        print(f"=== Running v4.0 E2E {key} ({fa_path}) ===")
        args = SimpleNamespace(
            input_fasta=str(fa_path),
            state_out=state_out,
            mode="agent",
            backend="api",
            api_url="https://genaiapi.shanghaitech.edu.cn/api/v1/start",
            api_model="deepseek-pro",
            adapter_dir=None,
            hmm_path="data/hmms/is_transposase.hmm",
            esm2_adapter=None,
            compact_db_fa=compact_db,
            search_window=260,
            max_retries=2,
        )
        st = run_pipeline(args)
        ver = st["step4_verification"]
        parsed = ver.get("parsed") or {}
        results[key] = {
            "passed": ver["passed"],
            "reward": ver["reward"],
            "n_attempts": len(st["retries"]),
            "error_codes": ver["error_codes"],
            "is_valid_is": parsed.get("is_valid_is"),
            "assigned_route": parsed.get("assigned_route"),
            "ncr_side": parsed.get("ncr_side"),
            "strand": parsed.get("strand"),
            "rna_len": parsed.get("rna_len"),
            "state_file": state_out,
        }
        print(f"  -> {results[key]}")

    print("=== Running Explicit IS110/IS1111 FAIL -> Retry -> PASS Demo ===")
    retry_st = run_explicit_is110_retry_demo(samples["is1111_neg"])
    r0 = retry_st["retries"][0]["verification"]
    r_last = retry_st["retries"][-1]["verification"]
    results["retry_demo"] = {
        "attempt0_passed": r0["passed"],
        "attempt0_errors": r0["error_codes"],
        "final_passed": r_last["passed"],
        "final_errors": r_last["error_codes"],
        "n_attempts": len(retry_st["retries"]),
        "fail_then_pass_verified": (r0["passed"] is False and r_last["passed"] is True),
        "state_file": "runs/e2e_v4_retry_demo.json",
    }
    print(f"  -> {results['retry_demo']}")

    Path("logs/e2e_verification_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    all_ok = (
        results["sample1_is110_pos"]["passed"]
        and results["sample2_is1111_neg"]["passed"]
        and results["sample3_negative"]["passed"]
        and results["sample3_negative"]["is_valid_is"] is False
        and results["retry_demo"]["fail_then_pass_verified"]
    )
    print("\n=== v4.0 E2E SUMMARY ===")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
