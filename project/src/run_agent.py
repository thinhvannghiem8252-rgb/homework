"""
IS-RNA-Scout v4.0 主控编排脚本（src/run_agent.py —— 全面聚焦 IS110 / IS1111 Bridge RNA & seekRNA）：
- Step 1：Pyrodigal + PyHMMER (PF01548 / PF02371) + DEDD 催化基序 + 可选 ESM-2 LoRA 三分类 (OTHER_OR_NEG / IS110 / IS1111)
- Step 2：minimap2 空位–占位分解 (CIGAR + split-alignment + ±4 bp Core/TSD) + 无空位降级 IS1111 亚末端 IR 扫描
- Step 3：ViennaRNA RNAfold 主折叠引擎 + Bridge/seekRNA 茎环/内环结构指标分析
- Step 4：verify_online 零幻觉校验 + 最多 2 轮自动调参自修复（ERR_WRONG_FLANK 换端 / ERR_POOR_BRIDGE_FOLD 扩窗或换端）
- 支持 --mode agent|baseline1，--backend api|local。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import requests
from Bio import SeqIO
from Bio.Seq import Seq

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from src.tools.dna_boundary_caller import run_is110_minimap2
from src.tools.tpn_mechanistic_scorer import build_donor_junction_dna, compute_tpn_and_halfmatch
from src.tools.verifier import analyze_bridge_fold, extract_strict_json, verify_online
from src.models.bayesian_calibrator import BayesianMultimodalFusion, TemperatureScaler
from src.models.dual_brain_orchestrator import DualBrainOrchestrator

DEFAULT_GENAI_URL = "https://genaiapi.shanghaitech.edu.cn/api/v1/start"
DEFAULT_GENAI_MODEL = "deepseek-pro"
BASE_LOCAL_MODEL = "unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit"

IS110_PFAMS = {"PF01548", "PF02371", "DEDD_Tnp_IS110", "Transposase_20"}

SYSTEM_PROMPT = """你是 IS-RNA-Scout（v4.0）原核 IS110/IS1111（Bridge RNA / seekRNA）转座系统发现与 RNA 边界鉴定专家智能体。
请严格根据输入的 Step 1–3 工具证据进行生物学仲裁，禁止编造不存在的 contig、坐标或碱基序列。
关键生物学原则：
- 仅将真实 IS110（Bridge RNA，主位于 5' 上游非编码区 LE）与 IS1111（seekRNA，主位于 3' 下游非编码区 RE，常伴 11–15 bp 亚末端反向重复 IR）判为阳性；
- IS200/IS605 (TnpB)、普通 DDE 转座酶、RuvC 核酸酶、持家基因或截断假基因均须判为 NEGATIVE (is_valid_is=false)。
输出规范：
1. 先在 <think>...</think> 中给出精炼推理（控制在 150 tokens 以内）；
2. 再输出唯一一个合法的 ```json ... ``` 代码块，包含以下字段：
   - is_valid_is (bool): true 或 false
   - assigned_route (str): "IS110" | "IS1111" | "NEGATIVE"
   - 若为阳性位点，还必须给出：contig_id (str), strand ("+"|"-"), ncr_side ("LE"|"RE"), rna_start (int), rna_end (int), rna_len (int，严格等于 rna_end - rna_start)
   - 若收到上一轮 verifier 错误码（如 ERR_WRONG_FLANK 或 ERR_POOR_BRIDGE_FOLD），需额外给出 repair_action (dict，如 {"ncr_side": "RE"} 或 {"search_window": 340})。
"""


def run_step1_protein_scan(
    input_fasta: str,
    hmm_path: str | None = None,
    esm2_adapter: str | None = None,
) -> dict[str, Any]:
    """Step 1：Pyrodigal ORF 预测 + PyHMMER (PF01548/PF02371) + DEDD 基序核查 + 可选 ESM-2 三分类打分。"""
    import pyrodigal

    recs = list(SeqIO.parse(input_fasta, "fasta"))
    if not recs:
        raise ValueError(f"输入 FASTA 为空：{input_fasta}")

    orf_finder = pyrodigal.GeneFinder(meta=True)
    orfs: list[dict[str, Any]] = []
    for rec in recs:
        seq_str = str(rec.seq).upper()
        genes = orf_finder.find_genes(seq_str)
        for idx, gene in enumerate(genes):
            aa = gene.translate()
            orfs.append({
                "orf_id": f"{rec.id}_orf{idx + 1}",
                "contig_id": rec.id,
                "start": gene.begin - 1,  # 0-based
                "end": gene.end,
                "strand": "+" if gene.strand == 1 else "-",
                "aa_len": len(aa),
                "aa_seq": aa,
            })

    hmm_hits: list[dict[str, Any]] = []
    if hmm_path and Path(hmm_path).exists() and orfs:
        import pyhmmer

        alphabet = pyhmmer.easel.Alphabet.amino()
        digital_seqs = [
            pyhmmer.easel.TextSequence(name=o["orf_id"].encode(), sequence=o["aa_seq"]).digitize(alphabet)
            for o in orfs
        ]
        with pyhmmer.plan7.HMMFile(hmm_path) as hmm_file:
            hmms = list(hmm_file)
        for top_hits in pyhmmer.hmmsearch(hmms, digital_seqs, cpus=2, E=0.1):
            raw_qn = top_hits.query.name
            raw_qa = getattr(top_hits.query, "accession", None)
            q_name = raw_qn.decode() if isinstance(raw_qn, bytes) else str(raw_qn)
            q_acc = (raw_qa.decode() if isinstance(raw_qa, bytes) else str(raw_qa)).split(".")[0] if raw_qa else q_name
            for hit in top_hits:
                h_name = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
                hmm_hits.append({
                    "orf_id": h_name,
                    "hmm_name": q_name,
                    "hmm_acc": q_acc,
                    "evalue": float(hit.evalue),
                    "score": float(hit.score),
                })

    hmm_hits.sort(key=lambda x: x["evalue"])
    best_hit = hmm_hits[0] if hmm_hits else None

    # v5.1：按最优 HMM E-value 收集 Top-2 候选 ORF（解决多拷贝/截断 ORF 歧义）
    orf_best_e: dict[str, float] = {}
    for h in hmm_hits:
        oid = h["orf_id"]
        if oid not in orf_best_e or h["evalue"] < orf_best_e[oid]:
            orf_best_e[oid] = h["evalue"]
    ranked_orfs = sorted(
        orfs,
        key=lambda o: (0 if o["orf_id"] in orf_best_e else 1, orf_best_e.get(o["orf_id"], 1.0), -o["aa_len"]),
    )
    top_orfs = [
        ({k: v for k, v in o.items() if k != "aa_seq"} | {"hmm_evalue": orf_best_e.get(o["orf_id"], 1.0)})
        for o in ranked_orfs[:2]
    ]

    best_orf = next((o for o in orfs if best_hit and o["orf_id"] == best_hit["orf_id"]), orfs[0] if orfs else None)
    motifs = {"dedd_like": False}
    if best_orf:
        aa = best_orf["aa_seq"]
        motifs["dedd_like"] = bool(re.search(r"D.{10,80}E.{10,80}D.{1,25}D", aa))

    prelim_route = "NEGATIVE"
    gray_zone = False
    if best_hit:
        tag_set = {best_hit["hmm_acc"], best_hit["hmm_name"]}
        if tag_set & IS110_PFAMS:
            prelim_route = "IS110"  # Pfam 无法直接区分子类，默认提示 IS110，由 ESM-2 / Step 2 极性与亚末端 IR 细化为 IS110/IS1111
        gray_zone = 1e-5 <= best_hit["evalue"] <= 1e-1

    esm2_probs = None
    if esm2_adapter and Path(esm2_adapter).exists() and best_orf:
        esm2_probs = _score_with_esm2_lora(best_orf["aa_seq"], esm2_adapter)
        top_lbl = max(esm2_probs, key=esm2_probs.get)
        if best_hit is not None and top_lbl in ("IS110", "IS1111"):
            prelim_route = top_lbl
        elif best_hit is None and esm2_probs[top_lbl] >= 0.7 and top_lbl in ("IS110", "IS1111"):
            prelim_route = top_lbl

    return {
        "n_contigs": len(recs),
        "n_orfs": len(orfs),
        "best_orf": {k: v for k, v in best_orf.items() if k != "aa_seq"} if best_orf else None,
        "top_orfs": top_orfs,
        "top_hmm_hits": hmm_hits[:5],
        "catalytic_motifs": motifs,
        "gray_zone": gray_zone,
        "esm2_probs": esm2_probs,
        "prelim_route": prelim_route,  # 仅供证据参考，不作为在线校验真值
    }


_ESM2_CACHE: dict[str, tuple[Any, Any, str]] = {}
_LOCAL_LLM_CACHE: dict[str, tuple[Any, Any]] = {}


def _score_with_esm2_lora(aa_seq: str, adapter_dir: str) -> dict[str, float]:
    """加载微调后的 ESM-2 650M LoRA 三分类适配器（带进程级缓存，防止重试循环重复加载与显存泄漏）。"""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    key = str(Path(adapter_dir).resolve())
    if key not in _ESM2_CACHE:
        base_name = "facebook/esm2_t33_650M_UR50D"
        tok = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
        try:
            base = AutoModelForSequenceClassification.from_pretrained(
                base_name, num_labels=3, dtype=torch.bfloat16, local_files_only=True
            )
        except Exception:
            base = AutoModelForSequenceClassification.from_pretrained(
                base_name, num_labels=3, dtype=torch.bfloat16
            )
        model = PeftModel.from_pretrained(base, adapter_dir)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        _ESM2_CACHE[key] = (tok, model, device)
    tok, model, device = _ESM2_CACHE[key]
    inputs = tok(aa_seq, return_tensors="pt", truncation=True, max_length=768).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits.float(), dim=-1)[0].cpu().tolist()
    return {
        "OTHER_OR_NEG": round(probs[0], 4),
        "IS110": round(probs[1], 4),
        "IS1111": round(probs[2], 4),
    }


def fold_rna_viennarna(rna_seq: str) -> dict[str, Any]:
    """Step 3 主折叠引擎：调用 ViennaRNA (`RNAfold --noPS`) 计算二级结构、MFE 与 Bridge/seekRNA 折叠指标。"""
    seq_u = rna_seq.upper().replace("T", "U")
    proc = subprocess.run(
        ["RNAfold", "--noPS"],
        input=seq_u + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"RNAfold 输出异常：{proc.stdout!r}")
    struct_line = lines[1]
    parts = struct_line.split()
    dot_bracket = parts[0]
    mfe_match = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*\)", struct_line)
    mfe = float(mfe_match.group(1)) if mfe_match else 0.0
    fold_metrics = analyze_bridge_fold(dot_bracket, mfe_kcal_mol=mfe)
    return {
        "folder": "viennarna",
        "viennarna_dot_bracket": dot_bracket,
        "mfe_kcal_mol": mfe,
        "bridge_fold_valid": fold_metrics["valid"],
        "bridge_fold_metrics": fold_metrics,
    }


def extract_candidate_rna_window(
    input_fasta: str,
    step1: dict[str, Any],
    step2: dict[str, Any],
    ncr_side: str = "LE",
    search_window: int = 260,
) -> dict[str, Any]:
    """
    根据 Step 1 ORF 坐标、Step 2 空位/亚末端 IR 边界及 ncr_side (LE/RE) 切片候选 Bridge/seekRNA 窗口并用 ViennaRNA 折叠。
    - LE：转座酶 5' 上游非编码区（+ 链位于 ORF 左侧，- 链位于 ORF 右侧）
    - RE：转座酶 3' 下游非编码区（+ 链位于 ORF 右侧，- 链位于 ORF 左侧）
    """
    contig_map = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(input_fasta, "fasta")}
    orf = step1.get("best_orf")
    if not orf:
        cid = next(iter(contig_map.keys()))
        s, e, strand = 0, min(search_window, len(contig_map[cid])), "+"
    else:
        cid = orf["contig_id"]
        strand = orf["strand"]
        seq_len = len(contig_map[cid])
        use_left_of_orf = (strand == "+" and ncr_side == "LE") or (strand == "-" and ncr_side == "RE")

        ins_s = step2.get("insert_start")
        ins_e = step2.get("insert_end")
        if ins_s is not None and ins_e is not None:
            ins_s, ins_e = int(ins_s), int(ins_e)
            if use_left_of_orf:
                cand_s, cand_e = max(0, ins_s), min(seq_len, orf["start"])
            else:
                cand_s, cand_e = max(0, orf["end"]), min(seq_len, ins_e)
            # 若空位/IR 估算出的该侧跨度落在合理生物范围 [100, 450] nt 内直接采纳，否则按 search_window 切片防止异常过长/过短
            if 100 <= (cand_e - cand_s) <= 450:
                s, e = cand_s, cand_e
            elif use_left_of_orf:
                s, e = max(0, orf["start"] - search_window), min(seq_len, orf["start"])
            else:
                s, e = max(0, orf["end"]), min(seq_len, orf["end"] + search_window)
        else:
            if use_left_of_orf:
                s, e = max(0, orf["start"] - search_window), min(seq_len, orf["start"])
            else:
                s, e = max(0, orf["end"]), min(seq_len, orf["end"] + search_window)

        if e - s < 20:
            s, e = 0, min(seq_len, search_window)

    raw_slice = contig_map[cid][s:e]
    rna_seq = (str(Seq(raw_slice).reverse_complement()) if strand == "-" else raw_slice).replace("T", "U")
    fold_res = fold_rna_viennarna(rna_seq)

    # v5.1：计算机制级 TPN（环化供体接头配对 + 可选靶标空位配对）与编辑潜力分级
    est_ins_s = step2.get("insert_start") if step2.get("insert_start") is not None else min(s, orf["start"] if orf else s)
    est_ins_e = step2.get("insert_end") if step2.get("insert_end") is not None else max(e, orf["end"] if orf else e)
    donor_junc = build_donor_junction_dna(contig_map[cid], int(est_ins_s), int(est_ins_e), tip_len=24)
    target_dna = step2.get("target_empty_site_dna")
    tpn_metrics = compute_tpn_and_halfmatch(rna_seq, fold_res["viennarna_dot_bracket"], donor_junc, target_dna=target_dna)

    return {
        "contig_id": cid,
        "strand": strand,
        "rna_start": s,
        "rna_end": e,
        "rna_len": e - s,
        "ncr_side": ncr_side,
        "search_window": search_window,
        "rna_seq": rna_seq,
        "tpn_metrics": tpn_metrics,
        **fold_res,
    }


def call_genai_api(
    messages: list[dict[str, str]],
    model: str = DEFAULT_GENAI_MODEL,
    api_url: str = DEFAULT_GENAI_URL,
    temperature: float = 0.2,
    max_tokens: int = 1200,
) -> str:
    """调用上海科技大学 GenAI API（POST /api/v1/start），密钥严格从环境变量读取。"""
    if load_dotenv is not None:
        load_dotenv()
    api_key = os.getenv("GENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("未检测到 GENAI_API_KEY（或 DEEPSEEK_API_KEY）环境变量，请先配置 .env。")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    resp = requests.post(api_url, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    choices = data.get("choices") or data.get("data", {}).get("choices") or []
    if not choices:
        raise RuntimeError(f"GenAI API 响应未包含 choices 字段：{str(data)[:300]}")
    first = choices[0]
    if isinstance(first.get("message"), dict):
        content = first["message"].get("content", "")
        reasoning = first["message"].get("reasoning_content")
    else:
        content = first.get("content", "")
        reasoning = first.get("reasoning_content")

    if reasoning and "<think>" not in content:
        return f"<think>\n{reasoning}\n</think>\n{content}"
    return content


def call_local_deepseek(
    messages: list[dict[str, str]],
    adapter_dir: str | None = None,
    max_new_tokens: int = 768,
    temperature: float = 0.2,
) -> str:
    """调用本地 4-bit 预量化 DeepSeek-R1-Distill-Qwen-7B（带进程级缓存，防止重试循环重复加载）。"""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    key = str(Path(adapter_dir).resolve()) if adapter_dir and Path(adapter_dir).exists() else "__base__"
    if key not in _LOCAL_LLM_CACHE:
        try:
            tok = AutoTokenizer.from_pretrained(BASE_LOCAL_MODEL, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                BASE_LOCAL_MODEL,
                device_map={"": 0},
                dtype=torch.bfloat16,
                local_files_only=True,
            )
        except Exception:
            tok = AutoTokenizer.from_pretrained(BASE_LOCAL_MODEL)
            model = AutoModelForCausalLM.from_pretrained(
                BASE_LOCAL_MODEL,
                device_map={"": 0},
                dtype=torch.bfloat16,
            )
        if key != "__base__":
            model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        _LOCAL_LLM_CACHE[key] = (tok, model)
    tok, model = _LOCAL_LLM_CACHE[key]

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-4),
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = gen[0][inputs["input_ids"].shape[1] :]
    return tok.decode(new_tokens, skip_special_tokens=True)


def run_baseline1_rules(state: dict[str, Any]) -> str:
    """Baseline 1（固定规则脚本，无 DeepSeek 推理）：仅按 PyHMMER 初步路由与固定窗口输出 JSON。"""
    step1 = state["step1_protein"]
    route = step1.get("prelim_route", "NEGATIVE")
    if route == "NEGATIVE":
        out = {"is_valid_is": False, "assigned_route": "NEGATIVE"}
    else:
        rna = state["step3_rna_boundary"]
        out = {
            "is_valid_is": True,
            "assigned_route": route,
            "contig_id": rna["contig_id"],
            "strand": rna["strand"],
            "ncr_side": rna.get("ncr_side") or ("RE" if route == "IS1111" else "LE"),
            "rna_start": rna["rna_start"],
            "rna_end": rna["rna_end"],
            "rna_len": rna["rna_len"],
        }
    return "```json\n" + json.dumps(out, ensure_ascii=False, indent=2) + "\n```"


def save_state(state: dict[str, Any], out_path: str) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def run_pipeline(args) -> dict[str, Any]:
    state: dict[str, Any] = {
        "version": "v4.0",
        "mode": args.mode,
        "backend": args.backend,
        "input_fasta": args.input_fasta,
        "retries": [],
    }

    # Step 1: 蛋白扫描与三分类初步提示
    step1 = run_step1_protein_scan(args.input_fasta, hmm_path=args.hmm_path, esm2_adapter=args.esm2_adapter)
    state["step1_protein"] = step1
    route_hint = step1["prelim_route"]

    # Step 2: minimap2 空位分解 + 无空位降级 IS1111 亚末端 IR 扫描
    step2: dict[str, Any] = {"method": "skipped"}
    orf = step1.get("best_orf")
    if route_hint in ("IS110", "IS1111") and args.compact_db_fa:
        exclude_set = set(getattr(args, "exclude_contigs", None) or [])
        step2 = run_is110_minimap2(
            args.input_fasta,
            args.compact_db_fa,
            orf_start=orf["start"] if orf else None,
            orf_end=orf["end"] if orf else None,
            strand=orf["strand"] if orf else "+",
            exclude_contigs=exclude_set or None,
        )
    state["step2_dna_boundary"] = step2

    # 结合 Step 2 实测极性与亚末端 IR 确定初始 ncr_side
    search_window = args.search_window
    le_l = int(step2.get("le_len", 0) or 0)
    re_l = int(step2.get("re_len", 0) or 0)
    if re_l > le_l + 30 and re_l >= 120:
        ncr_side = "RE"
    elif le_l > re_l + 30 and le_l >= 120:
        ncr_side = "LE"
    else:
        ncr_side = "RE" if route_hint == "IS1111" else "LE"

    # Step 3: ViennaRNA 主折叠引擎
    step3 = extract_candidate_rna_window(
        args.input_fasta, step1, step2, ncr_side=ncr_side, search_window=search_window
    )
    state["step3_rna_boundary"] = step3
    save_state(state, args.state_out)

    if args.mode == "baseline1":
        raw_out = run_baseline1_rules(state)
        ver = verify_online(state, raw_out)
        state["final_output_raw"] = raw_out
        state["step4_verification"] = ver
        save_state(state, args.state_out)
        return state

    # Step 4: DeepSeek 仲裁 + 确定性校验 + 最多 max_retries 轮调参自修复
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for attempt in range(args.max_retries + 1):
        evidence_summary = {
            "attempt": attempt,
            "step1_protein": state["step1_protein"],
            "step2_dna_boundary": state["step2_dna_boundary"],
            "step3_rna_boundary": {
                k: v for k, v in state["step3_rna_boundary"].items() if k != "rna_seq"
            } | {"rna_seq_head30": state["step3_rna_boundary"]["rna_seq"][:30]},
        }
        if attempt == 0:
            messages.append({
                "role": "user",
                "content": "请综合以下工具证据做出最终 IS110/IS1111/NEGATIVE 真伪、极性与 Bridge/seekRNA 边界裁决：\n"
                + json.dumps(evidence_summary, ensure_ascii=False, indent=2),
            })

        if args.backend == "api":
            raw_out = call_genai_api(messages, model=args.api_model, api_url=args.api_url)
        else:
            raw_out = call_local_deepseek(messages, adapter_dir=args.adapter_dir)

        ver = verify_online(state, raw_out)
        state["retries"].append({
            "attempt": attempt,
            "raw_output": raw_out,
            "verification": ver,
        })
        state["final_output_raw"] = raw_out
        state["step4_verification"] = ver
        save_state(state, args.state_out)

        if ver["passed"] or attempt == args.max_retries:
            break

        # 根据错误码与模型建议动态调参重跑 Step 3
        parsed = extract_strict_json(raw_out) or {}
        action = parsed.get("repair_action") if isinstance(parsed.get("repair_action"), dict) else {}
        if "ERR_WRONG_FLANK" in ver["error_codes"]:
            ncr_side = action.get("ncr_side") or ("RE" if ncr_side == "LE" else "LE")
        if "ERR_POOR_BRIDGE_FOLD" in ver["error_codes"]:
            if action.get("ncr_side") in ("LE", "RE"):
                ncr_side = action["ncr_side"]
            if isinstance(action.get("search_window"), int):
                search_window = max(180, min(380, int(action["search_window"])))
            else:
                search_window = min(380, max(280, search_window + 60))
        if "ERR_RNA_LEN_OUT_OF_RANGE" in ver["error_codes"]:
            if action.get("ncr_side") in ("LE", "RE"):
                ncr_side = action["ncr_side"]
            if isinstance(action.get("search_window"), int):
                search_window = max(160, min(360, int(action["search_window"])))
            else:
                search_window = 260

        state["step3_rna_boundary"] = extract_candidate_rna_window(
            args.input_fasta, step1, step2, ncr_side=ncr_side, search_window=search_window
        )
        messages.append({"role": "assistant", "content": raw_out})
        messages.append({
            "role": "user",
            "content": (
                f"上一轮输出未通过确定性校验。\nerror_codes: {ver['error_codes']}\n"
                f"repair_hints: {ver['repair_hints']}\n"
                f"已根据修复参数重跑 Step 3（ncr_side={ncr_side}, search_window={search_window}），"
                f"更新后的 Step 3 实测结果如下，请重新输出严格合法 JSON：\n"
                + json.dumps({k: v for k, v in state["step3_rna_boundary"].items() if k != "rna_seq"}, ensure_ascii=False, indent=2)
            ),
        })

    return state


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v4.0 端到端主控编排脚本（IS110/IS1111 聚焦版）")
    parser.add_argument("--input_fasta", required=True, help="输入待检原核基因组/位点 FASTA")
    parser.add_argument("--state_out", default="runs/locus_state.json", help="状态持久化输出路径")
    parser.add_argument("--mode", choices=["agent", "baseline1"], default="agent")
    parser.add_argument("--backend", choices=["api", "local"], default="api")
    parser.add_argument("--api_url", default=DEFAULT_GENAI_URL)
    parser.add_argument("--api_model", default=DEFAULT_GENAI_MODEL)
    parser.add_argument("--adapter_dir", default=None, help="本地模式可选 SFT/GRPO LoRA 权重目录")
    parser.add_argument("--hmm_path", default="data/hmms/is_transposase.hmm")
    parser.add_argument("--esm2_adapter", default="models/esm2_650m_lora_best")
    parser.add_argument("--compact_db_fa", default=None, help="minimap2 空位分解参考库路径")
    parser.add_argument("--search_window", type=int, default=260)
    parser.add_argument("--max_retries", type=int, default=2)
    args = parser.parse_args()

    state = run_pipeline(args)
    ver = state["step4_verification"]
    print(f"[DONE] passed={ver['passed']} reward={ver['reward']} errors={ver['error_codes']} state={args.state_out}")


if __name__ == "__main__":
    main()
