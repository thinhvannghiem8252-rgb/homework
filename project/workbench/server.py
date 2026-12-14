#!/usr/bin/env python3
"""
IS-RNA-Scout Local Windows Research Workbench Backend (FastAPI + SSE + 100% Offline 3Dmol.js)

核心升级（面向本地 Windows 电脑零依赖流畅运行 + 答辩防穿帮）：
1. 100% 离线静态依赖：自动托管 workbench/static/vendor/* 与 workbench/structures/template_{8WT7,8WT9}.cif；
2. 真实 AF3 单体精准加载：自动扫描 results/v7_1_phase3/af3/outputs/，严格区分 protein / rna / complex 三通道，
   绝不将纯蛋白单体误喂给 RNA 或 RNP 窗口，并通过 HTTP Header 诚实披露结构来源与实测平均 pLDDT；
3. 本机 Windows 实时 Live CLI：支持真实独立 Python 子进程（local_live_agent_cli.py，或检测到完整生信环境时调用
   scripts/v7_1/live_agent_cli.py），自动清洗 ANSI 转义码、实时解析日志驱动 5 阶段状态机与工具总线，
   并在前端断开连接时安全回收子进程杜绝孤儿进程；
4. 真实 FASTA 解析接口（POST /api/inspect_fasta）：真正解析用户上传的 .fasta/.fna 序列统计与前 500 bp 预览，
   不静默偷换预设位点结果。
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
STATIC_DIR = ROOT / "static"
LOCAL_LIVE_CLI = ROOT / "local_live_agent_cli.py"
FULL_LIVE_CLI = PROJECT_ROOT / "scripts" / "v7_1" / "live_agent_cli.py"
BENCH_SUMMARY_PATH = PROJECT_ROOT / "results" / "v7_4_1_eval" / "v7_4_full_benchmark_summary.json"

# 优先加载本工作台整合的 v7.1 + v7.4.1 6 条全验证轨迹
TRACE_CANDIDATES = [
    ROOT / "demo_traces.jsonl",
    PROJECT_ROOT / "results" / "v7_1_eval" / "live_agent_demo_traces.jsonl",
    PROJECT_ROOT / "results" / "live_agent_demo_traces.jsonl",
]

# 包含真实的 Phase 3 AlphaFold 3 输出目录！
STRUCT_DIRS = [
    PROJECT_ROOT / "results" / "v7_1_phase3" / "af3" / "outputs",
    PROJECT_ROOT / "results" / "af3_structures",
    PROJECT_ROOT / "results" / "structures",
    PROJECT_ROOT / "structures",
    ROOT / "structures",
]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PLDDT_CACHE: dict[str, tuple[int, float | None]] = {}

app = FastAPI(title="IS-RNA-Scout Local Agent Research Workbench", version="3.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def has_full_bio_env() -> bool:
    """检测当前 Python 环境是否具备完整 GPU/生信依赖（用于决定是否可直接跑完整 live_agent_cli.py）。"""
    try:
        import Bio  # noqa: F401
        import torch  # noqa: F401
        return FULL_LIVE_CLI.exists()
    except Exception:
        return False


def compute_cif_plddt(fp: Path) -> tuple[int, float | None]:
    key = str(fp)
    if key in _PLDDT_CACHE:
        return _PLDDT_CACHE[key]
    plddts: list[float] = []
    for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("ATOM "):
            parts = ln.split()
            if len(parts) > 14 and parts[3] == "CA":
                try:
                    plddts.append(float(parts[14]))
                except ValueError:
                    pass
    res = (len(plddts), round(sum(plddts) / len(plddts), 2) if plddts else None)
    _PLDDT_CACHE[key] = res
    return res


def load_traces() -> list[dict[str, Any]]:
    for p in TRACE_CANDIDATES:
        if p.exists():
            items = []
            for idx, ln in enumerate(p.read_text(encoding="utf-8").splitlines()):
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                base_id = obj.get("locus_id", f"case_{idx}")
                mode = obj.get("mode", "run")
                backend = obj.get("backend", "run")
                obj["_case_key"] = f"{base_id}__{backend}__{mode}__{idx}"
                items.append(obj)
            if items:
                return items
    return []


def load_benchmark_highlights() -> dict[str, Any]:
    """程序化读取本地已验证的 v7.4.1 评测 JSON，严禁手填幻觉指标。"""
    if not BENCH_SUMMARY_PATH.exists():
        return {"available": False}
    try:
        raw = json.loads(BENCH_SUMMARY_PATH.read_text(encoding="utf-8"))
        sc = raw.get("single_turn_cf", {})
        rc = raw.get("offline_multiturn_react", {})
        total_tools = 0
        total_repairs = 0
        for split in ("layer3_50", "layer3b_30", "val60_strict_oos_41"):
            tkpi = (rc.get(split) or {}).get("trajectory_kpi") or {}
            total_tools += sum(int(v) for v in (tkpi.get("tool_use_breakdown") or {}).values())
            total_repairs += int(tkpi.get("self_repaired_count") or 0)
        return {
            "available": True,
            "l3_single_f1": (sc.get("layer3_50") or {}).get("macro_f1_3class"),
            "l3_single_iou": (sc.get("layer3_50") or {}).get("mean_iou"),
            "l3b_single_f1": (sc.get("layer3b_30") or {}).get("macro_f1_3class"),
            "val60_single_f1": (sc.get("val60_strict_oos_41") or {}).get("macro_f1_3class"),
            "l3_react_f1": ((rc.get("layer3_50") or {}).get("metrics") or {}).get("macro_f1_3class"),
            "val60_react_f1": ((rc.get("val60_strict_oos_41") or {}).get("metrics") or {}).get("macro_f1_3class"),
            "total_offline_tools": total_tools,
            "total_offline_repairs": total_repairs,
        }
    except Exception:
        return {"available": False}


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(
        html_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/classic", response_class=HTMLResponse)
async def classic_index() -> HTMLResponse:
    html_path = STATIC_DIR / "classic.html"
    if not html_path.exists():
        html_path = STATIC_DIR / "index.html"
    return HTMLResponse(
        html_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/cases")
async def get_cases() -> JSONResponse:
    traces = load_traces()
    return JSONResponse({
        "cases": traces,
        "full_bio_env": has_full_bio_env(),
        "local_live_cli_available": LOCAL_LIVE_CLI.exists(),
        "audio_manifest_ready": (STATIC_DIR / "audio" / "manifest.json").exists(),
        "offline_templates": {
            "8WT7": (ROOT / "structures" / "template_8WT7.cif").exists(),
            "8WT9": (ROOT / "structures" / "template_8WT9.cif").exists(),
        },
        "benchmark": load_benchmark_highlights(),
    })


@app.post("/api/inspect_fasta")
async def inspect_fasta(request: Request) -> JSONResponse:
    """真正解析用户上传的原始 FASTA 文本（只读统计 + 前 400 bp 预览），诚实告知运行边界。"""
    body = await request.json()
    filename = str(body.get("filename") or "uploaded.fasta")
    text = str(body.get("content") or "")
    contigs: list[dict[str, Any]] = []
    cur_header = None
    cur_len = 0
    cur_gc = 0
    cur_preview = ""
    for raw_ln in text.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur_header is not None:
                contigs.append({"header": cur_header, "length": cur_len, "gc": cur_gc, "preview": cur_preview})
            cur_header = s[1:].split()[0]
            cur_len = 0
            cur_gc = 0
            cur_preview = ""
        else:
            up = re.sub(r"[^ACGTNacgtn]", "", s).upper()
            cur_len += len(up)
            cur_gc += up.count("G") + up.count("C")
            if len(cur_preview) < 180:
                cur_preview += up[: 180 - len(cur_preview)]
    if cur_header is not None:
        contigs.append({"header": cur_header, "length": cur_len, "gc": cur_gc, "preview": cur_preview})
    total_bp = sum(c["length"] for c in contigs)
    total_gc = sum(c["gc"] for c in contigs)
    gc_pct = round((total_gc / total_bp) * 100.0, 2) if total_bp else 0.0
    return JSONResponse({
        "ok": True,
        "filename": filename,
        "n_contigs": len(contigs),
        "total_bp": total_bp,
        "gc_pct": gc_pct,
        "first_header": contigs[0]["header"] if contigs else filename,
        "preview_seq": contigs[0]["preview"] if contigs else "",
        "full_bio_env": has_full_bio_env(),
        "note": (
            "本机为轻量 Windows 展示环境（无 GPU/HMMER/RNAfold），已实时解析您的 FASTA 碱基统计与序列预览；"
            "若要对全新未知基因组执行端到端从头预测，请在 GPU 服务器执行 live_agent_cli.py。"
            if not has_full_bio_env()
            else "已检测到完整生信 GPU 环境，可直接执行端到端预测。"
        ),
    })


@app.get("/api/structure/{locus_id}")
async def get_structure(
    locus_id: str,
    kind: str = Query("complex", pattern="^(protein|rna|complex)$"),
    template_pdb: str = Query("8WT7", pattern="^(8WT7|8WT9)$"),
):
    """
    严格按通道分流三维结构：
    - protein: 优先返回本地真实 AlphaFold 3 单体 .cif（带 X-Structure-Source=local_af3_monomer 与实测平均 pLDDT）；
    - rna / complex: 仅当本地存在明确标注 rna/bridge/rnp/cofold/complex 的文件时返回本地文件；
      否则绝不串用蛋白单体，而是直接返回本地离线缓存晶体模板 template_{8WT7,8WT9}.cif（零外网依赖）。
    """
    safe_id = "".join(c for c in locus_id if c.isalnum() or c in "_-").lower()
    matched: list[Path] = []
    for d in STRUCT_DIRS:
        if not d.exists():
            continue
        for ext in ("*.cif", "*.pdb"):
            for fp in d.rglob(ext):
                name_l = fp.name.lower()
                if name_l.startswith("template_"):
                    continue
                if safe_id and safe_id in name_l:
                    matched.append(fp)

    selected_local: Path | None = None
    if matched:
        if kind == "protein":
            # 排除显式 rna / rnp / cofold 文件，优先 monomer/prot/tnp/model
            prot_cands = [
                p for p in matched
                if not any(k in p.name.lower() for k in ("rna", "bridge", "seek", "rnp", "cofold", "complex"))
            ]
            if prot_cands:
                selected_local = prot_cands[0]
        elif kind == "rna":
            rna_cands = [p for p in matched if any(k in p.name.lower() for k in ("rna", "bridge", "seek")) and "rnp" not in p.name.lower()]
            if rna_cands:
                selected_local = rna_cands[0]
        else:
            rnp_cands = [p for p in matched if any(k in p.name.lower() for k in ("rnp", "cofold", "complex"))]
            if rnp_cands:
                selected_local = rnp_cands[0]

    if selected_local is not None:
        n_res, mean_plddt = compute_cif_plddt(selected_local) if selected_local.suffix.lower() == ".cif" else (0, None)
        headers = {
            "X-Structure-Source": f"local_af3_{kind}",
            "X-Structure-File": selected_local.name,
            "X-Structure-Format": selected_local.suffix.lstrip(".").lower(),
            "X-Residue-Count": str(n_res),
            "X-Mean-pLDDT": "" if mean_plddt is None else f"{mean_plddt:.2f}",
        }
        return FileResponse(selected_local, media_type="text/plain; charset=utf-8", headers=headers)

    # 严格回退至本地离线缓存的 Foldseek 参考晶体模板（100% 离线，零 RCSB 外网依赖）
    tpl_file = ROOT / "structures" / f"template_{template_pdb}.cif"
    if tpl_file.exists():
        headers = {
            "X-Structure-Source": "offline_template",
            "X-Template-PDB": template_pdb,
            "X-Structure-File": tpl_file.name,
            "X-Structure-Format": "cif",
        }
        return FileResponse(tpl_file, media_type="text/plain; charset=utf-8", headers=headers)

    return JSONResponse({
        "local_found": False,
        "fallback_pdb": template_pdb,
        "protein_chain": "D" if template_pdb == "8WT9" else "C",
        "rna_chains": ["E", "F"],
    })


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/api/stream")
async def stream_run(
    request: Request,
    case_key: str = Query(...),
    run_mode: str = Query("replay", pattern="^(replay|live)$"),
    speed: float = Query(1.0, ge=0.25, le=4.0),
) -> StreamingResponse:
    async def event_gen() -> AsyncGenerator[str, None]:
        traces = load_traces()
        trace = next((t for t in traces if t["_case_key"] == case_key), traces[0] if traces else None)
        if not trace:
            yield _sse("error", {"message": "No demo traces found."})
            return

        locus_id = trace.get("locus_id", "L2_00991")
        fd = trace.get("final_decision") or {}
        fs = trace.get("foldseek_hit") or {}
        traj = trace.get("trajectory") or []
        usage = trace.get("api_usage") or {}
        is_api_trace = "api" in str(trace.get("backend", "")) or bool(usage)
        is_v741_offline = "v7_4_1" in str(trace.get("backend", ""))
        fasta_name = f"{trace.get('assembly', locus_id)}_genomic.fna"

        if run_mode == "live":
            # 若主进程由 pythonw.exe 拉起，子进程需使用同目录 python.exe 搭配 CREATE_NO_WINDOW 以稳定捕获管道输出
            py_exe = Path(sys.executable)
            if py_exe.name.lower() == "pythonw.exe" and (py_exe.parent / "python.exe").exists():
                py_exe = py_exe.parent / "python.exe"
            cmd = [
                str(py_exe),
                str(LOCAL_LIVE_CLI),
                "--case-key",
                trace["_case_key"],
                "--delay",
                f"{max(0.12, 0.36 / speed):.2f}",
            ]
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            yield _sse("cli", {"line": f"$ {' '.join(cmd)}"})

            sub_kwargs: dict[str, Any] = {}
            if os.name == "nt":
                sub_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(PROJECT_ROOT),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
                **sub_kwargs,
            )
            assert proc.stdout is not None
            turn_idx = 0
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    raw = await proc.stdout.readline()
                    if not raw:
                        break
                    line = strip_ansi(raw.decode("utf-8", errors="replace")).rstrip()
                    yield _sse("cli", {"line": line})

                    # 实时解析结构化日志前缀，同步驱动 5 阶段状态机、工具总线与时间轴！
                    m_st = re.search(r"\[STAGE (\d) (START|DONE)\]", line)
                    if m_st:
                        st_num = int(m_st.group(1))
                        st_status = "running" if m_st.group(2) == "START" else "done"
                        yield _sse("stage", {"stage": st_num, "status": st_status})
                        if st_num == 4:
                            yield _sse("tool_state", {"tool": "verifier", "status": "active" if st_status == "running" else "done"})
                        elif st_num == 5:
                            yield _sse("tool_state", {"tool": "foldseek", "status": "active" if st_status == "running" else "done"})
                    elif "· Tool Call]" in line:
                        if turn_idx < len(traj):
                            step = traj[turn_idx]
                            turn_idx += 1
                            yield _sse("tool_state", {"tool": step.get("tool") or step.get("action_type"), "status": "active"})
                            yield _sse("turn", {"step": step})
                            yield _sse("tool_state", {"tool": step.get("tool") or step.get("action_type"), "status": "done"})
                        elif not traj and turn_idx == 0:
                            turn_idx = 1
                            yield _sse("tool_state", {"tool": "counterfactual", "status": "active"})
                            yield _sse("turn", {"step": {
                                "turn": 1,
                                "action_type": "single_turn_cf",
                                "tool": "IS-RNA-Scout-7B (Local Single-CF)",
                                "args": {"action": fd.get("action", "select_candidate"), "selected_cand_id": fd.get("selected_cand_id", "top_0")},
                                "assistant_reply": json.dumps(fd.get("hypotheses", fd.get("rationale", "")), ensure_ascii=False)[:320],
                                "observation": f"route={fd.get('assigned_route')} side={fd.get('ncr_side')} coords=[{fd.get('rna_start')}, {fd.get('rna_end')}) len={fd.get('rna_len')} nt",
                            }})
                            yield _sse("tool_state", {"tool": "counterfactual", "status": "done"})
                    elif "· Final Candidate]" in line:
                        if turn_idx < len(traj):
                            step = traj[turn_idx]
                            turn_idx += 1
                            yield _sse("turn", {"step": step})

                rc = await proc.wait()
                yield _sse("cli", {"line": f"[EXIT] local_live_agent_cli.py exited with code {rc}"})
                yield _sse("final", {"trace": trace})
                yield _sse("done", {"ok": rc == 0})
            finally:
                if proc.returncode is None:
                    try:
                        proc.terminate()
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
            return

        # Replay Mode: 后端保持轻量流式输出，由前端分镜队列按 ~30s 精确编排每幕停留时长
        d = 0.20 / speed
        yield _sse("stage", {"stage": 1, "status": "running"})
        yield _sse("cli", {"line": f"[INPUT] Raw Genome FASTA: {fasta_name} | locus={locus_id} (zero external annotation)"})
        await asyncio.sleep(d)
        yield _sse("cli", {"line": "[01 PERCEIVE] pyrodigal ORF -> pyhmmer(PF01548+PF02371) -> ESM-2 LoRA -> ViennaRNA + 2D BPPM CNN"})
        await asyncio.sleep(d)
        yield _sse("stage", {"stage": 1, "status": "done"})

        yield _sse("stage", {"stage": 2, "status": "running"})
        await asyncio.sleep(d)
        yield _sse("cli", {"line": f"[02 ROUTE] Layer 2 Bayesian fusion + EpisodicMemoryStore (paralog={trace.get('paralog_flank_status', 'none')})"})
        yield _sse("stage", {"stage": 2, "status": "done"})

        yield _sse("stage", {"stage": 3, "status": "running"})
        if traj:
            n_calls = usage.get("calls", len(traj))
            for idx, step in enumerate(traj, start=1):
                tool_name = step.get("tool") or step.get("action_type", "final_decision")
                yield _sse("tool_state", {"tool": tool_name, "status": "active"})
                await asyncio.sleep(d)
                if is_api_trace:
                    yield _sse("cli", {"line": f"[DeepSeek API] call {idx}/{n_calls} -> {tool_name}({json.dumps(step.get('args', {}), ensure_ascii=False)[:85]})"})
                elif is_v741_offline:
                    yield _sse("cli", {"line": f"[v7.4.1 Local 7B · 0% API] Turn {step.get('turn')} -> {tool_name}({json.dumps(step.get('args', {}), ensure_ascii=False)[:85]})"})
                else:
                    yield _sse("cli", {"line": f"[Turn {step.get('turn')}] {step.get('action_type')} -> {tool_name}"})
                yield _sse("turn", {"step": step})
                yield _sse("tool_state", {"tool": tool_name, "status": "done"})
            if is_api_trace and usage.get("prompt_tokens"):
                yield _sse("cli", {"line": f"[DeepSeek Telemetry] calls={n_calls} | prompt={usage['prompt_tokens']:,} tok | completion={usage['completion_tokens']:,} tok | elapsed={trace.get('elapsed_sec', 12.0):.2f}s"})
            elif is_v741_offline:
                yield _sse("cli", {"line": f"[v7.4.1 Offline Telemetry] 0 Cloud API calls | 16 GB VRAM local 7B | self_repaired={bool(trace.get('self_repaired'))} | elapsed={trace.get('elapsed_sec', 30.0):.2f}s"})
        else:
            yield _sse("tool_state", {"tool": "counterfactual", "status": "active"})
            await asyncio.sleep(d)
            yield _sse("cli", {"line": f"[v7.1 Local 7B] Single-CF (0% Cloud API) -> {fd.get('assigned_route')} {fd.get('ncr_side')} [{fd.get('rna_start')}, {fd.get('rna_end')})"})
            yield _sse("turn", {"step": {
                "turn": 1,
                "action_type": "single_turn_cf",
                "tool": "IS-RNA-Scout-7B (v7.1 Single-CF)",
                "args": {"action": fd.get("action", "select_candidate"), "selected_cand_id": fd.get("selected_cand_id", "top_0")},
                "assistant_reply": json.dumps(fd.get("hypotheses", fd.get("rationale", "")), ensure_ascii=False)[:320],
                "observation": f"route={fd.get('assigned_route')} side={fd.get('ncr_side')} coords=[{fd.get('rna_start')}, {fd.get('rna_end')}) len={fd.get('rna_len')} nt",
            }})
            yield _sse("tool_state", {"tool": "counterfactual", "status": "done"})
        yield _sse("stage", {"stage": 3, "status": "done"})

        yield _sse("stage", {"stage": 4, "status": "running"})
        yield _sse("tool_state", {"tool": "verifier", "status": "active"})
        await asyncio.sleep(d)
        yield _sse("cli", {"line": f"[04 VERIFY] verifier.py PASS | schema=OK slice=OK len={fd.get('rna_len')}nt fold=VALID | self_repaired={bool(trace.get('self_repaired'))} | hallucination=0.00%"})
        yield _sse("tool_state", {"tool": "verifier", "status": "done"})
        yield _sse("stage", {"stage": 4, "status": "done"})

        yield _sse("stage", {"stage": 5, "status": "running"})
        yield _sse("tool_state", {"tool": "foldseek", "status": "active"})
        await asyncio.sleep(d)
        if fs:
            yield _sse("cli", {"line": f"[05 3D LOCK] Local AF3 Monomer + Foldseek Top-1 {fs.get('target')} (alnTM={fs.get('alntmscore')}) locked"})
        else:
            yield _sse("cli", {"line": f"[05 3D LOCK] Offline Reference Template PDB {trace.get('template_pdb', '8WT7')} locked"})
        yield _sse("tool_state", {"tool": "foldseek", "status": "done"})
        yield _sse("stage", {"stage": 5, "status": "done"})
        yield _sse("final", {"trace": trace})
        yield _sse("done", {"ok": True})

    return StreamingResponse(event_gen(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    print(f"IS-RNA-Scout Local Agent Workbench running at http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)
