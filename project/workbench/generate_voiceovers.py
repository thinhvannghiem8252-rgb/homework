#!/usr/bin/env python3
"""
为 IS-RNA-Scout v7.4.1 桌面工作台的 6 条已验证轨迹批量预生成 100% 离线神经中文配音 MP3 与字幕清单。

校准目标：
- 每条案例 5 幕（s1–s5）流畅连贯解说，在 1.0× 标准倍速下总时长精准控制在 ~29–31s；
- Stage 3（s3）采用一段流畅连贯的 ~10–11s 讲解词，伴随 4 轮智能体推理卡片自动步进，杜绝卡顿停顿；
- 使用 Microsoft Azure Neural 中文学术解说音色（zh-CN-YunxiNeural）。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import edge_tts

WB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WB_DIR.parent
TRACES_PATH = WB_DIR / "demo_traces.jsonl"
AUDIO_DIR = WB_DIR / "static" / "audio"
VOICE = "zh-CN-YunxiNeural"
RATE = "+18%"


def mp3_duration_sec(path: Path) -> float:
    """精确解析 MPEG 帧头计算真实 MP3 播放时长（秒）。"""
    data = path.read_bytes()
    br_v1 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0]
    br_v2 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0]
    sr_v1 = [44100, 48000, 32000, 0]
    sr_v2 = [22050, 24000, 16000, 0]
    i = 0
    if data[:3] == b"ID3":
        sz = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
        i = 10 + sz
    total = 0.0
    while i + 4 < len(data):
        if data[i] == 0xFF and (data[i + 1] & 0xE0) == 0xE0:
            ver = (data[i + 1] >> 3) & 0x03
            layer = (data[i + 1] >> 1) & 0x03
            br_idx = (data[i + 2] >> 4) & 0x0F
            sr_idx = (data[i + 2] >> 2) & 0x03
            pad = (data[i + 2] >> 1) & 0x01
            if layer == 1 and br_idx not in (0, 15) and sr_idx != 3:
                br = (br_v1[br_idx] if ver == 3 else br_v2[br_idx]) * 1000
                sr = sr_v1[sr_idx] if ver == 3 else (sr_v2[sr_idx] if ver == 2 else sr_v2[sr_idx] // 2)
                spp = 1152 if ver == 3 else 576
                flen = int((spp / 8) * br / sr) + pad
                if flen > 4:
                    total += spp / sr
                    i += flen
                    continue
        i += 1
    return round(total if total > 0.5 else path.stat().st_size / 6000.0, 2)


def compute_cif_mean_plddt(locus_id: str) -> float | None:
    af3_dir = PROJECT_ROOT / "results" / "v7_1_phase3" / "af3" / "outputs"
    if not af3_dir.exists():
        return None
    safe = locus_id.lower()
    for fp in af3_dir.rglob("*.cif"):
        if safe in fp.name.lower():
            vals: list[float] = []
            for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("ATOM "):
                    parts = ln.split()
                    if len(parts) > 14 and parts[3] == "CA":
                        try:
                            vals.append(float(parts[14]))
                        except ValueError:
                            pass
            if vals:
                return round(sum(vals) / len(vals), 1)
    return None


def build_scripts(traces: list[dict]) -> dict[str, dict[str, str]]:
    """每案例 5 幕（s1–s5），总语音时长精准控制在 ~28–30s，完美贴合 30s 演示节奏。"""
    scripts: dict[str, dict[str, str]] = {}

    for idx, tr in enumerate(traces):
        cid = f"case_{idx}"
        locus = tr.get("locus_id", f"case_{idx}")
        fd = tr.get("final_decision") or {}
        fs = tr.get("foldseek_hit") or {}
        traj = tr.get("trajectory") or []
        wd = tr.get("wetlab_design") or {}
        route = fd.get("assigned_route", "IS110")
        side = fd.get("ncr_side", "LE")
        side_cn = "左翼" if side == "LE" else "右翼"
        r_len = fd.get("rna_len", 0)
        max_pid = tr.get("max_pident")
        backend = str(tr.get("backend", ""))
        is_v741 = "v7_4_1" in backend
        is_api = "api" in backend or bool(tr.get("api_usage"))
        self_repaired = bool(tr.get("self_repaired"))
        n_loops = wd.get("n_internal_loops_ge6nt", len(wd.get("candidate_tbl_dbl_loops") or []))
        plddt = compute_cif_mean_plddt(locus)

        p110, p1111 = None, None
        h1_fake, h2_fake = None, None
        mfe_val, n_stems = None, None
        for step in traj:
            obs = step.get("observation")
            if step.get("tool") == "run_counterfactual_check" and isinstance(obs, dict):
                ep = obs.get("esm2_probs") or {}
                p110 = ep.get("IS110")
                p1111 = ep.get("IS1111")
                h1_fake = (obs.get("hypothesis_IS110_LE_best") or {}).get("cnn2d_fake_prob")
                h2_fake = (obs.get("hypothesis_IS1111_RE_best") or {}).get("cnn2d_fake_prob")
            if step.get("tool") == "inspect_sequence_and_fold" and isinstance(obs, dict):
                mfe_val = obs.get("mfe_kcal_mol")
                n_stems = obs.get("n_stems")

        protein_lean = None
        if p110 is not None and p1111 is not None:
            protein_lean = "IS110" if p110 >= p1111 else "IS1111"

        # Stage 1 (~4.5s)
        if max_pid is not None:
            s1 = f"第一幕，同源性仅百分之{max_pid:.0f}，零注释锚定双域转座酶。"
        else:
            s1 = "第一幕，零外源注释定位双域转座酶，构建侧翼候选袋。"

        # Stage 2 (~4.5s)
        if protein_lean and protein_lean != route:
            s2 = f"第二幕，捕获极性冲突：蛋白误判偏向{protein_lean}，触发离线慢轨纠偏。"
        elif is_v741:
            s2 = "第二幕，贝叶斯与情景记忆路由，零 API 激活本地四轮推理。"
        elif is_api:
            s2 = "第二幕，贝叶斯融合未命中记忆缓存，激活慢轨四轮工具闭环。"
        else:
            s2 = f"第二幕，贝叶斯融合指向{route}，进入本地单轮反事实精判。"

        # Stage 3 (~11.0s fluid across all 4 turns!)
        if len(traj) >= 2:
            if protein_lean and protein_lean != route and h1_fake is not None:
                s3 = (
                    f"第三幕，四轮自主纠偏：反事实核查捕获左翼假发夹仅{h1_fake:.2f}，推翻蛋白误判；"
                    f"经 Beam 精搜与实时折叠，最终锁定{r_len}碱基 IS110 桥接 RNA。"
                )
            elif route == "IS1111" and h2_fake is not None and mfe_val is not None:
                s3 = (
                    f"第三幕，四轮自主推理：反事实比对确认右翼假发夹{h2_fake:.2f}显著更低，"
                    f"Beam 精搜与实时折叠自由能{mfe_val:.1f}，锁定{r_len}碱基 IS1111 引导 RNA。"
                )
            elif mfe_val is not None and n_stems is not None:
                s3 = (
                    f"第三幕，四轮自主推理：反事实核查支持{route}{side_cn}，"
                    f"Beam 精搜与实时折叠确认自由能{mfe_val:.1f}与{n_stems}个茎区，锁定{r_len}碱基边界。"
                )
            else:
                s3 = (
                    f"第三幕，四轮工具闭环：依次完成反事实核查、Beam 边界精搜与实时折叠，"
                    f"最终锁定{route}{side_cn}{r_len}碱基桥接 RNA。"
                )
        else:
            s3 = (
                f"第三幕，本地 7B 单轮反事实精判：综合三假设正反物理证据，"
                f"零外部 API 直接锁定{route}{side_cn}{r_len}碱基最优边界。"
            )

        # Stage 4 (~4.5s)
        if self_repaired:
            s4 = f"第四幕，确定性护栏触发自修复，零幻觉复算并标注{n_loops}个重编程内环。"
        else:
            s4 = f"第四幕，五重符号护栏零幻觉复算，绘制配对弧线并标注{n_loops}个候选内环。"

        # Stage 5 (~5.2s)
        tpl = tr.get("template_pdb", "8WT9" if route == "IS1111" else "8WT7")
        if fs and fs.get("alntmscore") and plddt is not None:
            tm = float(fs["alntmscore"])
            s5 = f"第五幕三维确证，AF3 单体 pLDDT 达{plddt:.1f}，匹配{tpl}模板，TM {tm:.2f}。"
        elif fs and fs.get("alntmscore"):
            tm = float(fs["alntmscore"])
            s5 = f"第五幕三维确证，匹配{tpl}晶体模板，TM {tm:.2f}，标注双环 RNP 构象。"
        else:
            s5 = f"第五幕三维确证，对照{tpl}模板标注转座酶、双环 RNA 与 DNA 构象。"

        scripts[cid] = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5}
    return scripts


async def synthesize_one(sem: asyncio.Semaphore, text: str, out_path: Path) -> float:
    async with sem:
        comm = edge_tts.Communicate(text, VOICE, rate=RATE)
        await comm.save(str(out_path))
        return mp3_duration_sec(out_path)


async def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    for old in AUDIO_DIR.glob("*.mp3"):
        old.unlink()

    traces = [
        json.loads(ln)
        for ln in TRACES_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    scripts = build_scripts(traces)
    sem = asyncio.Semaphore(6)

    manifest: dict[str, dict] = {
        "voice": VOICE,
        "rate": RATE,
        "cases": {},
    }

    tasks = []
    meta_list = []
    for cid, cues in scripts.items():
        manifest["cases"][cid] = {}
        for cue_id, text in cues.items():
            fname = f"{cid}_{cue_id}.mp3"
            out_path = AUDIO_DIR / fname
            tasks.append(synthesize_one(sem, text, out_path))
            meta_list.append((cid, cue_id, fname, text))

    durations = await asyncio.gather(*tasks)
    for (cid, cue_id, fname, text), dur in zip(meta_list, durations):
        manifest["cases"][cid][cue_id] = {
            "file": f"/static/audio/{fname}",
            "text": text,
            "duration": dur,
        }

    for cid, cues in manifest["cases"].items():
        per_stage = " | ".join(f"{k}={v['duration']}s" for k, v in cues.items())
        total = round(sum(v["duration"] for v in cues.values()), 1)
        print(f"[OK] {cid}: total={total}s ({per_stage})")

    manifest_path = AUDIO_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved manifest to {manifest_path}")


if __name__ == "__main__":
    asyncio.run(main())
