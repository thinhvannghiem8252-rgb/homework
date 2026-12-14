#!/usr/bin/env python3
"""
IS-RNA-Scout v7.4.1 自动录制 1080p 高清演示视频并精确合成离线神经语音轨（MP4 · H.264 + AAC）。

用法：
  uv run --with playwright --with imageio-ffmpeg python workbench/record_demo_video.py --case 0
  uv run --with playwright --with imageio-ffmpeg python workbench/record_demo_video.py --case 3

原理（零外部视频编码器下载、帧级精准音画同步）：
1. 启动本地只读 FastAPI 后端（server.py）并利用本机 Microsoft Edge（开启 WebGL）加载工作台；
2. 通过 Chrome DevTools Protocol (Page.startScreencast) 以 1600x900 (16:9, JPEG Q94) 实时捕获每一帧画面及其精确时间戳；
3. 拦截页面 Audio.play() 精确记录每一幕离线 MP3 配音的触发时间戳与实际播放倍速；
4. 用 imageio-ffmpeg 内置 ffmpeg 将全部帧按真实帧间隔（concat demuxer）锐利 Lanczos 升采样至标准 1920x1080 Full HD (30fps, H.264 yuv420p, CRF 16)，并按毫秒级精确对齐混音为 AAC 192kbps 立体声轨，输出可直接导入剪映 / Premiere / DaVinci / PPT 的成品 MP4。
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

WB_DIR = Path(__file__).resolve().parent
AUDIO_DIR = WB_DIR / "static" / "audio"
OUT_DIR = WB_DIR / "demo_videos"


def get_media_duration(ffmpeg_exe: str, media_path: Path) -> float:
    proc = subprocess.run(
        [ffmpeg_exe, "-i", str(media_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        return 0.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def wait_server(url: str, timeout: float = 15.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"Backend server not ready at {url}")


def record_case(case_idx: int, port: int = 18794, theme: str = "light") -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    py_venv = WB_DIR / ".venv" / "Scripts" / "python.exe"
    py_exe = str(py_venv) if py_venv.exists() else sys.executable

    srv = subprocess.Popen(
        [py_exe, "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "error"],
        cwd=str(WB_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="isrna_cdp_rec_"))
    frames_dir = tmp_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    try:
        base_url = f"http://127.0.0.1:{port}"
        wait_server(f"{base_url}/api/cases")

        with urllib.request.urlopen(f"{base_url}/api/cases") as r:
            cases = json.loads(r.read().decode("utf-8"))["cases"]
        if case_idx < 0 or case_idx >= len(cases):
            raise ValueError(f"Invalid case_idx={case_idx}, total={len(cases)}")
        tr = cases[case_idx]
        locus = tr.get("locus_id", f"case_{case_idx}")
        route = (tr.get("final_decision") or {}).get("assigned_route", "IS110")

        print(f"[1/3] Launching Edge WebGL + CDP Screencast for Case [{case_idx + 1}] {locus} ({route}) ...")

        frame_records: list[tuple[Path, float]] = []
        audio_cues: list[dict] = []
        t_rec_end = 0.0

        with sync_playwright() as p:
            browser = p.chromium.launch(
                channel="msedge",
                headless=True,
                args=[
                    "--enable-webgl",
                    "--use-gl=angle",
                    "--autoplay-policy=no-user-gesture-required",
                    "--disable-background-timer-throttling",
                    "--disable-renderer-backgrounding",
                ],
            )
            context = browser.new_context(
                viewport={"width": 1600, "height": 900},
                device_scale_factor=1,
            )

            # 精确记录每次 Audio.play() 触发时的 Epoch 秒数与实际播放倍速
            context.add_init_script("""
                window.__REC_AUDIO_CUES = [];
                const _origPlay = HTMLMediaElement.prototype.play;
                HTMLMediaElement.prototype.play = function(...args) {
                    try {
                        if (this.src && this.src.includes('/static/audio/')) {
                            window.__REC_AUDIO_CUES.push({
                                src: this.src,
                                rate: this.playbackRate || 1.0,
                                wall_sec: Date.now() / 1000.0
                            });
                        }
                    } catch (_) {}
                    return _origPlay.apply(this, args);
                };
            """)

            page = context.new_page()
            page.goto(f"{base_url}/?case={case_idx}&stage=1", wait_until="networkidle")
            page.wait_for_selector("#btnRun:not([disabled])", timeout=15000)

            if theme == "dark":
                page.click("#btnTheme")
                page.wait_for_timeout(300)

            # 创建 CDP 会话，开启高质量实时帧流捕获（画面就绪后再启动，零白屏废帧！）
            cdp = context.new_cdp_session(page)
            frame_counter = [0]

            def on_frame(ev: dict) -> None:
                sid = ev["sessionId"]
                meta = ev.get("metadata") or {}
                ts = float(meta.get("timestamp") or time.time())
                idx = frame_counter[0]
                frame_counter[0] += 1
                fp = frames_dir / f"f_{idx:05d}.jpg"
                fp.write_bytes(base64.b64decode(ev["data"]))
                frame_records.append((fp, ts))
                try:
                    cdp.send("Page.screencastFrameAck", {"sessionId": sid})
                except Exception:
                    pass

            cdp.on("Page.screencastFrame", on_frame)
            cdp.send(
                "Page.startScreencast",
                {
                    "format": "jpeg",
                    "quality": 94,
                    "maxWidth": 1600,
                    "maxHeight": 900,
                    "everyNthFrame": 1,
                },
            )

            # 0.6s 干净开场封面
            page.wait_for_timeout(600)

            # 点击启动 30s 顺序聚焦演示 + 语音同步
            page.click("#btnRun")
            print("[2/3] Live ~30s run recording (WebGL 3D + SVG animations + voiceover cue sync) ...")

            page.wait_for_function(
                """() => {
                    const st = document.getElementById('cliStatus');
                    const btn = document.getElementById('btnRun');
                    return st && st.textContent.trim() === 'DONE' && btn && !btn.disabled;
                }""",
                timeout=90000,
            )

            # 尾幕停留 2.2s 充分展示旋转中的 3D 结构与 3D 空间标签
            page.wait_for_timeout(2200)
            t_rec_end = time.time()

            try:
                cdp.send("Page.stopScreencast")
            except Exception:
                pass

            audio_cues = page.evaluate("() => window.__REC_AUDIO_CUES")
            context.close()
            browser.close()

        if len(frame_records) < 10:
            raise RuntimeError(f"Too few CDP screencast frames captured: {len(frame_records)}")

        # 精确 30.000 fps 恒定帧率 (CFR) 重采样：确保成片总时长与每一幕音画零漂移！
        fps = 30
        t0 = frame_records[0][1]
        total_video_span = max(1.0, t_rec_end - t0)
        n_cfr = int(round(total_video_span * fps))
        cfr_dir = tmp_dir / "cfr"
        cfr_dir.mkdir(parents=True, exist_ok=True)

        j = 0
        n_raw = len(frame_records)
        for k in range(n_cfr):
            target_t = t0 + (k / fps)
            while j + 1 < n_raw and frame_records[j + 1][1] <= target_t:
                j += 1
            src_fp = frame_records[j][0]
            dst_fp = cfr_dir / f"cfr_{k:05d}.jpg"
            try:
                __import__("os").link(src_fp, dst_fp)
            except OSError:
                shutil.copy2(src_fp, dst_fp)

        print(f"[INFO] Captured {n_raw} raw frames -> resampled to {n_cfr} exact 30fps CFR frames ({n_cfr / fps:.2f}s), {len(audio_cues)} audio cues")

        # 帧级零误差音画对齐：直接以首帧时间戳 t0 为基准计算每段 MP3 延迟
        resolved_cues: list[tuple[Path, float, int]] = []
        for cue in audio_cues:
            url_path = urllib.parse.urlparse(cue["src"]).path
            fname = Path(url_path).name
            mp3_file = AUDIO_DIR / fname
            if not mp3_file.exists():
                continue
            offset_sec = max(0.0, float(cue["wall_sec"]) - t0)
            delay_ms = int(round(offset_sec * 1000))
            rate = float(cue.get("rate") or 1.22)
            resolved_cues.append((mp3_file, rate, delay_ms))
            print(f"  cue -> {fname} @ {offset_sec:.2f}s (rate={rate:.2f}x)")

        out_name = f"IS_RNA_Scout_v741_Demo_{locus}_{route}_1080p.mp4"
        out_mp4 = OUT_DIR / out_name

        print(f"[3/3] Encoding 1920x1080 30fps H.264 + synced AAC voiceover -> {out_mp4.name} ...")
        cmd = [ffmpeg_exe, "-y", "-framerate", str(fps), "-i", str(cfr_dir / "cfr_%05d.jpg")]
        for mp3_file, _, _ in resolved_cues:
            cmd.extend(["-i", str(mp3_file)])

        if resolved_cues:
            f_parts = []
            mix_labels = []
            for idx_c, (_, rate, delay_ms) in enumerate(resolved_cues, start=1):
                r_clamped = max(0.5, min(2.0, rate))
                f_parts.append(
                    f"[{idx_c}:a]aresample=44100,atempo={r_clamped:.3f},adelay={delay_ms}|{delay_ms},volume=1.10[a{idx_c}]"
                )
                mix_labels.append(f"[a{idx_c}]")
            f_parts.append(
                f"{''.join(mix_labels)}amix=inputs={len(resolved_cues)}:duration=longest:dropout_transition=0:normalize=0,alimiter=limit=0.95,apad[aout]"
            )
            cmd.extend([
                "-filter_complex", ";".join(f_parts),
                "-map", "0:v:0",
                "-map", "[aout]",
            ])
        else:
            cmd.extend(["-map", "0:v:0"])

        cmd.extend([
            "-vf", "scale=1920:1080:flags=lanczos",
            "-r", str(fps),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "16",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ])
        if resolved_cues:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2"])
        cmd.extend(["-shortest", str(out_mp4)])

        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
        if res.returncode != 0:
            print(res.stderr[-1500:])
            raise RuntimeError(f"ffmpeg failed with code {res.returncode}")

        final_dur = get_media_duration(ffmpeg_exe, out_mp4)
        size_mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"[DONE] Saved {out_mp4} ({size_mb:.2f} MB, {final_dur:.2f}s, 1920x1080 H.264 + AAC)")
        return out_mp4
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=3)
        except Exception:
            srv.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record IS-RNA-Scout 1080p narrated demo MP4")
    parser.add_argument("--case", type=int, default=0, help="Case index 0..5 (default: 0 = L2_00991)")
    parser.add_argument("--theme", choices=["light", "dark"], default="light", help="UI theme")
    parser.add_argument("--port", type=int, default=18794, help="Temporary localhost port")
    args = parser.parse_args()
    record_case(args.case, port=args.port, theme=args.theme)


if __name__ == "__main__":
    main()
