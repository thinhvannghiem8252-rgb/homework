#!/usr/bin/env python3
"""
IS-RNA-Scout 本地 Windows 独立桌面客户端（基于 pywebview + Edge WebView2）。

修复与特性：
- 兼容 Windows pythonw.exe 无控制台启动（自动将 None stdout/stderr 重定向至 desktop_app.log，
  并关闭 uvicorn 默认 tty 彩色日志，根除 AttributeError: 'NoneType' object has no attribute 'isatty'）；
- 独立原生 Windows 桌面窗口（无浏览器地址栏、无标签页、无黑框）；
- 后台线程自动拉起本地 FastAPI 离线服务，关闭窗口即自动退出；
- 异常时弹出原生 Windows 提示框，绝不静默闪退。
"""
from __future__ import annotations

import ctypes
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

WB_DIR = Path(__file__).resolve().parent
LOG_FILE = WB_DIR / "desktop_app.log"

# 关键修复：Windows 下 pythonw.exe 启动时 sys.stdout/sys.stderr 为 None，必须先接管到 UTF-8 日志文件
if sys.stdout is None or sys.stderr is None:
    _log_fh = open(LOG_FILE, "w", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_fh  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = _log_fh  # type: ignore[assignment]

if str(WB_DIR) not in sys.path:
    sys.path.insert(0, str(WB_DIR))

import uvicorn  # noqa: E402
from server import app  # noqa: E402


def show_error_dialog(title: str, message: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
    except Exception:
        pass


def find_free_port(preferred: int = 18765) -> int:
    for port in (preferred, 18766, 18767, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return 18768


def wait_server_ready(url: str, timeout: float = 12.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def launch_app_window_fallback(url: str) -> bool:
    """若系统无 WebView2，则使用系统自带 Edge/Chrome 的 --app 无边框独立桌面应用窗口兜底。"""
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    for exe in candidates:
        if exe.exists():
            proc = subprocess.Popen([str(exe), f"--app={url}", "--window-size=1480,880"])
            proc.wait()
            return True
    return False


def main() -> None:
    port = int(os.environ.get("IS_RNA_SCOUT_PORT", "0")) or find_free_port()
    url = f"http://127.0.0.1:{port}"

    # 关键修复：log_config=None 彻底避免 uvicorn 在 pythonw.exe 下调用 sys.stdout.isatty() 崩溃
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()

    if not wait_server_ready(f"{url}/api/cases"):
        msg = f"本地后端服务启动超时（{url}）。请检查 {LOG_FILE}。"
        print(f"[ERROR] {msg}", flush=True)
        show_error_dialog("IS-RNA-Scout 启动失败", msg)
        sys.exit(1)

    print(f"[IS-RNA-Scout Desktop] Native workstation ready -> {url}", flush=True)

    try:
        import webview

        win = webview.create_window(
            title="IS-RNA-Scout v7.4.1 — Bio-AI Agent Desktop Workstation",
            url=url,
            width=1480,
            height=900,
            min_size=(1160, 720),
            resizable=True,
            background_color="#F4F7FB",
        )

        def _ensure_visible() -> None:
            try:
                time.sleep(0.35)
                win.show()
                win.restore()
            except Exception:
                pass

        webview.start(func=_ensure_visible, debug=False)
    except Exception as exc:
        print(f"[WARN] pywebview unavailable ({exc}); switching to native --app desktop window.", flush=True)
        traceback.print_exc()
        if not launch_app_window_fallback(url):
            show_error_dialog("IS-RNA-Scout 窗口启动失败", f"pywebview 与 Edge --app 均未能启动：\n{exc}")
    finally:
        server.should_exit = True
        time.sleep(0.15)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        show_error_dialog("IS-RNA-Scout 桌面端异常", f"启动时发生错误（日志见 {LOG_FILE}）：\n\n{err[:800]}")
        sys.exit(1)
