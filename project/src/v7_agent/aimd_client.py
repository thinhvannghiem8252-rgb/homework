"""
AIMD 自适应限流 + 零丢弃熔断 DeepSeek API 客户端（IS-RNA-Scout v7.4 守护版）。

核心工程改进（修复 #1 并对比 SafeDeepSeekClient）：
1. 默认网关严格对齐学校实测接口 `https://genaiapi.shanghaitech.edu.cn/api/v1/start` 与 `deepseek-pro`，
   自动加载仓库根目录 `.env` 中的 `GENAI_API_KEY` / `DEEPSEEK_API_KEY`，严禁记录明文密钥；
2. 将「发包槽位预约锁」与「requests.post 网络 I/O」彻底解耦，支持 workers=2~3 稳定并发而不串行阻塞；
3. AIMD（加性增、乘性减）动态调速：连续 20 次 200 OK 缓慢缩短间隔，遇任意 HTTP 429 立即间隔翻倍并解析 Retry-After；
4. 零丢弃异常契约：超过单次最大重试后抛出 RetryableRateLimitError，由 SQLite 守护队列推迟重试，绝不跳过任何位点。
"""

from __future__ import annotations

import os
import random
import threading
import time
from pathlib import Path
from typing import Any

import requests

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

# 对齐 src/v6_scaling/safe_client.py 的学校实测网关默认配置
DEFAULT_GENAI_URL = os.getenv(
    "GENAI_API_URL", "https://genaiapi.shanghaitech.edu.cn/api/v1/start"
)
DEFAULT_GENAI_MODEL = os.getenv("GENAI_MODEL", "deepseek-pro")
REPO_ROOT = Path(__file__).resolve().parents[2]


class RetryableRateLimitError(RuntimeError):
    """触发网关持久限流或临时网络故障，交由 SQLite 守护队列延迟重试（严禁丢弃任务）。"""

    def __init__(self, message: str, retry_after_sec: float = 30.0):
        super().__init__(message)
        self.retry_after_sec = float(retry_after_sec)


class AIMDAdaptiveClient:
    """线程安全的 AIMD 令牌桶客户端，支持实时 Token 计量与零丢弃稳跑。"""

    def __init__(
        self,
        model: str | None = None,
        api_url: str | None = None,
        init_interval: float = 2.2,
        min_interval: float = 1.4,
        max_interval: float = 6.0,
        timeout: float = 120.0,
        max_retries: int = 8,
        api_key: str | None = None,
    ):
        if load_dotenv is not None:
            env_path = REPO_ROOT / ".env"
            if env_path.exists():
                load_dotenv(env_path)
            else:
                load_dotenv()

        self.api_key = (
            api_key
            or os.getenv("GENAI_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
        )
        self.model = model or os.getenv("GENAI_MODEL") or DEFAULT_GENAI_MODEL
        self.api_url = api_url or os.getenv("GENAI_API_URL") or DEFAULT_GENAI_URL
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)

        # AIMD 节流状态（仅在计算预约发包时间戳时短暂持锁，不包裹网络请求）
        self._pace_lock = threading.Lock()
        self.current_interval = float(init_interval)
        self.min_interval = float(min_interval)
        self.max_interval = float(max_interval)
        self._next_allowed_ts = 0.0
        self._ok_streak = 0

        # 实时 Token 与限流统计
        self._stat_lock = threading.Lock()
        self.total_calls = 0
        self.total_429 = 0
        self.total_retries = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def _acquire_slot(self) -> None:
        """非阻塞 I/O 的发包槽位预约：仅在计算等待时间时持锁。"""
        with self._pace_lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed_ts)
            self._next_allowed_ts = scheduled + self.current_interval
            wait_sec = scheduled - now
        if wait_sec > 0:
            time.sleep(wait_sec)

    def _on_success(self) -> None:
        """加性提速：连续 6 次成功请求后缩短 0.25s 间隔，避免瞬时 429 后长期卡死在低速档。"""
        with self._pace_lock:
            self._ok_streak += 1
            if self._ok_streak >= 6:
                self._ok_streak = 0
                self.current_interval = max(
                    self.min_interval, round(self.current_interval - 0.25, 3)
                )

    def _on_rate_limit(self, retry_after: float | None = None) -> float:
        """温和乘性降速（上限 max_interval）+ 单次全局冷却窗口，避免把稳态间隔永久锁死在 30s。"""
        with self._pace_lock:
            self._ok_streak = 0
            self.current_interval = min(
                self.max_interval, round(max(self.current_interval * 1.4, 2.0), 3)
            )
            cooldown = max(retry_after or 0.0, 12.0)
            jitter = random.uniform(0.5, 2.5)
            sleep_sec = min(45.0, cooldown + jitter)
            self._next_allowed_ts = max(
                self._next_allowed_ts, time.monotonic() + sleep_sec
            )
            return sleep_sec

    def _parse_retry_after(self, resp: requests.Response) -> float | None:
        raw = resp.headers.get("Retry-After")
        if not raw:
            return None
        try:
            return max(1.0, float(raw))
        except ValueError:
            return None

    def chat_with_meta(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("未检测到 GENAI_API_KEY 或 DEEPSEEK_API_KEY 环境变量，请检查 .env。")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }

        last_err = ""
        for attempt in range(self.max_retries):
            self._acquire_slot()
            t0 = time.perf_counter()
            try:
                resp = requests.post(
                    self.api_url, headers=headers, json=payload, timeout=self.timeout
                )
            except requests.RequestException as exc:
                last_err = f"network_error: {exc}"
                with self._stat_lock:
                    self.total_retries += 1
                time.sleep(min(45.0, (2.0 ** (attempt + 1)) + random.uniform(0.2, 1.5)))
                continue

            dt = time.perf_counter() - t0
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    choice = data["choices"][0]["message"]
                except Exception as exc:
                    last_err = f"bad_json_200: {exc} ({resp.text[:160]})"
                    with self._stat_lock:
                        self.total_retries += 1
                    time.sleep(min(15.0, 2.0 * (attempt + 1)))
                    continue
                text = choice.get("content") or ""
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens", 0))
                ct = int(usage.get("completion_tokens", 0))
                self._on_success()
                with self._stat_lock:
                    self.total_calls += 1
                    self.total_prompt_tokens += pt
                    self.total_completion_tokens += ct
                return {
                    "text": text,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                    "latency_sec": round(dt, 3),
                    "retries": attempt,
                    "current_interval": self.current_interval,
                }

            if resp.status_code in (429, 500, 502, 503, 504):
                ra = self._parse_retry_after(resp)
                self._on_rate_limit(ra)
                last_err = f"http_{resp.status_code}: {resp.text[:200]}"
                with self._stat_lock:
                    self.total_retries += 1
                    if resp.status_code == 429:
                        self.total_429 += 1
                # 全局冷却窗口已写入 _next_allowed_ts，下轮循环由 _acquire_slot() 统一等待，避免双重 sleep
                continue

            raise RuntimeError(
                f"Non-retryable API error HTTP {resp.status_code}: {resp.text[:300]}"
            )

        raise RetryableRateLimitError(
            f"Exceeded {self.max_retries} retries ({last_err})",
            retry_after_sec=min(120.0, self.current_interval * 3.0),
        )

    def make_llm_callable(
        self,
        temperature: float = 0.2,
        max_tokens: int = 1000,
        token_acc: dict[str, int] | None = None,
    ):
        """生成与 run_guarded_react_locus 兼容的 llm_call(messages) -> str 闭包，并累计真实 Token。"""

        def _call(messages: list[dict[str, str]]) -> str:
            meta = self.chat_with_meta(
                messages, temperature=temperature, max_tokens=max_tokens
            )
            if token_acc is not None:
                token_acc["prompt_tokens"] = (
                    token_acc.get("prompt_tokens", 0) + meta["prompt_tokens"]
                )
                token_acc["completion_tokens"] = (
                    token_acc.get("completion_tokens", 0) + meta["completion_tokens"]
                )
                token_acc["calls"] = token_acc.get("calls", 0) + 1
            return meta["text"]

        return _call

    def stats(self) -> dict[str, Any]:
        with self._stat_lock:
            return {
                "total_calls": self.total_calls,
                "total_429": self.total_429,
                "total_retries": self.total_retries,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
                "current_interval_sec": self.current_interval,
            }
