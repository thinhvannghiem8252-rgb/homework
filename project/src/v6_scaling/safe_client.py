"""
IS-RNA-Scout v6.0 防 429 安全 API 客户端与断点续传工具。
严格复用 .env 中的 GENAI_API_KEY / DEEPSEEK_API_KEY，禁止记录任何明文密钥。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

DEFAULT_GENAI_URL = "https://genaiapi.shanghaitech.edu.cn/api/v1/start"
DEFAULT_GENAI_MODEL = "deepseek-pro"


def load_done_ids(jsonl_path: str | Path, id_key: str = "locus_id") -> set[str]:
    """读取已完成落盘的记录 ID 集合，支持跨重启断点续传。"""
    p = Path(jsonl_path)
    done: set[str] = set()
    if not p.exists():
        return done
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if id_key in obj and obj[id_key] is not None:
                    done.add(str(obj[id_key]))
            except Exception:
                continue
    return done


def append_jsonl(jsonl_path: str | Path, record: dict[str, Any]) -> None:
    """以 UTF-8 追加单条 JSONL 并强制 flush + fsync，防止意外断电丢行。"""
    p = Path(jsonl_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with p.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


class SafeDeepSeekClient:
    """
    单线程强制节流 + 指数退避重试的 DeepSeek 云端客户端（防 429 / 502 / 503 / 超时）。
    """

    def __init__(
        self,
        model: str = DEFAULT_GENAI_MODEL,
        api_url: str = DEFAULT_GENAI_URL,
        min_interval: float = 2.2,
        timeout: float = 90.0,
        max_retries: int = 6,
    ):
        if load_dotenv is not None:
            load_dotenv()
        self.api_key = os.getenv("GENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise RuntimeError("未检测到 GENAI_API_KEY（或 DEEPSEEK_API_KEY）环境变量，请检查 .env。")
        self.model = model
        self.api_url = api_url
        self.min_interval = float(min_interval)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)

        self._lock = threading.Lock()
        self._last_call_ts = 0.0
        self.total_calls = 0
        self.total_retries = 0
        self.total_429 = 0
        self.total_latency_sec = 0.0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def _pace(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_call_ts
        if self._last_call_ts > 0 and elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call_ts = time.monotonic()

    def chat_with_meta(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> dict[str, Any]:
        """发送单次请求并返回文本 + token/耗时/重试元数据。"""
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

        last_err: Exception | None = None
        retries_used = 0
        for attempt in range(self.max_retries):
            with self._lock:
                self._pace()
                t0 = time.perf_counter()
                try:
                    resp = requests.post(
                        self.api_url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout,
                    )
                    dt = time.perf_counter() - t0
                except requests.RequestException as exc:
                    last_err = exc
                    retries_used += 1
                    self.total_retries += 1
                    backoff = min(48.0, (2.0 ** (attempt + 1)) * 2.0)
                    time.sleep(backoff)
                    continue

            if resp.status_code in (429, 500, 502, 503, 504):
                if resp.status_code == 429:
                    self.total_429 += 1
                retries_used += 1
                self.total_retries += 1
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    backoff = max(float(retry_after), 4.0)
                else:
                    backoff = min(60.0, (2.0 ** (attempt + 1)) * 2.0)
                time.sleep(backoff)
                continue

            if resp.status_code >= 400:
                raise RuntimeError(f"GenAI API 不可重试错误 HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            choices = data.get("choices") or data.get("data", {}).get("choices") or []
            if not choices:
                last_err = RuntimeError(f"GenAI API 响应缺少 choices: {str(data)[:240]}")
                retries_used += 1
                self.total_retries += 1
                time.sleep(min(30.0, 4.0 * (attempt + 1)))
                continue

            first = choices[0]
            if isinstance(first.get("message"), dict):
                content = first["message"].get("content") or ""
                reasoning = first["message"].get("reasoning_content")
            else:
                content = first.get("content") or ""
                reasoning = first.get("reasoning_content")

            if reasoning and "<think>" not in content:
                full_text = f"<think>\n{reasoning}\n</think>\n{content}"
            else:
                full_text = content

            usage = data.get("usage") or data.get("data", {}).get("usage") or {}
            p_tok = int(usage.get("prompt_tokens", 0) or 0)
            c_tok = int(usage.get("completion_tokens", 0) or 0)

            self.total_calls += 1
            self.total_latency_sec += dt
            self.total_prompt_tokens += p_tok
            self.total_completion_tokens += c_tok

            return {
                "text": full_text,
                "content_only": content,
                "reasoning": reasoning or "",
                "latency_sec": round(dt, 4),
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "retries": retries_used,
            }

        raise RuntimeError(f"SafeDeepSeekClient 达到最大重试次数 ({self.max_retries})：{last_err}")

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> str:
        return self.chat_with_meta(messages, temperature=temperature, max_tokens=max_tokens)["text"]

    def stats(self) -> dict[str, Any]:
        avg_lat = self.total_latency_sec / max(self.total_calls, 1)
        return {
            "total_calls": self.total_calls,
            "total_retries": self.total_retries,
            "total_429": self.total_429,
            "total_latency_sec": round(self.total_latency_sec, 2),
            "avg_latency_sec": round(avg_lat, 3),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
        }
