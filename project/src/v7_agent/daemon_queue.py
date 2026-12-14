"""
SQLite WAL 模式幂等任务队列（IS-RNA-Scout v7.4 多阶段守护调度底座）。

特性：
- 严格幂等键 task_id（如 f"{stage}::{locus_id}::k{rollout_k}"），重启/断网/SSH 断开自动续跑；
- 租约回收（reclaim_stale_leases）：进程异常退出后，超时 RUNNING 任务自动回退 PENDING；
- 永久延迟重试：遇 RetryableRateLimitError 仅推后 next_retry_at，绝不跳过任何位点；
- 内置全局 Token 预算追踪，支持按预算软停与全量 JSONL 导出。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    locus_id TEXT NOT NULL,
    rollout_k INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    attempts INTEGER NOT NULL DEFAULT 0,
    next_retry_at REAL NOT NULL DEFAULT 0.0,
    leased_at REAL NOT NULL DEFAULT 0.0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    error_msg TEXT,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tasks_stage_status
    ON tasks(stage, status, next_retry_at);
"""


class SQLiteStageQueue:
    """线程安全的分阶段断点续传队列。"""

    def __init__(self, db_path: str | Path, lease_timeout_sec: float = 600.0):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lease_timeout_sec = float(lease_timeout_sec)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def enqueue_many(self, items: list[dict[str, Any]]) -> int:
        """幂等入队：已存在的 task_id 自动忽略（INSERT OR IGNORE）。"""
        now = time.time()
        rows = [
            (
                str(it["task_id"]),
                str(it["stage"]),
                str(it["locus_id"]),
                int(it.get("rollout_k", 0)),
                json.dumps(it.get("payload", {}), ensure_ascii=False),
                now,
            )
            for it in items
        ]
        with self._lock:
            cur = self._conn.executemany(
                """
                INSERT OR IGNORE INTO tasks
                    (task_id, stage, locus_id, rollout_k, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
            return cur.rowcount

    def reclaim_stale_leases(self, stage: str | None = None) -> int:
        """回收因进程崩溃滞留在 RUNNING 状态的任务。"""
        cutoff = time.time() - self.lease_timeout_sec
        with self._lock:
            if stage:
                cur = self._conn.execute(
                    """
                    UPDATE tasks
                    SET status='PENDING', leased_at=0.0, updated_at=?
                    WHERE stage=? AND status='RUNNING' AND leased_at < ?
                    """,
                    (time.time(), stage, cutoff),
                )
            else:
                cur = self._conn.execute(
                    """
                    UPDATE tasks
                    SET status='PENDING', leased_at=0.0, updated_at=?
                    WHERE status='RUNNING' AND leased_at < ?
                    """,
                    (time.time(), cutoff),
                )
            self._conn.commit()
            return cur.rowcount

    def reset_failed_to_pending(self, stage: str) -> int:
        """运维辅助：修复瞬时 bug 后将某阶段 FAILED 任务安全重置为 PENDING。"""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE tasks
                SET status='PENDING', next_retry_at=0.0, leased_at=0.0, updated_at=?
                WHERE stage=? AND status='FAILED'
                """,
                (now, stage),
            )
            self._conn.commit()
            return cur.rowcount

    def lease_next(self, stage: str) -> dict[str, Any] | None:
        """原子领取一条可执行任务（status='PENDING' 且到达重试时间）。"""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT task_id, stage, locus_id, rollout_k, payload_json, attempts
                FROM tasks
                WHERE stage=? AND status='PENDING' AND next_retry_at <= ?
                ORDER BY attempts ASC, rollout_k ASC, locus_id ASC
                LIMIT 1
                """,
                (stage, now),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                """
                UPDATE tasks
                SET status='RUNNING', attempts=attempts+1, leased_at=?, updated_at=?
                WHERE task_id=?
                """,
                (now, now, row["task_id"]),
            )
            self._conn.commit()
            return {
                "task_id": row["task_id"],
                "stage": row["stage"],
                "locus_id": row["locus_id"],
                "rollout_k": int(row["rollout_k"]),
                "payload": json.loads(row["payload_json"]),
                "attempts": int(row["attempts"]) + 1,
            }

    def mark_done(
        self,
        task_id: str,
        result: dict[str, Any],
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE tasks
                SET status='DONE',
                    prompt_tokens=?,
                    completion_tokens=?,
                    result_json=?,
                    error_msg=NULL,
                    updated_at=?
                WHERE task_id=?
                """,
                (
                    int(prompt_tokens),
                    int(completion_tokens),
                    json.dumps(result, ensure_ascii=False),
                    now,
                    task_id,
                ),
            )
            self._conn.commit()

    def mark_retry(self, task_id: str, error_msg: str, delay_sec: float = 30.0) -> None:
        """限流或临时错误时回退 PENDING 并推迟执行，绝不永久丢弃。"""
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE tasks
                SET status='PENDING',
                    next_retry_at=?,
                    leased_at=0.0,
                    error_msg=?,
                    updated_at=?
                WHERE task_id=?
                """,
                (now + float(delay_sec), str(error_msg)[:500], now, task_id),
            )
            self._conn.commit()

    def mark_failed_permanent(self, task_id: str, error_msg: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE tasks
                SET status='FAILED', error_msg=?, updated_at=?
                WHERE task_id=?
                """,
                (str(error_msg)[:500], now, task_id),
            )
            self._conn.commit()

    def next_pending_wait_sec(self, stage: str) -> float | None:
        """若当前无立即就绪任务，返回距离下一条冷却结束的秒数；无剩余任务则返回 None。"""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT MIN(next_retry_at) AS min_ts
                FROM tasks
                WHERE stage=? AND status='PENDING'
                """,
                (stage,),
            ).fetchone()
            if row is None or row["min_ts"] is None:
                return None
            return max(0.2, float(row["min_ts"]) - time.time())

    def total_tokens_used(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tot FROM tasks"
            ).fetchone()
            return int(row["tot"])

    def stage_summary(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT stage,
                       COUNT(*) AS total,
                       SUM(CASE WHEN status='DONE' THEN 1 ELSE 0 END) AS done,
                       SUM(CASE WHEN status='PENDING' THEN 1 ELSE 0 END) AS pending,
                       SUM(CASE WHEN status='RUNNING' THEN 1 ELSE 0 END) AS running,
                       SUM(CASE WHEN status='FAILED' THEN 1 ELSE 0 END) AS failed,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens
                FROM tasks
                GROUP BY stage
                ORDER BY stage
                """
            ).fetchall()
            out: dict[str, dict[str, Any]] = {}
            for r in rows:
                pt, ct = int(r["prompt_tokens"]), int(r["completion_tokens"])
                out[r["stage"]] = {
                    "total": int(r["total"]),
                    "done": int(r["done"]),
                    "pending": int(r["pending"]),
                    "running": int(r["running"]),
                    "failed": int(r["failed"]),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                }
            return out

    def export_stage_jsonl(self, stage: str, out_path: str | Path) -> int:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT task_id, locus_id, rollout_k, prompt_tokens, completion_tokens, result_json
                FROM tasks
                WHERE stage=? AND status='DONE'
                ORDER BY locus_id ASC, rollout_k ASC
                """,
                (stage,),
            ).fetchall()
        with out_p.open("w", encoding="utf-8") as f:
            for r in rows:
                rec = {
                    "task_id": r["task_id"],
                    "locus_id": r["locus_id"],
                    "rollout_k": int(r["rollout_k"]),
                    "prompt_tokens": int(r["prompt_tokens"]),
                    "completion_tokens": int(r["completion_tokens"]),
                    "result": json.loads(r["result_json"]) if r["result_json"] else {},
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        return n
