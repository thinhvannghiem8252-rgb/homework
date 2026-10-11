# -*- coding: utf-8 -*-
"""ai_loader.py — 统一对战协议 (Gomoku AI Protocol v1) 的加载与安全调用。

CLI 与 GUI 都通过本模块加载外部 AI 文件（gomoku_ai.py / random_ai.py /
同学的 AI），因此：

    * 文件名、类名、方法签名都不写死在校验逻辑里 —— 只要求存在
      GomokuAI 类与 get_move 方法；
    * 调用 get_move 时使用看门狗线程，超时立即返回错误而不会卡死界面；
    * 任何异常都被转换成 (move=None, elapsed, error) 三元组，
      交给上层决定判负方式，避免整局崩溃。
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

__all__ = [
    "load_module", "load_ai", "make_ai",
    "call_get_move", "ai_display_name", "describe_ai_stats",
]

_module_seq = itertools.count(1)

Coord = Tuple[int, int]


def load_module(path):
    """把任意 .py 文件作为独立模块导入，返回模块对象。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError("AI 文件不存在: %s" % p)
    module_name = "_gomoku_ai_%d" % next(_module_seq)
    spec = importlib.util.spec_from_file_location(module_name, p)
    if spec is None or spec.loader is None:
        raise ImportError("无法加载 AI 文件: %s" % p)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def ai_display_name(module, path) -> str:
    """优先使用模块级 NAME，其次使用文件名。"""
    name = getattr(module, "NAME", None)
    if name:
        return str(name)
    return Path(path).stem


def load_ai(path) -> Tuple[type, str]:
    """加载 AI 文件，返回 (GomokuAI 类, 显示名)。"""
    module = load_module(path)
    cls = getattr(module, "GomokuAI", None)
    if cls is None:
        raise AttributeError("%s 中未找到 GomokuAI 类" % path)
    return cls, ai_display_name(module, path)


def make_ai(path, player_id: int, board_size: int, win_length: int):
    """构造一个 AI 实例，返回 (实例, 显示名)。"""
    cls, name = load_ai(path)
    return cls(int(player_id), int(board_size), int(win_length)), name


def call_get_move(ai, board: List[List[int]],
                  last_opponent_move: Optional[Coord],
                  time_limit: float) -> Tuple[Optional[Coord], float, Optional[str]]:
    """带超时看门狗地调用 ai.get_move。

    返回 (move, elapsed, error)：

        move    -- 正常返回时的落子；超时 / 异常时为 None
        elapsed -- 墙钟耗时（秒）
        error   -- None 或 "timeout" / "exception: ..."

    注意：超时后原线程无法被强制终止，只能弃置（daemon 线程）。
    """
    holder = {}

    def target():
        try:
            holder["move"] = ai.get_move(
                [row[:] for row in board], last_opponent_move, time_limit)
        except BaseException as exc:  # noqa: BLE001 - 学生代码任何异常都要接住
            holder["error"] = exc

    start = time.perf_counter()
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    # 留出很小的时间余量，避免把调度抖动误判为超时。
    thread.join(float(time_limit) + 0.05)
    elapsed = time.perf_counter() - start

    if thread.is_alive():
        return None, elapsed, "timeout"
    if "error" in holder:
        return None, elapsed, "exception: %r" % (holder["error"],)
    move = holder.get("move")
    if (not isinstance(move, (tuple, list)) or len(move) != 2
            or isinstance(move[0], bool) or isinstance(move[1], bool)
            or not isinstance(move[0], int) or not isinstance(move[1], int)):
        return None, elapsed, "invalid return value: %r" % (move,)
    return (int(move[0]), int(move[1])), elapsed, None


def describe_ai_stats(ai) -> str:
    """读取 AI 自定义的 stats 字典，拼成一行统计（若存在）。"""
    stats = getattr(ai, "stats", None)
    if not isinstance(stats, dict):
        return ""
    calls = stats.get("calls", 0)
    total = float(stats.get("time", 0.0))
    depth = stats.get("depth", 0)
    nodes = stats.get("nodes", 0)
    avg = (total / calls) if calls else 0.0
    return ("调用 %d 次，累计 %.3fs，平均 %.4fs/步，末次深度 %s，末次节点 %s"
            % (calls, total, avg, depth, nodes))
