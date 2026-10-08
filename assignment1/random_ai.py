# -*- coding: utf-8 -*-
"""random_ai.py — BME1322 Assignment 1 参考实现：随机合法落子。

课程讲义随附的随机 AI，用作功能测试与实力基线。这里保留原实现，
仅补充类型注解与文档，行为与讲义完全一致。
"""

import random
from typing import List, Optional, Tuple


class GomokuAI:
    """在任意空位随机落子的最简 AI（Gomoku AI Protocol v1）。"""

    def __init__(self, player_id: int, board_size: int, win_length: int) -> None:
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length

    def get_move(self, board: List[List[int]],
                 last_opponent_move: Optional[Tuple[int, int]] = None,
                 time_limit: float = 5.0) -> Tuple[int, int]:
        empties = [(r, c) for r in range(self.board_size)
                   for c in range(self.board_size) if board[r][c] == 0]
        return random.choice(empties)
