# -*- coding: utf-8 -*-
"""test_integration.py — 协议加载、AI 自适应与完整对局集成测试。

覆盖：

    * 统一协议在多种 (N, K) 下都能返回合法落子；
    * get_move 不修改传入的 board（协议注意事项）；
    * 通过 GomokuGame 引擎完整对弈一局，全程无超时 / 异常 / 非法落子。
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from ai_loader import call_get_move, load_ai, make_ai  # noqa: E402
from gomoku_game import BLACK, GomokuGame  # noqa: E402

AI_PATH = HERE / "gomoku_ai.py"
RANDOM_PATH = HERE / "random_ai.py"


class TestProtocolAdaptivity(unittest.TestCase):

    def test_all_configs_return_legal_move(self):
        for n, k in [(5, 3), (5, 5), (7, 4), (9, 5), (15, 5), (15, 8)]:
            cls, _name = load_ai(AI_PATH)
            ai = cls(1, n, k)
            board = [[0] * n for _ in range(n)]
            board[0][0] = 2
            move, elapsed, error = call_get_move(ai, board, (0, 0), 0.3)
            self.assertIsNone(error, "N=%d K=%d: %s" % (n, k, error))
            row, col = move
            self.assertTrue(0 <= row < n and 0 <= col < n,
                            "N=%d K=%d move out of range: %r" % (n, k, move))
            self.assertEqual(board[row][col], 0,
                             "N=%d K=%d move on occupied cell: %r" % (n, k, move))
            self.assertLess(elapsed, 0.3 + 0.1)

    def test_board_is_not_mutated(self):
        cls, _name = load_ai(AI_PATH)
        n, k = 9, 5
        ai = cls(1, n, k)
        board = [[0] * n for _ in range(n)]
        board[4][4] = 2
        board[4][5] = 1
        snapshot = [row[:] for row in board]
        move, _elapsed, error = call_get_move(ai, board, (4, 4), 0.3)
        self.assertIsNone(error)
        self.assertEqual(board, snapshot, "get_move 修改了传入的棋盘")
        self.assertTrue(all(0 <= v <= 2 for row in board for v in row))

    def test_immediate_win_is_taken(self):
        cls, _name = load_ai(AI_PATH)
        n, k = 9, 5
        ai = cls(1, n, k)
        board = [[0] * n for _ in range(n)]
        for col in range(4):
            board[3][col] = 1          # 黑棋 4 连，一步成 5
        move, _elapsed, error = call_get_move(ai, board, (8, 8), 0.5)
        self.assertIsNone(error)
        self.assertEqual(move, (3, 4))

    def test_immediate_block_is_taken(self):
        cls, _name = load_ai(AI_PATH)
        n, k = 9, 5
        ai = cls(1, n, k)              # 黑棋，需要堵白棋的胜点
        board = [[0] * n for _ in range(n)]
        for col in range(1, 5):
            board[3][col] = 2          # 白棋 4 连，胜点为 (3,0) 与 (3,5)
        move, _elapsed, error = call_get_move(ai, board, (3, 4), 0.5)
        self.assertIsNone(error)
        self.assertIn(move, [(3, 0), (3, 5)])


class TestFullGame(unittest.TestCase):

    def test_ai_beats_random_without_protocol_errors(self):
        random.seed(0)
        n, k = 9, 5
        game = GomokuGame(n, k)
        ai, ai_name = make_ai(AI_PATH, BLACK, n, k)
        opponent, opp_name = make_ai(RANDOM_PATH, 2, n, k)
        actors = {BLACK: ai, 2: opponent}

        while not game.is_over:
            player = game.current_player
            move, _elapsed, error = call_get_move(
                actors[player], game.board, game.last_move, 0.3)
            self.assertIsNone(
                error, "%s 第 %d 手出错: %s" % (
                    ai_name if player == BLACK else opp_name,
                    game.move_count + 1, error))
            self.assertTrue(game.is_legal(move[0], move[1]),
                            "非法落子 %r" % (move,))
            game.play(move[0], move[1])

        self.assertEqual(game.winner, BLACK,
                         "AI 应能稳定战胜随机 AI（实际结果 %s）" % game.winner)

    def test_new_instance_per_game_is_fine(self):
        n, k = 7, 4
        for _ in range(3):
            game = GomokuGame(n, k)
            ai, _name = make_ai(AI_PATH, BLACK, n, k)
            move, _elapsed, error = call_get_move(ai, game.board, None, 0.2)
            self.assertIsNone(error)
            self.assertTrue(game.is_legal(move[0], move[1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
