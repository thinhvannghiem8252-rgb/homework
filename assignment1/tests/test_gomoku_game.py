# -*- coding: utf-8 -*-
"""test_gomoku_game.py — 棋局引擎单元测试。

运行方式（在 assignment1/ 目录下）::

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gomoku_game import (  # noqa: E402
    BLACK, DRAW, EMPTY, WHITE, GameError, GomokuGame, IllegalMoveError,
    board_full, check_win, find_winning_line, other_player, validate_config,
    winning_moves,
)


def make_board(n, stones):
    """stones: {(r, c): player} -> n x n list。"""
    board = [[EMPTY] * n for _ in range(n)]
    for (r, c), p in stones.items():
        board[r][c] = p
    return board


def find_draw_sequence(n, k):
    """用回溯找出一个下满且无人获胜的落子序列（用于和棋测试）。"""
    game = GomokuGame(n, k)
    seq = []

    def dfs(g):
        if g.is_over:
            return g.is_draw
        for (r, c) in g.legal_moves():
            pid = g.current_player
            g.play(r, c)
            if g.winner == pid:          # 该步直接获胜 -> 不作为和棋路径
                g.undo()
                continue
            seq.append((r, c))
            if dfs(g):
                return True
            seq.pop()
            g.undo()
        return False

    return seq if dfs(game) else None


class TestConfig(unittest.TestCase):

    def test_valid_configs(self):
        for n, k in [(5, 3), (5, 5), (9, 4), (15, 5), (19, 6), (3, 3)]:
            self.assertEqual(validate_config(n, k), (n, k))

    def test_invalid_configs(self):
        for n, k in [(2, 3), (5, 2), (5, 6), (0, 0), (9, 10)]:
            with self.assertRaises(GameError):
                validate_config(n, k)

    def test_constructor_rejects_bad_config(self):
        with self.assertRaises(GameError):
            GomokuGame(4, 5)
        with self.assertRaises(GameError):
            GomokuGame(15, 2)

    def test_other_player(self):
        self.assertEqual(other_player(BLACK), WHITE)
        self.assertEqual(other_player(WHITE), BLACK)
        with self.assertRaises(GameError):
            other_player(0)


class TestWinDetection(unittest.TestCase):

    def test_horizontal(self):
        board = make_board(9, {(4, c): BLACK for c in range(2, 7)})
        self.assertTrue(check_win(board, 4, 5, BLACK, 5))
        self.assertFalse(check_win(board, 4, 5, BLACK, 6))

    def test_vertical(self):
        board = make_board(9, {(r, 3): WHITE for r in range(0, 4)})
        self.assertTrue(check_win(board, 2, 3, WHITE, 4))
        self.assertFalse(check_win(board, 2, 3, WHITE, 5))

    def test_diagonal_down_right(self):
        board = make_board(9, {(i, i): BLACK for i in range(0, 3)})
        self.assertTrue(check_win(board, 1, 1, BLACK, 3))
        self.assertFalse(check_win(board, 1, 1, BLACK, 4))

    def test_diagonal_down_left(self):
        board = make_board(9, {(i, 8 - i): WHITE for i in range(0, 5)})
        self.assertTrue(check_win(board, 2, 6, WHITE, 5))

    def test_long_connect_wins(self):
        # 长连（6 连）在 K=5 时同样判胜。
        board = make_board(9, {(0, c): BLACK for c in range(0, 6)})
        self.assertTrue(check_win(board, 0, 3, BLACK, 5))

    def test_detection_respects_k(self):
        board = make_board(9, {(1, c): BLACK for c in range(3)})
        self.assertFalse(check_win(board, 1, 1, BLACK, 4))
        board[1][3] = BLACK
        self.assertTrue(check_win(board, 1, 1, BLACK, 4))

    def test_find_winning_line(self):
        board = make_board(9, {(3, c): BLACK for c in range(2, 7)})
        line = find_winning_line(board, 3, 5, BLACK, 5)
        self.assertEqual(line, [(3, 2), (3, 3), (3, 4), (3, 5), (3, 6)])

    def test_winning_moves(self):
        board = make_board(9, {(0, c): BLACK for c in range(1, 5)})
        moves = sorted(winning_moves(board, BLACK, 5))
        self.assertEqual(moves, [(0, 0), (0, 5)])


class TestGamePlay(unittest.TestCase):

    def test_alternating_turns(self):
        g = GomokuGame(9, 5)
        self.assertEqual(g.current_player, BLACK)
        g.play(4, 4)
        self.assertEqual(g.current_player, WHITE)
        self.assertEqual(g.last_move, (4, 4))
        g.play(4, 5)
        self.assertEqual(g.current_player, BLACK)
        self.assertEqual(g.move_count, 2)
        self.assertEqual(g.empty_count, 81 - 2)

    def test_win_sets_state(self):
        g = GomokuGame(9, 5)
        for c in range(4):
            g.play(0, c)      # Black
            g.play(1, c)      # White
        g.play(0, 4)          # Black's 5th
        self.assertEqual(g.winner, BLACK)
        self.assertTrue(g.is_over)
        self.assertEqual(g.winning_line,
                         [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)])
        self.assertIn("黑棋", g.result_text())

    def test_illegal_moves_do_not_mutate(self):
        g = GomokuGame(9, 5)
        g.play(4, 4)
        with self.assertRaises(IllegalMoveError):
            g.play(4, 4)                    # 占用
        with self.assertRaises(IllegalMoveError):
            g.play(-1, 0)                   # 越界
        with self.assertRaises(IllegalMoveError):
            g.play(9, 0)                    # 越界
        with self.assertRaises(IllegalMoveError):
            g.play(1.5, 2)                  # 非 int
        with self.assertRaises(IllegalMoveError):
            g.play(True, 2)                 # bool
        with self.assertRaises(IllegalMoveError):
            g.play(2, 2, BLACK)             # 轮次错误（当前为白）
        self.assertEqual(g.move_count, 1)
        self.assertEqual(g.current_player, WHITE)
        self.assertTrue(g.is_legal(0, 0))
        self.assertFalse(g.is_legal(4, 4))

    def test_cannot_play_after_game_over(self):
        g = GomokuGame(5, 3)
        g.play(0, 0); g.play(1, 0)
        g.play(0, 1); g.play(1, 1)
        g.play(0, 2)
        self.assertTrue(g.is_over)
        with self.assertRaises(IllegalMoveError):
            g.play(4, 4)

    def test_play_move_pair(self):
        g = GomokuGame(5, 3)
        g.play_move((0, 0))
        with self.assertRaises(IllegalMoveError):
            g.play_move((0,))
        with self.assertRaises(IllegalMoveError):
            g.play_move("a")

    def test_undo_restores_everything(self):
        g = GomokuGame(9, 5)
        g.play(4, 4); g.play(4, 5); g.play(3, 3)
        self.assertEqual(g.move_count, 3)
        g.undo(2)
        self.assertEqual(g.move_count, 1)
        self.assertEqual(g.current_player, WHITE)
        self.assertEqual(g.last_move, (4, 4))
        self.assertEqual(g.board[4][5], EMPTY)
        self.assertEqual(g.board[3][3], EMPTY)
        self.assertEqual(g.empty_count, 81 - 1)

    def test_undo_after_win_clears_winner(self):
        g = GomokuGame(5, 3)
        g.play(0, 0); g.play(1, 0)
        g.play(0, 1); g.play(1, 1)
        g.play(0, 2)
        self.assertEqual(g.winner, BLACK)
        g.undo()
        self.assertFalse(g.is_over)
        self.assertEqual(g.current_player, BLACK)
        self.assertEqual(g.winning_line, [])

    def test_copy_is_independent(self):
        g = GomokuGame(9, 5)
        g.play(4, 4)
        c = g.copy()
        c.play(0, 0)
        self.assertEqual(g.move_count, 1)
        self.assertEqual(c.move_count, 2)
        self.assertEqual(g.board[0][0], EMPTY)

    def test_draw_on_full_board(self):
        seq = find_draw_sequence(3, 3)
        self.assertIsNotNone(seq, "3x3 K=3 应存在无胜负的满盘序列")
        g = GomokuGame(3, 3)
        for r, c in seq:
            g.play(r, c)
        self.assertTrue(board_full(g.board))
        self.assertTrue(g.is_over)
        self.assertEqual(g.winner, DRAW)
        self.assertTrue(g.is_draw)
        self.assertIn("和棋", g.result_text())

    def test_render_sizes(self):
        for n in (5, 10, 15):
            g = GomokuGame(n, min(5, n))
            text = g.render()
            self.assertEqual(len(text.splitlines()), n + 1)
        board = GomokuGame(5, 3)
        board.play(0, 0)
        self.assertIn("X", board.render())


if __name__ == "__main__":
    unittest.main(verbosity=2)
