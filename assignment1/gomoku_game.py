# -*- coding: utf-8 -*-
"""gomoku_game.py — 广义五子棋 (m, n, k)-Game 的棋盘与规则引擎。

本模块只负责"棋局逻辑"，不包含任何界面代码，也不主动调用 AI：

    * 棋盘边长 N 与连珠数 K 完全由构造参数决定，不写死任何尺寸或"五连"；
    * 落子合法性检查（类型 / 越界 / 已占用 / 轮次）；
    * K 连判定（横、竖、两条斜线；长连同样获胜，无禁手）；
    * 和棋判定（棋盘下满仍无人连成 K 子）；
    * 悔棋、复制、文本渲染等辅助功能，供 CLI / GUI 复用。

胜负表示（GomokuGame.winner）::

    EMPTY == 0   棋局尚未结束
    BLACK == 1   黑棋（先手）获胜
    WHITE == 2   白棋获胜
    DRAW  == 3   和棋

坐标一律使用 (row, col)，从 0 开始，(0, 0) 为左上角。
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

EMPTY = 0
BLACK = 1
WHITE = 2
DRAW = 3

STONE_CHAR = {EMPTY: ".", BLACK: "X", WHITE: "O"}
PLAYER_NAME = {BLACK: "黑棋 (X)", WHITE: "白棋 (O)"}
DIRECTIONS: Tuple[Tuple[int, int], ...] = ((0, 1), (1, 0), (1, 1), (1, -1))

Coord = Tuple[int, int]

__all__ = [
    "EMPTY", "BLACK", "WHITE", "DRAW",
    "STONE_CHAR", "PLAYER_NAME", "DIRECTIONS",
    "GameError", "IllegalMoveError",
    "validate_config", "other_player", "check_win", "find_winning_line",
    "board_full", "winning_moves", "GomokuGame",
]


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class GameError(ValueError):
    """棋局配置或操作相关的错误基类。"""


class IllegalMoveError(GameError):
    """非法落子（越界、占用、坐标类型错误或轮次错误）。"""


# ---------------------------------------------------------------------------
# 纯函数：配置校验与规则判定
# ---------------------------------------------------------------------------


def validate_config(board_size: int, win_length: int) -> Tuple[int, int]:
    """校验 (N, K) 组合并返回规范化的 (N, K)。

    作业要求 N >= 5（5 <= N <= 15）且 3 <= K <= N；
    这里为了兼容协议中"不排除其他取值"的描述，只要求 N >= 3。
    """
    try:
        n = int(board_size)
        k = int(win_length)
    except (TypeError, ValueError) as exc:  # pragma: no cover - 防御式
        raise GameError("board_size / win_length must be integers: %s" % exc) from exc
    if n < 3:
        raise GameError("board_size must be >= 3, got %d" % n)
    if not (3 <= k <= n):
        raise GameError("win_length must satisfy 3 <= K <= N, got K=%d, N=%d" % (k, n))
    return n, k


def other_player(player: int) -> int:
    """返回对手棋色。"""
    if player == BLACK:
        return WHITE
    if player == WHITE:
        return BLACK
    raise GameError("unknown player id: %r" % (player,))


def _in_bounds(board: Sequence[Sequence[int]], row: int, col: int) -> bool:
    n = len(board)
    return 0 <= row < n and 0 <= col < n


def check_win(board: Sequence[Sequence[int]], row: int, col: int,
              player: int, win_length: int) -> bool:
    """判断 player 在 (row, col) 落子后是否连成 win_length 子。

    与课程裁判 arena.py 的判定一致：四个方向任一连成 K 子及以上
    （含长连）即获胜。
    """
    n = len(board)
    for dr, dc in DIRECTIONS:
        count = 1
        for sign in (1, -1):
            rr, cc = row + sign * dr, col + sign * dc
            while 0 <= rr < n and 0 <= cc < n and board[rr][cc] == player:
                count += 1
                rr += sign * dr
                cc += sign * dc
        if count >= win_length:
            return True
    return False


def find_winning_line(board: Sequence[Sequence[int]], row: int, col: int,
                      player: int, win_length: int) -> List[Coord]:
    """返回构成胜利的那条连珠坐标（升序）；未获胜时返回空列表。

    GUI 用它高亮获胜棋子。若极端情况下同一步在多个方向同时成 K 连，
    只返回第一个方向。
    """
    n = len(board)
    for dr, dc in DIRECTIONS:
        line: List[Coord] = [(row, col)]
        for sign in (1, -1):
            rr, cc = row + sign * dr, col + sign * dc
            while 0 <= rr < n and 0 <= cc < n and board[rr][cc] == player:
                line.append((rr, cc))
                rr += sign * dr
                cc += sign * dc
        if len(line) >= win_length:
            line.sort()
            return line
    return []


def board_full(board: Sequence[Sequence[int]]) -> bool:
    """棋盘是否已经下满。"""
    return all(cell != EMPTY for r in board for cell in r)


def winning_moves(board: Sequence[Sequence[int]], player: int,
                  win_length: int) -> List[Coord]:
    """列出 player 当前所有"一步成 K 连"的格点。

    主要服务于自测与教学演示，也可用于 AI 调试；不参与正式决策。
    """
    moves: List[Coord] = []
    for r, row in enumerate(board):
        for c, cell in enumerate(row):
            if cell != EMPTY:
                continue
            board[r][c] = player
            won = check_win(board, r, c, player, win_length)
            board[r][c] = EMPTY
            if won:
                moves.append((r, c))
    return moves


# ---------------------------------------------------------------------------
# 棋局对象
# ---------------------------------------------------------------------------


class GomokuGame:
    """一局广义五子棋的全部状态。

    典型用法::

        game = GomokuGame(board_size=15, win_length=5)
        game.play(7, 7)          # 黑棋落子
        game.play(7, 8)          # 白棋落子
        while not game.is_over:
            ...
            game.play(r, c)
    """

    def __init__(self, board_size: int = 15, win_length: int = 5,
                 start_player: int = BLACK) -> None:
        self.board_size, self.win_length = validate_config(board_size, win_length)
        if start_player not in (BLACK, WHITE):
            raise GameError("start_player must be 1 or 2, got %r" % (start_player,))
        self.start_player = start_player
        self.reset()

    # -- 生命周期 ---------------------------------------------------------

    def reset(self) -> None:
        """清空棋盘，重新开始一局。"""
        n = self.board_size
        self.board: List[List[int]] = [[EMPTY] * n for _ in range(n)]
        self.current_player: int = self.start_player
        self.winner: int = EMPTY
        self.winning_line: List[Coord] = []
        self.last_move: Optional[Coord] = None
        self.history: List[Tuple[int, int, int]] = []  # (player, row, col)
        self._empty: int = n * n

    # -- 状态查询 ---------------------------------------------------------

    @property
    def is_over(self) -> bool:
        """棋局是否已经结束（分出胜负或和棋）。"""
        return self.winner != EMPTY

    @property
    def is_draw(self) -> bool:
        return self.winner == DRAW

    @property
    def move_count(self) -> int:
        return len(self.history)

    @property
    def empty_count(self) -> int:
        return self._empty

    def in_bounds(self, row: int, col: int) -> bool:
        return _in_bounds(self.board, row, col)

    def is_legal(self, row: int, col: int) -> bool:
        """(row, col) 当前是否是一个合法落子点。"""
        row_ok = isinstance(row, int) and not isinstance(row, bool)
        col_ok = isinstance(col, int) and not isinstance(col, bool)
        return (row_ok and col_ok and not self.is_over
                and self.in_bounds(row, col) and self.board[row][col] == EMPTY)

    def legal_moves(self) -> List[Coord]:
        """返回所有空位坐标。"""
        return [(r, c) for r in range(self.board_size)
                for c in range(self.board_size) if self.board[r][c] == EMPTY]

    def result_text(self) -> str:
        """人类可读的结果描述。"""
        if self.winner == DRAW:
            return "和棋 (Draw)：棋盘下满，无人连成 %d 子" % self.win_length
        if self.winner in (BLACK, WHITE):
            return "%s 获胜（连成 %d 子）" % (PLAYER_NAME[self.winner], self.win_length)
        return "对局进行中，轮到 %s" % PLAYER_NAME[self.current_player]

    def stats_summary(self) -> str:
        """一行棋局统计，供 CLI 结尾展示。"""
        return ("共 %d 手，剩余 %d 空位，棋盘 %dx%d，连珠 K=%d"
                % (self.move_count, self.empty_count,
                   self.board_size, self.board_size, self.win_length))

    # -- 落子 / 悔棋 ------------------------------------------------------

    def play(self, row: int, col: int, player: Optional[int] = None) -> int:
        """在 (row, col) 落子，返回落子后的 winner。

        参数 player 缺省为当前行棋方；显式传入时必须与当前行棋方一致。
        非法落子抛出 IllegalMoveError，棋局状态保持不变。
        """
        if self.is_over:
            raise IllegalMoveError("game is already over")
        for value, label in ((row, "row"), (col, "col")):
            if isinstance(value, bool) or not isinstance(value, int):
                raise IllegalMoveError("%s must be an int, got %r" % (label, value))
        if not self.in_bounds(row, col):
            raise IllegalMoveError(
                "out of range: (%d, %d) for board size %d"
                % (row, col, self.board_size))
        if self.board[row][col] != EMPTY:
            raise IllegalMoveError("cell already occupied: (%d, %d)" % (row, col))
        if player is None:
            player = self.current_player
        elif player != self.current_player:
            raise IllegalMoveError(
                "wrong player: expected %d, got %d" % (self.current_player, player))

        self.board[row][col] = player
        self._empty -= 1
        self.history.append((player, row, col))
        self.last_move = (row, col)

        line = find_winning_line(self.board, row, col, player, self.win_length)
        if line:
            self.winner = player
            self.winning_line = line
        elif self._empty == 0:
            self.winner = DRAW
            self.winning_line = []
        else:
            self.current_player = other_player(player)
        return self.winner

    def play_move(self, move: Sequence[int],
                  player: Optional[int] = None) -> int:
        """play 的元组版本，方便直接使用 AI 返回值。"""
        if not isinstance(move, (tuple, list)) or len(move) != 2:
            raise IllegalMoveError("move must be a (row, col) pair, got %r" % (move,))
        return self.play(move[0], move[1], player)

    def undo(self, steps: int = 1) -> List[Coord]:
        """悔棋 steps 步，返回被撤销的坐标列表（新到旧）。"""
        undone: List[Coord] = []
        for _ in range(steps):
            if not self.history:
                break
            player, row, col = self.history.pop()
            self.board[row][col] = EMPTY
            self._empty += 1
            self.winner = EMPTY
            self.winning_line = []
            self.current_player = player
            self.last_move = self.history[-1][1:] if self.history else None
            undone.append((row, col))
        return undone

    def copy(self) -> "GomokuGame":
        """返回一个状态完全独立的副本（AI 调试 / 复盘用）。"""
        clone = GomokuGame(self.board_size, self.win_length, self.start_player)
        clone.board = [row[:] for row in self.board]
        clone.current_player = self.current_player
        clone.winner = self.winner
        clone.winning_line = list(self.winning_line)
        clone.last_move = self.last_move
        clone.history = list(self.history)
        clone._empty = self._empty
        return clone

    # -- 渲染 -------------------------------------------------------------

    def render(self, show_coords: bool = True) -> str:
        """把棋盘渲染成适合终端显示的字符串。"""
        n = self.board_size
        width = max(1, len(str(n - 1)))
        if not show_coords:
            return "\n".join(
                " ".join(STONE_CHAR[v] for v in row) for row in self.board)

        header = " " * (width + 1) + " ".join(
            "%*d" % (width, c) for c in range(n))
        lines = [header]
        for r, row in enumerate(self.board):
            cells = " ".join("%*s" % (width, STONE_CHAR[v]) for v in row)
            lines.append("%*d %s" % (width, r, cells))
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - 便捷输出
        return self.render()

    def __repr__(self) -> str:  # pragma: no cover - 调试输出
        return ("GomokuGame(N=%d, K=%d, moves=%d, winner=%d)"
                % (self.board_size, self.win_length, self.move_count, self.winner))
