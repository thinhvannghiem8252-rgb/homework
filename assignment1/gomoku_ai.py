# -*- coding: utf-8 -*-
"""gomoku_ai.py — 广义五子棋 AI（Gomoku AI Protocol v1）。

本文件是课程作业的独立评赛入口，不依赖仓库中的其它模块。

核心算法：
    - Negamax 形式的 MiniMax
    - Alpha-Beta 剪枝
    - Iterative Deepening（迭代加深）
    - PVS / NegaScout 风格的主变例搜索
    - Transposition Table + Zobrist Hash
    - Move Ordering：TT、killer、history、战术着法、局部攻防与中心性
    - K 自适应棋型评估：活棋 / 冲棋 / 死棋、即时胜势、双重威胁、中心性
    - Tactical Quiescence：叶节点战术延伸，优先处理即时胜负与强制堵点
    - 邻域候选着法生成，避免搜索整个棋盘

仅使用 Python 标准库，符合题目“不得调用外部五子棋引擎、在线服务或网络资源”的要求。
"""

from __future__ import annotations

import os
import random
import time
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 协议常量
# ---------------------------------------------------------------------------

_EMPTY = 0
_BLACK = 1
_WHITE = 2

_WIN_SCORE = 10 ** 9
_MATE_BOUND = _WIN_SCORE - 10 ** 6
_INF = float("inf")

_DIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (1, 0),
    (1, 1),
    (1, -1),
)
_ALL_DIRS: Tuple[Tuple[int, int], ...] = tuple(
    d for dr, dc in _DIRS for d in ((dr, dc), (-dr, -dc))
)

_TT_EXACT = 0
_TT_LOWER = 1
_TT_UPPER = 2

# 时间控制：不要顶格使用裁判给出的全部时间。
_TIME_FRACTION = 0.65
_TIME_CAP = 4.0
_TIME_SAFETY_MIN = 0.0015
_TIME_SAFETY_MAX = 0.05

_MIN_DEPTH = 2
_MAX_DEPTH = 14
_NODE_CHECK_MASK = 63
_TT_MAX_SIZE = 300_000

# 战术叶节点最多延伸若干强制胜负变化。
_Q_DEPTH = 2

# 迭代加深时的 aspiration window 初始宽度。
_ASPIRATION = 8_000.0


# ---------------------------------------------------------------------------
# 环境变量辅助
# ---------------------------------------------------------------------------


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, TypeError, ValueError):
        return default


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


class _SearchTimeout(Exception):
    """搜索内部超时；绝不允许逃逸到课程裁判层。"""


# ---------------------------------------------------------------------------
# Bitboard 工具
# ---------------------------------------------------------------------------


def _pop_lsb(x: int) -> Tuple[int, int]:
    """取最低位的 1，返回 (该位对应的整数, 位下标)。"""
    lsb = x & -x
    return lsb, lsb.bit_length() - 1


def _bits_to_list(x: int) -> List[int]:
    """将 bitboard 转为升序下标列表。"""
    out: List[int] = []
    while x:
        lsb = x & -x
        out.append(lsb.bit_length() - 1)
        x &= x - 1
    return out


def _popcount(x: int) -> int:
    return x.bit_count()


# ---------------------------------------------------------------------------
# 棋盘几何
# ---------------------------------------------------------------------------


class _Geometry:
    """构造一次即可复用的 N/K 几何信息。"""

    __slots__ = (
        "n",
        "k",
        "bits",
        "full",
        "stride",
        "base_stride",
        "center",
        "run_w",
        "_src_mask",
        "_dst_mask",
        "_offset",
        "legal_indices",
    )

    def __init__(self, n: int, k: int) -> None:
        self.n = n
        self.k = k
        self.bits = n * n
        self.full = (1 << self.bits) - 1
        self.legal_indices = tuple(range(self.bits))

        self.stride: Tuple[int, ...] = tuple(
            dr * n + dc for dr, dc in _ALL_DIRS
        )
        self.base_stride: Tuple[int, ...] = tuple(
            dr * n + dc for dr, dc in _DIRS
        )

        # 中心性权重：弱启发，只用于打破相近局面的平局。
        mid = (n - 1) / 2.0
        scale = max(6.0, n * 2.0)
        center = [0] * self.bits
        for r in range(n):
            base = r * n
            for c in range(n):
                d = abs(r - mid) + abs(c - mid)
                center[base + c] = int(10.0 * max(0.0, 1.0 - d / scale))
        self.center = center

        # K 自适应棋型权重：
        # run_w[L] = (两端皆空, 一端空, 两端皆堵)，L = 2 .. K-1。
        run_w: List[Optional[Tuple[int, int, int]]] = [None] * (k + 1)
        for length in range(2, k):
            if length == k - 1:
                run_w[length] = (50_000, 5_000, 0)
            elif length == k - 2:
                run_w[length] = (4_000, 400, 0)
            elif length == k - 3:
                run_w[length] = (300, 30, 0)
            else:
                run_w[length] = (25, 2, 0)
        self.run_w = run_w

        # 严格平移掩码，防止 bitboard 在行/列边界发生错误绕回。
        span = self.bits
        src_mask = [0] * (2 * span + 1)
        dst_mask = [0] * (2 * span + 1)
        for dr, dc in _ALL_DIRS:
            shift = dr * n + dc
            src = 0
            dst = 0
            for r in range(n):
                for c in range(n):
                    rr = r + dr
                    cc = c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        src |= 1 << (r * n + c)
                        dst |= 1 << (rr * n + cc)
            src_mask[shift + span] = src
            dst_mask[shift + span] = dst

        src_mask[span] = self.full
        dst_mask[span] = self.full
        self._src_mask = src_mask
        self._dst_mask = dst_mask
        self._offset = span

    def src_mask(self, shift: int) -> int:
        idx = shift + self._offset
        if 0 <= idx < len(self._src_mask):
            return self._src_mask[idx]
        return 0

    def dst_mask(self, shift: int) -> int:
        idx = shift + self._offset
        if 0 <= idx < len(self._dst_mask):
            return self._dst_mask[idx]
        return 0

    def shift(self, bits: int, shift: int) -> int:
        """沿指定方向移动一格，严格避免越界与跨行环绕。"""
        bits &= self.src_mask(shift)
        if not bits:
            return 0
        if shift >= 0:
            return (bits << shift) & self.dst_mask(shift)
        return (bits >> (-shift)) & self.dst_mask(shift)


# ---------------------------------------------------------------------------
# 搜索局面
# ---------------------------------------------------------------------------


class _Pos:
    """相对于当前 side-to-move 的局面。self.me 永远是当前行棋方。"""

    __slots__ = (
        "g",
        "me",
        "opp",
        "occ",
        "empty",
        "last",
        "to_move",
        "hash",
        "stack",
    )

    def __init__(
        self,
        g: _Geometry,
        me: int,
        opp: int,
        to_move: int,
        last: int = -1,
    ) -> None:
        self.g = g
        self.me = me
        self.opp = opp
        self.occ = me | opp
        self.empty = g.full & ~self.occ
        self.last = last
        self.to_move = to_move
        self.hash = 0
        self.stack: List[Tuple[int, int, int, int, int]] = []

    def make(self, idx: int, zob: List[List[int]], zob_turn: int) -> None:
        self.stack.append((self.me, self.opp, self.last, self.to_move, self.hash))

        bit = 1 << idx
        self.hash ^= zob[self.to_move][idx] ^ zob_turn

        # 新局面中，原 opponent 成为下一行棋方，新落子属于上一行棋方。
        self.me, self.opp = self.opp, self.me | bit
        self.to_move = _WHITE if self.to_move == _BLACK else _BLACK
        self.occ = self.me | self.opp
        self.empty &= ~bit
        self.last = idx

    def undo(self) -> None:
        self.me, self.opp, self.last, self.to_move, self.hash = self.stack.pop()
        self.occ = self.me | self.opp
        self.empty = self.g.full & ~self.occ

    def win_squares(self, stones: int, empty: int) -> int:
        """返回：当前 stones 一方落子一步即可形成 K 连的所有空点。"""
        g = self.g
        k = g.k
        if stones == 0 or empty == 0 or k <= 1:
            return 0

        # 成 K 必然与已有棋子相邻，减少检查。
        adjacent = 0
        for shift in g.stride:
            adjacent |= g.shift(stones, shift)
        adjacent &= empty
        if not adjacent:
            return 0

        result = 0
        candidates = adjacent
        while candidates:
            lsb = candidates & -candidates
            candidates &= candidates - 1

            for shift in g.base_stride:
                left = 0
                cur = lsb
                for _ in range(k - 1):
                    cur = g.shift(cur, -shift)
                    if not (cur & stones):
                        break
                    left += 1

                right = 0
                cur = lsb
                for _ in range(k - 1):
                    cur = g.shift(cur, shift)
                    if not (cur & stones):
                        break
                    right += 1

                if left + right + 1 >= k:
                    result |= lsb
                    break

        return result


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class GomokuAI:
    """统一对战协议 v1 的 AI 实现。"""

    def __init__(self, player_id: int, board_size: int, win_length: int) -> None:
        self.player_id = int(player_id)
        n = int(board_size)
        k = int(win_length)

        # 课程规定的正式赛范围为 5 <= N <= 15；这里不把上界写死，
        # 以兼容协议中“不排除其他取值”的测试。
        if n < 3:
            raise ValueError("board_size must be >= 3")
        if not (3 <= k <= n):
            raise ValueError("win_length must satisfy 3 <= K <= N")
        if self.player_id not in (_BLACK, _WHITE):
            raise ValueError("player_id must be 1 or 2")

        self.board_size = n
        self.win_length = k
        self._g = _Geometry(n, k)

        # 固定种子只用于搜索失败后的随机合法兜底；核心决策不依赖随机策略。
        self._rng = random.Random(
            0x5EED ^ (n * 131 + k * 17) ^ self.player_id
        )

        # Zobrist Hash。
        rng = random.Random(0xBEEF ^ (n * 1337 + k * 31))
        self._zob = [
            [0] * (n * n),
            [rng.getrandbits(64) for _ in range(n * n)],
            [rng.getrandbits(64) for _ in range(n * n)],
        ]
        self._zob_turn = rng.getrandbits(64)

        # TT: hash -> (searched depth, flag, value, best_move)。
        self.tt: Dict[int, Tuple[int, int, float, Optional[int]]] = {}

        # Killer heuristic：每个 ply 保存两个曾导致 cutoff 的 quiet move。
        max_ply = _MAX_DEPTH + _Q_DEPTH + 4
        self._killer: List[List[int]] = [[-1, -1] for _ in range(max_ply)]

        # History heuristic：按行棋方累计 quiet move 在历史搜索中产生 cutoff 的价值。
        self._history: List[List[int]] = [
            [0] * (n * n),
            [0] * (n * n),
            [0] * (n * n),
        ]

        self._ply = 0
        self._nodes = 0
        self._deadline = 0.0

        # 可选调试/消融开关；不改变正常作业用法。
        self._profile = _env_flag("GOMOKU_AI_PROFILE")
        self._depth_limit = max(1, min(_env_int("GOMOKU_AI_DEPTH", _MAX_DEPTH), _MAX_DEPTH))
        self._fixed_width = max(0, _env_int("GOMOKU_AI_WIDTH", 0))
        self._time_fraction = max(0.10, min(_env_float("GOMOKU_AI_TIME_FRACTION", _TIME_FRACTION), 0.95))
        self._use_tt = not _env_flag("GOMOKU_AI_NO_TT")
        self._use_pvs = not _env_flag("GOMOKU_AI_NO_PVS")
        self._use_killer = not _env_flag("GOMOKU_AI_NO_KILLER")
        self._use_history = not _env_flag("GOMOKU_AI_NO_HISTORY")
        self._use_quiescence = not _env_flag("GOMOKU_AI_NO_QSEARCH")

        self.stats = {
            "calls": 0,
            "nodes": 0,
            "depth": 0,
            "time": 0.0,
        }

    # ------------------------------------------------------------------
    # 协议接口
    # ------------------------------------------------------------------

    def get_move(self, board, last_opponent_move, time_limit) -> Tuple[int, int]:
        """按照 Gomoku AI Protocol v1 返回一个合法 (row, col)。"""
        t0 = time.perf_counter()

        try:
            limit = float(time_limit)
        except (TypeError, ValueError):
            limit = 5.0
        if limit <= 0.0:
            limit = 0.001

        # 在裁判时限内主动留安全边界。
        budget = min(limit * self._time_fraction, _TIME_CAP)
        safety = min(max(limit * 0.01, _TIME_SAFETY_MIN), _TIME_SAFETY_MAX)
        budget = max(0.0, budget - safety)
        self._deadline = t0 + budget

        self.stats["calls"] += 1
        self.stats["nodes"] = 0
        self.stats["depth"] = 0
        self.tt.clear()
        self._ply = 0
        self._nodes = 0

        # 每局新实例；即使重复调用，也让 killer/history 从干净状态开始更稳定。
        # （tt 按协议调用清空，但本对象状态仍然安全。）
        for row in self._killer:
            row[0] = row[1] = -1
        for color in (_BLACK, _WHITE):
            hist = self._history[color]
            for i in range(len(hist)):
                hist[i] = hist[i] // 4

        move: Optional[Tuple[int, int]] = None
        try:
            # 极短预算直接选一个确定合法的 move，避免被初始化/搜索开销吃掉全部时限。
            if self._deadline <= time.perf_counter() + 0.0002:
                move = self._fallback(board)
            else:
                move = self._think(board, last_opponent_move)
        except Exception:
            # 裁判对未捕获异常直接判负，因此这里必须保留安全兜底。
            move = None

        if move is None or not self._is_legal_move(board, move):
            move = self._fallback(board)

        elapsed = time.perf_counter() - t0
        self.stats["nodes"] = self._nodes
        self.stats["time"] += elapsed

        if self._profile:
            print(
                f"[NAME={NAME}] N={self.board_size} K={self.win_length} "
                f"move={move} depth={self.stats['depth']} "
                f"nodes={self.stats['nodes']} time={elapsed:.4f}s"
            )

        return (int(move[0]), int(move[1]))

    # ------------------------------------------------------------------
    # 决策主流程
    # ------------------------------------------------------------------

    def _think(self, board, last_opponent_move) -> Optional[Tuple[int, int]]:
        g = self._g
        n = g.n
        me, opp = self._parse_board(board, n)

        # 空棋盘：一般性启发规则允许首手下中心，不属于针对特定对手的预计算应答。
        if me == 0 and opp == 0:
            c = n // 2
            if board[c][c] == _EMPTY:
                return (c, c)
            return self._fallback(board)

        last = -1
        if last_opponent_move is not None:
            try:
                lr = int(last_opponent_move[0])
                lc = int(last_opponent_move[1])
            except (TypeError, IndexError, ValueError):
                lr = lc = -1
            if 0 <= lr < n and 0 <= lc < n:
                idx = lr * n + lc
                if (opp >> idx) & 1:
                    last = idx

        pos = _Pos(g, me, opp, self.player_id, last)
        pos.hash = self._full_hash(me, opp, self.player_id)

        # 战术优先：先手头一步必胜永远不能被静态评估/搜索绕开。
        my_wins = pos.win_squares(pos.me, pos.empty)
        if my_wins:
            _, idx = _pop_lsb(my_wins)
            return divmod(idx, n)

        # 对方存在立即胜点：至少必须进入强制防守分支。
        opp_wins = pos.win_squares(pos.opp, pos.empty)
        if opp_wins:
            if not (opp_wins & (opp_wins - 1)):
                _, idx = _pop_lsb(opp_wins)
                return divmod(idx, n)
            idx = self._search_root(pos, forced=_bits_to_list(opp_wins))
            return divmod(idx, n)

        if pos.empty == 0:
            return None

        idx = self._search_root(pos, forced=None)
        return divmod(idx, n)

    def _full_hash(self, my_stones: int, opp_stones: int, to_move: int) -> int:
        me_color = to_move
        opp_color = _WHITE if to_move == _BLACK else _BLACK
        z = self._zob
        h = 0

        bits = my_stones
        while bits:
            lsb = bits & -bits
            h ^= z[me_color][lsb.bit_length() - 1]
            bits &= bits - 1

        bits = opp_stones
        while bits:
            lsb = bits & -bits
            h ^= z[opp_color][lsb.bit_length() - 1]
            bits &= bits - 1

        if to_move == _WHITE:
            h ^= self._zob_turn
        return h

    # ------------------------------------------------------------------
    # 根节点迭代加深 + aspiration window
    # ------------------------------------------------------------------

    def _search_root(self, pos: _Pos, forced: Optional[List[int]]) -> int:
        if forced is not None:
            root_cands = list(forced)
        else:
            near = self._neighbourhood(pos, radius=2)
            if not near:
                return self._any_empty(pos)
            root_cands = _bits_to_list(near)

        if not root_cands:
            return self._any_empty(pos)
        if len(root_cands) == 1:
            return root_cands[0]

        best_move = root_cands[0]
        completed_depth = 0
        previous_score = 0.0

        for depth in range(_MIN_DEPTH, self._depth_limit + 1):
            if self._out_of_time():
                break

            # 浅层搜索不使用过窄 aspiration，避免因评估跳变反复重搜。
            use_aspiration = completed_depth >= 2 and abs(previous_score) < _MATE_BOUND / 2
            alpha = -_INF
            beta = _INF
            if use_aspiration:
                alpha = previous_score - _ASPIRATION
                beta = previous_score + _ASPIRATION

            window_alpha = alpha
            window_beta = beta
            result = self._search_root_window(
                pos,
                root_cands,
                depth,
                window_alpha,
                window_beta,
                best_move,
            )

            if result is None:
                break

            score, move, fail_low, fail_high = result

            # Aspiration fail-low/high：扩大窗口并完整重搜当前深度。
            if use_aspiration and (fail_low or fail_high):
                if self._out_of_time():
                    break
                result = self._search_root_window(
                    pos,
                    root_cands,
                    depth,
                    -_INF,
                    _INF,
                    move,
                )
                if result is None:
                    break
                score, move, _fail_low, _fail_high = result

            best_move = move
            previous_score = score
            completed_depth = depth
            self.stats["depth"] = depth

            if score >= _MATE_BOUND or score <= -_MATE_BOUND:
                break

        self.stats["depth"] = completed_depth
        return best_move

    def _search_root_window(
        self,
        pos: _Pos,
        root_cands: List[int],
        depth: int,
        alpha: float,
        beta: float,
        preferred: Optional[int],
    ) -> Optional[Tuple[float, int, bool, bool]]:
        ordered = self._order_moves(
            pos,
            root_cands,
            tt_best=self._get_tt_move(pos.hash) if self._use_tt else None,
            depth=depth,
            is_root=True,
            preferred=preferred,
        )

        best_idx = ordered[0]
        best_score = -_INF
        first = True
        window_alpha = alpha
        window_beta = beta

        for idx in ordered:
            if self._out_of_time():
                return None

            pos.make(idx, self._zob, self._zob_turn)
            try:
                if first or not self._use_pvs:
                    score = -self._negamax(
                        pos, depth - 1, -beta, -alpha
                    )
                else:
                    # PVS / NegaScout null window。
                    score = -self._negamax(
                        pos, depth - 1, -alpha - 1.0, -alpha
                    )
                    if alpha < score < beta:
                        score = -self._negamax(
                            pos, depth - 1, -beta, -alpha
                        )
            except _SearchTimeout:
                pos.undo()
                return None

            pos.undo()

            if first:
                first = False

            if score > best_score:
                best_score = score
                best_idx = idx
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        fail_low = best_score <= window_alpha
        fail_high = best_score >= window_beta
        return best_score, best_idx, fail_low, fail_high

    # ------------------------------------------------------------------
    # Negamax + Alpha-Beta + PVS
    # ------------------------------------------------------------------

    def _negamax(
        self,
        pos: _Pos,
        depth: int,
        alpha: float,
        beta: float,
    ) -> float:
        self._nodes += 1

        if (self._nodes & _NODE_CHECK_MASK) == 0 and self._out_of_time():
            raise _SearchTimeout()

        # 上一手如果已经成 K 连，当前方已经输了。
        if self._has_win(pos.opp):
            return -float(_WIN_SCORE - self._ply)

        if pos.empty == 0:
            return 0.0

        self._ply += 1
        try:
            return self._negamax_inner(pos, depth, alpha, beta)
        finally:
            self._ply -= 1

    def _negamax_inner(
        self,
        pos: _Pos,
        depth: int,
        alpha: float,
        beta: float,
    ) -> float:
        orig_alpha = alpha
        tt_best: Optional[int] = None

        if self._use_tt:
            entry = self.tt.get(pos.hash)
            if entry is not None:
                tt_depth, tt_flag, tt_val, tt_best = entry
                if tt_depth >= depth:
                    val = self._from_tt(tt_val)
                    if tt_flag == _TT_EXACT:
                        return val
                    if tt_flag == _TT_LOWER and val >= beta:
                        return val
                    if tt_flag == _TT_UPPER and val <= alpha:
                        return val

        # 战术检查优先于普通静态叶节点：防止搜索恰好在关键着法之前截断。
        my_wins = pos.win_squares(pos.me, pos.empty)
        if my_wins:
            return float(_MATE_BOUND - self._ply)

        opp_wins = pos.win_squares(pos.opp, pos.empty)

        if depth <= 0:
            if self._use_quiescence and opp_wins:
                return self._quiescence(pos, alpha, beta, _Q_DEPTH, forced=opp_wins)
            return self._eval_relative(pos)

        if opp_wins:
            # 对手有立即胜点，当前节点只有堵住这些胜点才可能继续。
            moves = _bits_to_list(opp_wins)
        else:
            near = self._neighbourhood(pos, radius=2)
            if not near:
                return self._eval_relative(pos)
            cands = _bits_to_list(near)
            if self._out_of_time():
                raise _SearchTimeout()
            moves = self._order_moves(
                pos,
                cands,
                tt_best=tt_best,
                depth=depth,
                is_root=False,
                preferred=None,
            )

        if not moves:
            return self._eval_relative(pos)

        best_val = -_INF
        best_idx = moves[0]
        first = True

        for idx in moves:
            if self._out_of_time():
                raise _SearchTimeout()

            pos.make(idx, self._zob, self._zob_turn)
            try:
                if first or not self._use_pvs:
                    val = -self._negamax(pos, depth - 1, -beta, -alpha)
                else:
                    # 主变例之后，其余着法先做 zero/null window 搜索。
                    val = -self._negamax(pos, depth - 1, -alpha - 1.0, -alpha)
                    if alpha < val < beta:
                        val = -self._negamax(pos, depth - 1, -beta, -alpha)
            finally:
                pos.undo()

            first = False

            if val > best_val:
                best_val = val
                best_idx = idx
            if val > alpha:
                alpha = val
            if alpha >= beta:
                # Killer/history 只学习“非强制胜负”的搜索着法；
                # 立即胜/必堵由棋面本身决定，不必污染启发式。
                if not opp_wins:
                    self._record_cutoff(pos.to_move, idx, depth)
                break

        if self._use_tt:
            old_entry = self.tt.get(pos.hash)
            if old_entry is None or depth >= old_entry[0]:
                if len(self.tt) < _TT_MAX_SIZE or old_entry is not None:
                    if best_val <= orig_alpha:
                        flag = _TT_UPPER
                    elif best_val >= beta:
                        flag = _TT_LOWER
                    else:
                        flag = _TT_EXACT

                    score = best_val
                    if score >= _MATE_BOUND:
                        score += self._ply
                    elif score <= -_MATE_BOUND:
                        score -= self._ply

                    self.tt[pos.hash] = (depth, flag, score, best_idx)

        return best_val

    # ------------------------------------------------------------------
    # Tactical Quiescence Search
    # ------------------------------------------------------------------

    def _quiescence(
        self,
        pos: _Pos,
        alpha: float,
        beta: float,
        qdepth: int,
        forced: Optional[int] = None,
    ) -> float:
        """叶节点只延伸强制胜负变化，减少 horizon effect。"""
        if self._out_of_time():
            raise _SearchTimeout()

        my_wins = pos.win_squares(pos.me, pos.empty)
        if my_wins:
            return float(_MATE_BOUND - self._ply)

        opp_wins = forced if forced is not None else pos.win_squares(pos.opp, pos.empty)
        if not opp_wins:
            return self._eval_relative(pos)

        # 对手拥有多个不同胜点，而当前一步只能落一处，除非这些胜点可由同一子同时封堵；
        # 在这里“opp_wins”本身就是不同落子坐标，所以多胜点意味着当前方无法全部堵住。
        if _popcount(opp_wins) >= 2:
            return -float(_MATE_BOUND - self._ply)

        if qdepth <= 0:
            return self._eval_relative(pos) - 40_000.0

        _, block_idx = _pop_lsb(opp_wins)
        pos.make(block_idx, self._zob, self._zob_turn)
        try:
            value = -self._quiescence(
                pos,
                -beta,
                -alpha,
                qdepth - 1,
                forced=None,
            )
        finally:
            pos.undo()

        if value >= beta:
            return value
        if value > alpha:
            alpha = value
        return value

    # ------------------------------------------------------------------
    # 候选着法与排序
    # ------------------------------------------------------------------

    def _has_win(self, stones: int) -> bool:
        g = self._g
        k = g.k
        if not stones:
            return False
        if k <= 1:
            return True

        for shift in g.base_stride:
            run = stones
            for _ in range(1, k):
                run = stones & g.shift(run, shift)
                if not run:
                    break
            if run:
                return True
        return False

    def _neighbourhood(self, pos: _Pos, radius: int = 2) -> int:
        """安全提取已有棋子 radius 格邻域内的空位。"""
        g = self._g
        occ = pos.occ
        if not occ:
            return 0

        current = occ
        frontier = occ
        for _ in range(radius):
            expanded = frontier
            for shift in g.stride:
                expanded |= g.shift(frontier, shift)
            expanded &= g.full
            frontier = expanded & ~current
            current |= expanded

        return current & pos.empty

    def _count_run(self, stones: int, idx: int, shift: int) -> int:
        """假设 idx 落下该方棋子后，沿 shift 方向形成的连续长度。"""
        g = self._g
        cur = 1 << idx
        left = 0
        for _ in range(g.k - 1):
            cur = g.shift(cur, -shift)
            if not (cur & stones):
                break
            left += 1

        cur = 1 << idx
        right = 0
        for _ in range(g.k - 1):
            cur = g.shift(cur, shift)
            if not (cur & stones):
                break
            right += 1

        return left + right + 1

    def _local_gain(self, pos: _Pos, idx: int) -> int:
        """候选着法局部攻防潜力。"""
        total = 0
        for shift in pos.g.base_stride:
            my_run = self._count_run(pos.me, idx, shift)
            opp_run = self._count_run(pos.opp, idx, shift)
            total += my_run * my_run * 4 + opp_run * opp_run * 5
        return total

    def _order_moves(
        self,
        pos: _Pos,
        cands: List[int],
        tt_best: Optional[int],
        depth: int,
        is_root: bool,
        preferred: Optional[int],
    ) -> List[int]:
        if len(cands) <= 1:
            return cands

        n = self._g.n
        center = self._g.center
        last = pos.last
        killers = self._killer[self._ply] if self._use_killer and self._ply < len(self._killer) else (-1, -1)
        history = self._history[pos.to_move] if self._use_history else None

        scored: List[Tuple[int, int]] = []
        for idx in cands:
            score = 0

            # 强优先级：本轮/上一层最佳着法。
            if idx == preferred:
                score += 3_000_000_000
            if idx == tt_best:
                score += 2_000_000_000

            # Killer heuristic。
            if self._use_killer:
                if idx == killers[0]:
                    score += 90_000_000
                elif idx == killers[1]:
                    score += 70_000_000

            # History heuristic。
            if history is not None:
                score += min(history[idx], 50_000) * 20

            # 局面启发。
            score += center[idx] * 400
            score += self._local_gain(pos, idx) * 16

            if last >= 0:
                lr, lc = divmod(last, n)
                r, c = divmod(idx, n)
                d = abs(r - lr) + abs(c - lc)
                if d <= 2:
                    score += 1_200 - 300 * d

            scored.append((score, idx))

        scored.sort(key=lambda item: (-item[0], item[1]))

        if self._fixed_width > 0:
            width = self._fixed_width
        elif is_root:
            # 根节点尽量保留全部邻域候选，避免误删真正好着。
            width = len(scored)
        else:
            # 深度越深候选越收紧；强制胜负候选在上层已被单独保留。
            if depth <= 1:
                width = 12
            elif depth == 2:
                width = 16
            elif depth == 3:
                width = 20
            else:
                width = 24

        return [idx for _s, idx in scored[: max(1, width)]]

    def _record_cutoff(self, player: int, idx: int, depth: int) -> None:
        if self._use_killer:
            ply = min(self._ply, len(self._killer) - 1)
            pair = self._killer[ply]
            if pair[0] != idx:
                pair[1] = pair[0]
                pair[0] = idx

        if self._use_history:
            bonus = max(1, depth * depth * 8)
            arr = self._history[player]
            arr[idx] = min(1_000_000, arr[idx] + bonus)

    def _from_tt(self, stored: float) -> float:
        """将 TT 中按搜索 ply 归一化过的杀棋分数恢复到当前 ply。"""
        if stored >= _MATE_BOUND:
            return stored - self._ply
        if stored <= -_MATE_BOUND:
            return stored + self._ply
        return stored

    def _get_tt_move(self, pos_hash: int) -> Optional[int]:
        entry = self.tt.get(pos_hash)
        return entry[3] if entry is not None else None

    # ------------------------------------------------------------------
    # 静态评估
    # ------------------------------------------------------------------

    def _eval_relative(self, pos: _Pos) -> float:
        mine = self._game_score(pos, pos.me)
        theirs = self._game_score(pos, pos.opp)
        return float(mine - 1.05 * theirs)

    def _game_score(self, pos: _Pos, stones: int) -> int:
        if not stones:
            return 0

        g = self._g
        empty = pos.empty
        score = 0

        # 即时胜势数量。
        n_win = _popcount(pos.win_squares(stones, empty))
        if n_win >= 2:
            score += 60_000
        elif n_win == 1:
            score += 8_000

        score += self._run_score(stones, empty)

        # 中心性只作为相对较弱的启发。
        bits = stones
        while bits:
            lsb = bits & -bits
            score += g.center[lsb.bit_length() - 1]
            bits &= bits - 1

        return score

    def _run_score(self, stones: int, empty: int) -> int:
        """精确统计极大连续段，并根据两端开放程度加权。"""
        g = self._g
        k = g.k
        total = 0

        for shift in g.base_stride:
            starts = stones & ~g.shift(stones, shift)
            while starts:
                lsb = starts & -starts
                starts &= starts - 1

                cur = lsb
                length = 1
                while True:
                    nxt = g.shift(cur, shift)
                    if nxt and (nxt & stones):
                        cur = nxt
                        length += 1
                    else:
                        break

                if 2 <= length < k:
                    weights = g.run_w[length]
                    if weights is None:
                        continue
                    open_w, half_w, dead_w = weights
                    head_open = bool(g.shift(lsb, -shift) & empty)
                    tail_open = bool(g.shift(cur, shift) & empty)
                    if head_open and tail_open:
                        total += open_w
                    elif head_open or tail_open:
                        total += half_w
                    else:
                        total += dead_w
                elif length >= k:
                    total += _WIN_SCORE // 10

        return total

    # ------------------------------------------------------------------
    # 输入解析与兜底
    # ------------------------------------------------------------------

    def _parse_board(self, board, n: int) -> Tuple[int, int]:
        me = 0
        opp = 0
        my_id = self.player_id

        for r in range(n):
            row = board[r]
            base = r * n
            for c in range(n):
                value = row[c]
                if value == my_id:
                    me |= 1 << (base + c)
                elif value == _BLACK or value == _WHITE:
                    opp |= 1 << (base + c)
        return me, opp

    def _is_legal_move(self, board, move: Tuple[int, int]) -> bool:
        try:
            r, c = move
            if type(r) is not int or type(c) is not int:
                return False
            if not (0 <= r < self.board_size and 0 <= c < self.board_size):
                return False
            return board[r][c] == _EMPTY
        except (IndexError, TypeError, ValueError):
            return False

    def _fallback(self, board) -> Tuple[int, int]:
        n = self.board_size

        # 优先中心附近的第一个合法点，避免随机导致测试不稳定。
        center = n // 2
        if 0 <= center < n:
            try:
                if board[center][center] == _EMPTY:
                    return (center, center)
            except (IndexError, TypeError):
                pass

        empties: List[Tuple[int, int]] = []
        try:
            for r in range(n):
                row = board[r]
                for c in range(n):
                    if row[c] == _EMPTY:
                        empties.append((r, c))
        except (IndexError, TypeError, ValueError):
            empties = []

        if empties:
            return self._rng.choice(empties)

        # 正常协议下 get_move 不会在满盘时被调用；这里只能给一个形式上的返回值。
        return (0, 0)

    def _any_empty(self, pos: _Pos) -> int:
        if not pos.empty:
            return 0
        lsb = pos.empty & -pos.empty
        return lsb.bit_length() - 1

    def _out_of_time(self) -> bool:
        return time.perf_counter() >= self._deadline


# 裁判显示名。
NAME = "BitBoard-AB-ID-PVS-TT"
