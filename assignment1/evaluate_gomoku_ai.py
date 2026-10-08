#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_gomoku_ai.py

A self-contained evaluator for the Assignment-1 GomokuAI protocol.

What it checks:
  1. Static/source compliance with the assignment's AI requirements.
  2. Constructor/get_move protocol compatibility.
  3. Legal move correctness and read-only board behavior.
  4. Adaptation to multiple (N, K) configurations.
  5. Immediate-win and immediate-block tactical correctness.
  6. Time-limit behavior.
  7. Random-AI and self-play performance.
  8. Optional project-level checks for the three game modes and report files.
  9. Automatic Markdown + JSON result reports.

No external Gomoku engine, network service, or third-party package is used.
This evaluator itself only uses the Python standard library.

Typical usage:
    python evaluate_gomoku_ai.py --ai gomoku_ai.py --preset quick
    python evaluate_gomoku_ai.py --ai gomoku_ai.py --preset assignment --games 20
    python evaluate_gomoku_ai.py --ai gomoku_ai.py --project ./assignment1 --preset quick

Presets:
    smoke       Fast API/static/tactical smoke tests.
    quick       Practical runtime/performance test.
    assignment  Closer to the assignment's formal experiment scale.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import inspect
import json
import math
import os
import random
import re
import statistics
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


Coord = Tuple[int, int]


# ---------------------------------------------------------------------------
# Assignment constants derived from the supplied Assignment-1 specification.
# ---------------------------------------------------------------------------

MIN_N = 5
MAX_N = 15
MIN_K = 3
DEFAULT_N = 15
DEFAULT_K = 5
DEFAULT_TIME = 5.0

REQUIRED_CLASS = "GomokuAI"
REQUIRED_INIT = ["self", "player_id", "board_size", "win_length"]
REQUIRED_GET_MOVE = ["self", "board", "last_opponent_move", "time_limit"]

FORBIDDEN_IMPORT_ROOTS = {
    "requests", "httpx", "aiohttp", "urllib3", "socket",
    "openai", "anthropic", "google", "boto3", "paramiko",
    "chess", "piskvork", "gomocup",
}
SUSPICIOUS_IMPORT_ROOTS = {
    "subprocess", "multiprocessing", "ctypes", "cffi",
}
ALLOWED_EXTRA_TOP_LEVEL = {"numpy"}

# Patterns are intentionally conservative: they produce warnings when they
# are suggestive of hard-coding, rather than declaring a violation from one
# harmless constant.
HARDCODE_PATTERNS = [
    re.compile(r"\brange\s*\(\s*(?:15|14|9|8|7|6|5)\s*\)"),
    re.compile(r"\b(?:board_size|boardsize|n)\s*=\s*(?:15|14|9|8|7|6|5)\b", re.I),
    re.compile(r"\b(?:win_length|winlen|k)\s*=\s*5\b", re.I),
    re.compile(r"\b(?:five\s+in\s+a\s+row|five-in-a-row|五子)\b", re.I),
]

NETWORK_TOKENS = {
    "requests", "httpx", "aiohttp", "urllib", "urllib3", "socket",
    "openai", "anthropic", "google", "curl", "wget",
}
ENGINE_TOKENS = {
    "piskvork", "gomocup", "gnugo", "chess.engine", "stockfish",
}


@dataclass
class Check:
    name: str
    status: str  # PASS / FAIL / WARN / INFO
    details: str = ""


@dataclass
class MoveRecord:
    player: int
    move: Coord
    elapsed: float
    legal: bool
    timeout: bool
    exception: Optional[str] = None
    depth: Optional[int] = None
    nodes: Optional[int] = None


@dataclass
class GameResult:
    result: str  # target_win / target_loss / draw / error
    winner: Optional[int]
    target_player: int
    n: int
    k: int
    moves: int
    reason: str
    average_move_time: float
    max_move_time: float
    p95_move_time: float
    move_records: List[MoveRecord] = field(default_factory=list)


@dataclass
class SuiteResult:
    checks: List[Check] = field(default_factory=list)
    games: List[GameResult] = field(default_factory=list)
    tactical: List[Check] = field(default_factory=list)
    feature_checks: List[Check] = field(default_factory=list)
    project_checks: List[Check] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add(self, name: str, status: str, details: str = "") -> None:
        self.checks.append(Check(name, status, details))


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def fmt_seconds(x: float) -> str:
    if x < 0.001:
        return f"{x * 1000:.3f} ms"
    return f"{x:.4f} s"


def board_copy(board: List[List[int]]) -> List[List[int]]:
    return [row[:] for row in board]


def board_full(board: Sequence[Sequence[int]]) -> bool:
    return all(cell != 0 for row in board for cell in row)


def empty_cells(board: Sequence[Sequence[int]]) -> List[Coord]:
    return [(r, c) for r, row in enumerate(board) for c, v in enumerate(row) if v == 0]


def check_win(board: Sequence[Sequence[int]], player: int, k: int) -> bool:
    n = len(board)
    if k <= 1:
        return any(v == player for row in board for v in row)
    dirs = ((0, 1), (1, 0), (1, 1), (1, -1))
    for r in range(n):
        for c in range(n):
            if board[r][c] != player:
                continue
            for dr, dc in dirs:
                rr = r + (k - 1) * dr
                cc = c + (k - 1) * dc
                if not (0 <= rr < n and 0 <= cc < n):
                    continue
                ok = True
                for t in range(1, k):
                    if board[r + t * dr][c + t * dc] != player:
                        ok = False
                        break
                if ok:
                    return True
    return False


def winning_moves(board: Sequence[Sequence[int]], player: int, k: int) -> Set[Coord]:
    wins: Set[Coord] = set()
    for mv in empty_cells(board):
        r, c = mv
        b = [list(row) for row in board]
        b[r][c] = player
        if check_win(b, player, k):
            wins.add(mv)
    return wins


def make_tactical_board(n: int, k: int, player: int, direction: Tuple[int, int], gap_at_start: bool = True) -> Tuple[List[List[int]], Set[Coord]]:
    """Create K-1 consecutive stones with at least one immediate winning point."""
    board = [[0] * n for _ in range(n)]
    dr, dc = direction
    # Prefer central placements so all directions fit when possible.
    candidates = []
    for r0 in range(n):
        for c0 in range(n):
            r1 = r0 + (k - 1) * dr
            c1 = c0 + (k - 1) * dc
            if 0 <= r1 < n and 0 <= c1 < n:
                candidates.append((r0, c0))
    if not candidates:
        raise ValueError("cannot place tactical line")
    mid = (n - 1) / 2.0
    start = min(candidates, key=lambda rc: abs(rc[0] - mid) + abs(rc[1] - mid))
    r0, c0 = start
    for t in range(k - 1):
        board[r0 + t * dr][c0 + t * dc] = player
    wins = winning_moves(board, player, k)
    return board, wins


def random_nonterminal_board(n: int, k: int, rng: random.Random, max_stones: Optional[int] = None) -> Tuple[List[List[int]], Optional[Coord]]:
    board = [[0] * n for _ in range(n)]
    cells = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(cells)
    target = max_stones if max_stones is not None else min(n * n // 3, 20)
    target = max(1, min(target, len(cells) - 1))
    last_opp: Optional[Coord] = None
    turn = 1
    for i in range(target):
        for _attempt in range(len(cells)):
            if not cells:
                return board, last_opp
            r, c = cells.pop()
            board[r][c] = turn
            if check_win(board, turn, k):
                board[r][c] = 0
                continue
            if turn == 2:
                last_opp = (r, c)
            turn = 3 - turn
            break
        else:
            break
    return board, last_opp


# ---------------------------------------------------------------------------
# AI loading and protocol checking
# ---------------------------------------------------------------------------


def load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_evaluated_gomoku_ai", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    # Make it importable by its own module name while loading.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def import_roots(tree: ast.AST) -> Set[str]:
    roots: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                roots.add(node.module.split('.')[0])
    return roots


def static_analysis(ai_path: Path) -> Tuple[List[Check], List[Check], ast.Module, str]:
    checks: List[Check] = []
    features: List[Check] = []
    source = ai_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(ai_path))
        checks.append(Check("Python syntax", "PASS", "AST parse succeeded."))
    except SyntaxError as exc:
        checks.append(Check("Python syntax", "FAIL", f"{exc}"))
        raise

    roots = import_roots(tree)
    stdlib = set(getattr(sys, "stdlib_module_names", set()))
    external = sorted(r for r in roots if r not in stdlib and r not in ALLOWED_EXTRA_TOP_LEVEL)
    forbidden = sorted(r for r in roots if r in FORBIDDEN_IMPORT_ROOTS)
    suspicious = sorted(r for r in roots if r in SUSPICIOUS_IMPORT_ROOTS)

    if forbidden:
        checks.append(Check("External/network/engine imports", "FAIL", f"Forbidden-looking imports: {', '.join(forbidden)}"))
    elif external:
        checks.append(Check("External dependencies", "WARN", f"Non-stdlib imports detected: {', '.join(external)}"))
    else:
        checks.append(Check("External dependencies", "PASS", "Only Python standard-library imports detected."))
    if suspicious:
        checks.append(Check("Suspicious process/system imports", "WARN", f"Review imports: {', '.join(suspicious)}"))
    else:
        checks.append(Check("Process/system imports", "PASS", "No subprocess/ctypes/cffi/multiprocessing imports detected."))

    class_node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == REQUIRED_CLASS), None)
    if class_node is None:
        checks.append(Check("GomokuAI class", "FAIL", "Required class GomokuAI not found at module level."))
    else:
        checks.append(Check("GomokuAI class", "PASS", "Required GomokuAI class found."))
        methods = {n.name: n for n in class_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        checks.append(Check("Protocol methods", "PASS" if {"__init__", "get_move"}.issubset(methods) else "FAIL",
                            "__init__ and get_move found." if {"__init__", "get_move"}.issubset(methods) else "Missing required protocol method."))

    for label, pattern, must_have in [
        ("Iterative Deepening", re.compile(r"for\s+depth\s+in\s+range"), True),
        ("Alpha-Beta pruning", re.compile(r"alpha.*beta|beta.*alpha|alpha\s*>=\s*beta", re.S | re.I), True),
        ("Move Ordering", re.compile(r"_order_moves|scored\.sort", re.I), True),
        ("K-adaptive evaluation", re.compile(r"run_w|win_length|self\.win_length|_run_score", re.I), True),
        ("Transposition Table", re.compile(r"transposition|zobrist|self\.tt|_TT_EXACT", re.I), True),
        ("Tactical search / quiescence", re.compile(r"quiescence|_q_depth|_Q_DEPTH", re.I), False),
        ("PVS / aspiration window", re.compile(r"aspiration|_search_root_window|pvs|negascout", re.I), False),
        ("MCTS / UCT", re.compile(r"\bMCTS\b|Monte\s+Carlo|\bUCT\b|rollout", re.I), False),
    ]:
        found = bool(pattern.search(source))
        if label == "MCTS / UCT":
            features.append(Check(label, "PASS" if found else "INFO", "Detected MCTS/UCT terminology or implementation." if found else "Not detected; this is an optional bonus direction."))
        elif must_have:
            features.append(Check(label, "PASS" if found else "FAIL", "Implementation evidence detected." if found else "Expected implementation evidence not found."))
        else:
            features.append(Check(label, "PASS" if found else "INFO", "Implementation evidence detected." if found else "Not detected."))

    suspicious_hardcode = sum(1 for pat in HARDCODE_PATTERNS if pat.search(source))
    if suspicious_hardcode:
        checks.append(Check("N/K hard-coding heuristic", "WARN", f"{suspicious_hardcode} source pattern(s) resemble fixed board/win-length assumptions; review manually."))
    else:
        checks.append(Check("N/K hard-coding heuristic", "PASS", "No obvious fixed N/K pattern detected."))

    network_hits = sorted({tok for tok in NETWORK_TOKENS if re.search(rf"\b{re.escape(tok)}\b", source, re.I)})
    engine_hits = sorted({tok for tok in ENGINE_TOKENS if re.search(re.escape(tok), source, re.I)})
    if network_hits:
        checks.append(Check("Network token scan", "WARN", f"Network-related token(s) found in source: {', '.join(network_hits)}"))
    else:
        checks.append(Check("Network token scan", "PASS", "No obvious network-service tokens found."))
    if engine_hits:
        checks.append(Check("External-engine token scan", "WARN", f"External engine token(s) found: {', '.join(engine_hits)}"))
    else:
        checks.append(Check("External-engine token scan", "PASS", "No obvious external engine tokens found."))

    return checks, features, tree, source


def exact_signature_check(module: ModuleType) -> List[Check]:
    checks: List[Check] = []
    cls = getattr(module, REQUIRED_CLASS, None)
    if cls is None or not inspect.isclass(cls):
        checks.append(Check("Runtime class type", "FAIL", "GomokuAI is not a class."))
        return checks
    try:
        sig = inspect.signature(cls.__init__)
        names = [p.name for p in sig.parameters.values()]
        ok = names[:4] == REQUIRED_INIT
        checks.append(Check("__init__ signature", "PASS" if ok else "FAIL", f"Observed parameters: {names}"))
    except Exception as exc:
        checks.append(Check("__init__ signature", "FAIL", f"Could not inspect signature: {exc}"))
    try:
        sig = inspect.signature(cls.get_move)
        names = [p.name for p in sig.parameters.values()]
        ok = names[:4] == REQUIRED_GET_MOVE
        checks.append(Check("get_move signature", "PASS" if ok else "FAIL", f"Observed parameters: {names}"))
    except Exception as exc:
        checks.append(Check("get_move signature", "FAIL", f"Could not inspect signature: {exc}"))
    return checks


# ---------------------------------------------------------------------------
# Runtime protocol tests
# ---------------------------------------------------------------------------


def validate_move(move: Any, board: Sequence[Sequence[int]]) -> Tuple[bool, str]:
    n = len(board)
    if type(move) is not tuple or len(move) != 2:
        return False, f"return type must be a 2-tuple, got {type(move).__name__}"
    if type(move[0]) is not int or type(move[1]) is not int:
        return False, f"coordinates must be int, got ({type(move[0]).__name__}, {type(move[1]).__name__})"
    r, c = move
    if not (0 <= r < n and 0 <= c < n):
        return False, f"out of bounds: {move}"
    if board[r][c] != 0:
        return False, f"occupied cell: {move}"
    return True, "legal"


def call_ai(ai: Any, board: List[List[int]], last_opponent_move: Optional[Coord], time_limit: float,
            trace_internal_exceptions: bool = False) -> MoveRecord:
    before = board_copy(board)
    exc_text: Optional[str] = None
    internal_exceptions: List[str] = []
    old_trace = sys.gettrace()

    def tracer(frame, event, arg):
        if event == "exception" and frame.f_code.co_filename == getattr(ai.__class__, "__module__", ""):
            # Usually this comparison is not useful for dynamically loaded modules.
            pass
        return tracer

    # More reliable runtime error visibility for AIs which catch their own
    # exceptions is optional; it is not used for normal timing tests because
    # sys.settrace materially changes performance.
    if trace_internal_exceptions:
        target_file = Path(inspect.getsourcefile(ai.__class__) or "").resolve()

        def trace_fn(frame, event, arg):
            if event == "exception" and Path(frame.f_code.co_filename).resolve() == target_file:
                etype, evalue, _tb = arg
                ename = getattr(etype, "__name__", str(etype))
                if ename != "_SearchTimeout":
                    internal_exceptions.append(f"{ename}: {evalue}")
            return trace_fn
        sys.settrace(trace_fn)

    t0 = time.perf_counter()
    try:
        move = ai.get_move(board, last_opponent_move, time_limit)
    except BaseException as exc:  # evaluator only; AI itself must not leak exceptions
        exc_text = f"{type(exc).__name__}: {exc}"
        move = (-1, -1)
    finally:
        if trace_internal_exceptions:
            sys.settrace(old_trace)
    elapsed = time.perf_counter() - t0
    timeout = elapsed > time_limit
    legal, reason = validate_move(move, board)
    if not legal and exc_text is None:
        exc_text = reason
    if internal_exceptions and exc_text is None:
        exc_text = "internal exception(s): " + "; ".join(internal_exceptions[:3])
    if board != before and exc_text is None:
        exc_text = "AI modified the read-only board"
        legal = False
    stats = getattr(ai, "stats", None)
    depth = nodes = None
    if isinstance(stats, dict):
        try:
            depth = int(stats.get("depth"))
        except Exception:
            pass
        try:
            nodes = int(stats.get("nodes"))
        except Exception:
            pass
    return MoveRecord(
        player=getattr(ai, "player_id", -1),
        move=move if type(move) is tuple and len(move) == 2 else (-1, -1),
        elapsed=elapsed,
        legal=legal,
        timeout=timeout,
        exception=exc_text,
        depth=depth,
        nodes=nodes,
    )


def runtime_protocol_suite(module: ModuleType, seed: int, time_limit: float) -> List[Check]:
    checks: List[Check] = []
    cls = getattr(module, REQUIRED_CLASS, None)
    if not inspect.isclass(cls):
        return [Check("Runtime protocol", "FAIL", "GomokuAI class unavailable.")]

    configs = [(5, 3), (6, 4), (7, 3), (9, 4), (9, 5), (11, 6), (15, 5), (15, 7)]
    rng = random.Random(seed)
    failures: List[str] = []
    timings: List[float] = []

    for n, k in configs:
        for player in (1, 2):
            try:
                ai = cls(player, n, k)
            except Exception as exc:
                failures.append(f"construct N={n},K={k},P={player}: {type(exc).__name__}: {exc}")
                continue
            board, last = random_nonterminal_board(n, k, rng)
            rec = call_ai(ai, board, last, time_limit)
            timings.append(rec.elapsed)
            if not rec.legal:
                failures.append(f"illegal move N={n},K={k},P={player}: {rec.exception or rec.move}")
            elif rec.timeout:
                failures.append(f"timeout N={n},K={k},P={player}: {rec.elapsed:.4f}s > {time_limit:.4f}s")
    if failures:
        checks.append(Check("Protocol runtime across N/K", "FAIL", " | ".join(failures[:6]) + (" ..." if len(failures) > 6 else "")))
    else:
        checks.append(Check("Protocol runtime across N/K", "PASS", f"All {len(configs) * 2} constructor/get_move cases returned legal moves within the supplied time limit."))
    checks.append(Check("Runtime timing sample", "INFO", f"mean={fmt_seconds(statistics.mean(timings))}, p95={fmt_seconds(percentile(timings, 0.95))}, max={fmt_seconds(max(timings) if timings else 0.0)}"))
    return checks


def tactical_suite(module: ModuleType, seed: int) -> List[Check]:
    checks: List[Check] = []
    cls = getattr(module, REQUIRED_CLASS)
    cases = [
        (5, 3, (0, 1)), (7, 4, (0, 1)), (9, 5, (1, 1)),
        (11, 6, (1, 0)), (15, 5, (1, -1)), (15, 7, (1, 1)),
    ]
    failures: List[str] = []
    rng = random.Random(seed)
    for n, k, direction in cases:
        board, wins = make_tactical_board(n, k, 1, direction)
        try:
            ai = cls(1, n, k)
            rec = call_ai(ai, board, None, 0.25)
            if not rec.legal:
                failures.append(f"win-case N={n},K={k}: illegal ({rec.exception})")
            elif rec.move not in wins:
                failures.append(f"win-case N={n},K={k}: chose {rec.move}, winning set={sorted(wins)}")

            block_board, opp_wins = make_tactical_board(n, k, 2, direction)
            # Add a harmless target stone away from the opponent threat when possible.
            empties = empty_cells(block_board)
            rng.shuffle(empties)
            for r, c in empties:
                block_board[r][c] = 1
                if not check_win(block_board, 1, k):
                    break
                block_board[r][c] = 0
            ai2 = cls(1, n, k)
            rec2 = call_ai(ai2, block_board, None, 0.25)
            if not rec2.legal:
                failures.append(f"block-case N={n},K={k}: illegal ({rec2.exception})")
            elif rec2.move not in winning_moves(block_board, 2, k):
                failures.append(f"block-case N={n},K={k}: chose {rec2.move}, opponent winning set={sorted(winning_moves(block_board, 2, k))}")
        except Exception as exc:
            failures.append(f"N={n},K={k}: {type(exc).__name__}: {exc}")
    if failures:
        checks.append(Check("Immediate win / block", "FAIL", " | ".join(failures[:8])))
    else:
        checks.append(Check("Immediate win / block", "PASS", f"Passed {len(cases)} win cases and {len(cases)} forced-block cases."))
    return checks


# ---------------------------------------------------------------------------
# Game engine and performance evaluation
# ---------------------------------------------------------------------------


class RandomAI:
    def __init__(self, player_id: int, board_size: int, win_length: int, seed: int = 0):
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        self.rng = random.Random(seed ^ (player_id * 1009 + board_size * 9176 + win_length * 313))
        self.stats = {"depth": 0, "nodes": 0}

    def get_move(self, board, last_opponent_move, time_limit):
        moves = empty_cells(board)
        if not moves:
            raise RuntimeError("no legal moves")
        return self.rng.choice(moves)


def play_game(target_module: ModuleType, n: int, k: int, time_limit: float,
              target_player: int, seed: int, max_moves: Optional[int] = None) -> GameResult:
    cls = getattr(target_module, REQUIRED_CLASS)
    board = [[0] * n for _ in range(n)]
    target = cls(target_player, n, k)
    random_ai = RandomAI(3 - target_player, n, k, seed=seed + 91)
    players = {target_player: target, 3 - target_player: random_ai}
    last_move: Optional[Coord] = None
    records: List[MoveRecord] = []
    start = time.perf_counter()

    if max_moves is None:
        max_moves = n * n

    for ply in range(max_moves):
        pid = 1 if ply % 2 == 0 else 2
        ai = players[pid]
        rec = call_ai(ai, board, last_move, time_limit)
        rec.player = pid
        records.append(rec)
        if rec.timeout:
            # A very small tolerance reduces false positives caused by OS scheduling.
            return summarize_game("target_loss" if pid == target_player else "target_win", 3 - pid,
                                  target_player, n, k, records, f"timeout by player {pid}: {rec.elapsed:.4f}s > {time_limit:.4f}s")
        if not rec.legal:
            return summarize_game("target_loss" if pid == target_player else "target_win", 3 - pid,
                                  target_player, n, k, records, f"illegal/exception by player {pid}: {rec.exception or rec.move}")
        r, c = rec.move
        board[r][c] = pid
        if check_win(board, pid, k):
            result = "target_win" if pid == target_player else "target_loss"
            return summarize_game(result, pid, target_player, n, k, records, f"player {pid} made {k}+ in a row")
        if board_full(board):
            return summarize_game("draw", None, target_player, n, k, records, "board full")
        last_move = rec.move

    return summarize_game("error", None, target_player, n, k, records, "move cap exceeded")


def summarize_game(result: str, winner: Optional[int], target_player: int,
                   n: int, k: int, records: List[MoveRecord], reason: str) -> GameResult:
    ts = [r.elapsed for r in records]
    return GameResult(
        result=result,
        winner=winner,
        target_player=target_player,
        n=n,
        k=k,
        moves=len(records),
        reason=reason,
        average_move_time=statistics.mean(ts) if ts else 0.0,
        max_move_time=max(ts) if ts else 0.0,
        p95_move_time=percentile(ts, 0.95),
        move_records=records,
    )


def summarize_performance(games: Sequence[GameResult]) -> Dict[str, Any]:
    if not games:
        return {}
    wins = sum(g.result == "target_win" for g in games)
    losses = sum(g.result == "target_loss" for g in games)
    draws = sum(g.result == "draw" for g in games)
    errors = sum(g.result == "error" for g in games)
    times = [r.elapsed for g in games for r in g.move_records if r.player == g.target_player]
    depths = [r.depth for g in games for r in g.move_records if r.player == g.target_player and r.depth is not None]
    nodes = [r.nodes for g in games for r in g.move_records if r.player == g.target_player and r.nodes is not None]
    return {
        "games": len(games),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "errors": errors,
        "win_rate": wins / len(games),
        "score_rate": (wins + 0.5 * draws) / len(games),
        "avg_game_length": statistics.mean(g.moves for g in games),
        "avg_target_move_time": statistics.mean(times) if times else 0.0,
        "p95_target_move_time": percentile(times, 0.95),
        "max_target_move_time": max(times) if times else 0.0,
        "avg_depth": statistics.mean(depths) if depths else None,
        "max_depth": max(depths) if depths else None,
        "avg_nodes": statistics.mean(nodes) if nodes else None,
        "max_nodes": max(nodes) if nodes else None,
    }


def performance_suite(module: ModuleType, games_per_side: int, time_limit: float,
                       configs: Sequence[Tuple[int, int]], seed: int) -> Tuple[List[GameResult], Dict[str, Any]]:
    all_games: List[GameResult] = []
    by_config: Dict[str, Any] = {}
    game_index = 0
    for n, k in configs:
        cfg_games: List[GameResult] = []
        for target_player in (1, 2):
            for i in range(games_per_side):
                game_index += 1
                g = play_game(module, n, k, time_limit, target_player, seed + game_index * 9973)
                cfg_games.append(g)
                all_games.append(g)
        by_config[f"{n}x{n},K={k}"] = summarize_performance(cfg_games)
    return all_games, by_config


def self_play_game(module: ModuleType, n: int, k: int, time_limit: float, first_seed: int) -> Dict[str, Any]:
    cls = getattr(module, REQUIRED_CLASS)
    ais = {1: cls(1, n, k), 2: cls(2, n, k)}
    board = [[0] * n for _ in range(n)]
    last_move: Optional[Coord] = None
    records: List[MoveRecord] = []
    for ply in range(n * n):
        pid = 1 if ply % 2 == 0 else 2
        rec = call_ai(ais[pid], board, last_move, time_limit)
        rec.player = pid
        records.append(rec)
        if rec.timeout or not rec.legal:
            return {
                "result": "error",
                "winner": 3 - pid,
                "moves": len(records),
                "reason": f"player {pid}: {rec.exception or ('timeout' if rec.timeout else 'illegal')}"
            }
        r, c = rec.move
        board[r][c] = pid
        if check_win(board, pid, k):
            return {
                "result": "player1_win" if pid == 1 else "player2_win",
                "winner": pid,
                "moves": len(records),
                "reason": f"player {pid} won",
            }
        if board_full(board):
            return {"result": "draw", "winner": None, "moves": len(records), "reason": "board full"}
        last_move = rec.move
    return {"result": "error", "winner": None, "moves": len(records), "reason": "move cap exceeded"}


def self_play_suite(module: ModuleType, games: int, time_limit: float,
                     config: Tuple[int, int], seed: int) -> Dict[str, Any]:
    n, k = config
    results = [self_play_game(module, n, k, time_limit, seed + i * 101) for i in range(games)]
    return {
        "config": f"{n}x{n},K={k}",
        "games": games,
        "player1_wins": sum(r["winner"] == 1 for r in results),
        "player2_wins": sum(r["winner"] == 2 for r in results),
        "draws": sum(r["result"] == "draw" for r in results),
        "errors": sum(r["result"] == "error" for r in results),
        "avg_length": statistics.mean(r["moves"] for r in results) if results else 0.0,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Optional project-level checks
# ---------------------------------------------------------------------------


def project_check(project_dir: Optional[Path]) -> List[Check]:
    if project_dir is None:
        return [Check("Project-level submission", "INFO", "Skipped; use --project DIR to inspect the complete assignment folder.")]
    checks: List[Check] = []
    required = ["gomoku_ai.py", "main.py", "report.md"]
    optional = ["main_cli.py", "gomoku_game.py", "gui.py", "random_ai.py", "requirements.txt"]
    for name in required:
        p = project_dir / name
        checks.append(Check(f"Project file: {name}", "PASS" if p.exists() else "FAIL",
                            "present" if p.exists() else "required by assignment but not found"))
    present_optional = [name for name in optional if (project_dir / name).exists()]
    checks.append(Check("Optional support files", "INFO", ", ".join(present_optional) if present_optional else "None of the optional support files detected."))

    source_candidates = []
    for name in ["main.py", "main_cli.py", "gomoku_game.py", "gui.py"]:
        p = project_dir / name
        if p.exists():
            try:
                source_candidates.append(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    combined = "\n".join(source_candidates).lower()
    mode_patterns = {
        "人人模式": [r"pvp", r"human.?human", r"人人", r"person.?person", r"two.?player"],
        "人机模式": [r"pve", r"human.?ai", r"ai.?human", r"人机", r"player.?vs.?ai"],
        "机机模式": [r"eve", r"ai.?ai", r"aivsai", r"machine.?machine", r"机机", r"ai.?vs.?ai"],
    }
    for label, pats in mode_patterns.items():
        found = any(re.search(p, combined, re.I) for p in pats)
        checks.append(Check(f"Heuristic detection: {label}", "PASS" if found else "WARN",
                            "Mode-related source token detected." if found else "Could not confidently detect mode from source; manual verification required."))

    report = project_dir / "report.md"
    if report.exists():
        txt = report.read_text(encoding="utf-8", errors="ignore")
        report_tests = {
            "Report: overall design": ["总体设计", "三种模式", "architecture", "design"],
            "Report: AI algorithm": ["minimax", "alpha-beta", "alpha beta", "评估函数", "evaluation"],
            "Report: random AI experiment": ["random_ai", "random ai", "随机 ai", "20", "胜率"],
            "Report: self-play experiment": ["self-play", "self play", "自我对战", "自对战"],
            "Report: multiple N/K configs": ["(N, K)", "N/K", "board", "win", "9x9", "15x15"],
            "Report: discussion/reflection": ["讨论", "反思", "不足", "改进", "limitation"],
        }
        for label, toks in report_tests.items():
            found = any(t.lower() in txt.lower() for t in toks)
            checks.append(Check(label, "PASS" if found else "WARN", "Relevant evidence found." if found else "Could not detect required report content automatically."))
    return checks


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def status_counts(checks: Iterable[Check]) -> Dict[str, int]:
    out = {"PASS": 0, "FAIL": 0, "WARN": 0, "INFO": 0}
    for c in checks:
        out[c.status] = out.get(c.status, 0) + 1
    return out


def overall_status(result: SuiteResult) -> str:
    all_checks = result.checks + result.feature_checks + result.project_checks + result.tactical
    if any(c.status == "FAIL" for c in all_checks):
        return "FAIL"
    if any(c.status == "WARN" for c in all_checks):
        return "PASS_WITH_WARNINGS"
    return "PASS"


def md_escape(x: str) -> str:
    return x.replace("|", "\\|").replace("\n", " ")


def markdown_report(result: SuiteResult, ai_path: Path) -> str:
    st = overall_status(result)
    lines: List[str] = []
    lines.append("# Gomoku AI Evaluation Report")
    lines.append("")
    lines.append(f"**Target:** `{ai_path}`")
    lines.append(f"**Overall status:** **{st}**")
    lines.append("")
    lines.append("This report is generated by `evaluate_gomoku_ai.py`. It separates static compliance, runtime protocol behavior, tactical correctness, and game-play performance.")
    lines.append("")

    def section(title: str, checks: Sequence[Check]) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Status | Check | Details |")
        lines.append("|---|---|---|")
        for c in checks:
            lines.append(f"| {c.status} | {md_escape(c.name)} | {md_escape(c.details)} |")
        lines.append("")

    section("1. Protocol and source compliance", result.checks)
    section("2. Advanced-algorithm evidence", result.feature_checks)
    section("3. Tactical correctness", result.tactical)
    if result.project_checks:
        section("4. Project-level submission checks", result.project_checks)

    if result.games:
        lines.append("## 5. Random-AI performance")
        lines.append("")
        groups: Dict[Tuple[int, int], List[GameResult]] = {}
        for g in result.games:
            groups.setdefault((g.n, g.k), []).append(g)
        lines.append("| Config | Games | Wins | Losses | Draws | Win rate | Avg length | Avg target move | P95 move | Max move | Avg depth | Avg nodes |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for (n, k), gs in groups.items():
            s = summarize_performance(gs)
            lines.append(
                f"| {n}x{n}, K={k} | {s['games']} | {s['wins']} | {s['losses']} | {s['draws']} | "
                f"{s['win_rate']:.1%} | {s['avg_game_length']:.1f} | {fmt_seconds(s['avg_target_move_time'])} | "
                f"{fmt_seconds(s['p95_target_move_time'])} | {fmt_seconds(s['max_target_move_time'])} | "
                f"{s['avg_depth'] if s['avg_depth'] is not None else 'n/a'} | "
                f"{int(s['avg_nodes']) if s['avg_nodes'] is not None else 'n/a'} |")
        lines.append("")

    sp = result.metadata.get("self_play")
    if sp:
        lines.append("## 6. Self-play")
        lines.append("")
        lines.append(f"Config: `{sp['config']}`, games: `{sp['games']}`")
        lines.append("")
        lines.append(f"Player 1 wins: **{sp['player1_wins']}**, Player 2 wins: **{sp['player2_wins']}**, draws: **{sp['draws']}**, errors: **{sp['errors']}**, average game length: **{sp['avg_length']:.1f}** moves.")
        lines.append("")

    lines.append("## 7. Interpretation")
    lines.append("")
    if st == "FAIL":
        lines.append("At least one hard compliance or runtime check failed. Fix the failing items before treating the AI as submission-ready.")
    elif st == "PASS_WITH_WARNINGS":
        lines.append("No hard failure was detected, but one or more items require manual review. In particular, heuristic source checks cannot prove the complete game UI or report content.")
    else:
        lines.append("All automated checks passed within the selected test scope. This still does not replace the course's official arena.py or the required experiment/report evidence.")
    lines.append("")
    lines.append("### Important limitation")
    lines.append("")
    lines.append("The evaluator can verify behavior and detect strong implementation evidence, but it cannot mathematically prove the absence of every possible hard-coded tactic, external dependency, or manually implemented game-mode feature. Those items remain partly manual-review checks.")
    lines.append("")
    return "\n".join(lines)


def jsonable(result: SuiteResult) -> Dict[str, Any]:
    return {
        "checks": [asdict(x) for x in result.checks],
        "feature_checks": [asdict(x) for x in result.feature_checks],
        "tactical": [asdict(x) for x in result.tactical],
        "project_checks": [asdict(x) for x in result.project_checks],
        "games": [asdict(x) for x in result.games],
        "metadata": result.metadata,
        "overall_status": overall_status(result),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def choose_preset(name: str, user_games: Optional[int], user_time: Optional[float]) -> Tuple[int, float, List[Tuple[int, int]], int, Tuple[int, int], int]:
    if name == "smoke":
        games = user_games if user_games is not None else 2
        tl = user_time if user_time is not None else 0.10
        configs = [(5, 3), (9, 5), (15, 5)]
        self_games = 2
        self_config = (9, 5)
        return games, tl, configs, self_games, self_config, 12345
    if name == "quick":
        games = user_games if user_games is not None else 3
        tl = user_time if user_time is not None else 0.25
        configs = [(7, 4), (9, 5), (15, 5)]
        self_games = 3
        self_config = (9, 5)
        return games, tl, configs, self_games, self_config, 12345
    # assignment preset
    games = user_games if user_games is not None else 20
    tl = user_time if user_time is not None else 5.0
    # Two materially different configurations, matching the assignment's
    # requirement to compare at least two N/K configurations.
    configs = [(9, 4), (15, 5)]
    self_games = max(4, min(10, games // 2))
    self_config = (15, 5)
    return games, tl, configs, self_games, self_config, 20261011


def main() -> int:
    ap = argparse.ArgumentParser(description="Systematically evaluate a GomokuAI assignment submission.")
    ap.add_argument("--ai", default="gomoku_ai.py", help="Path to the target gomoku_ai.py")
    ap.add_argument("--project", default=None, help="Optional assignment1/ directory for project-level checks")
    ap.add_argument("--preset", choices=["smoke", "quick", "assignment"], default="quick")
    ap.add_argument("--games", type=int, default=None, help="Games per side, per configuration")
    ap.add_argument("--time-limit", type=float, default=None, help="Per-move time limit used by the evaluator")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-self-play", action="store_true")
    ap.add_argument("--no-performance", action="store_true")
    ap.add_argument("--trace-internal-exceptions", action="store_true", help="Use tracing to reveal caught target exceptions; slower")
    ap.add_argument("--out-dir", default=None, help="Output directory for Markdown/JSON reports")
    args = ap.parse_args()

    ai_path = Path(args.ai).expanduser().resolve()
    if not ai_path.exists():
        print(f"ERROR: AI file not found: {ai_path}", file=sys.stderr)
        return 2

    games_per_side, time_limit, configs, self_games, self_config, preset_seed = choose_preset(args.preset, args.games, args.time_limit)
    seed = args.seed if args.seed is not None else preset_seed
    if args.project:
        project_dir = Path(args.project).expanduser().resolve()
    else:
        project_dir = None

    result = SuiteResult()
    result.metadata.update({
        "ai_path": str(ai_path),
        "preset": args.preset,
        "games_per_side_per_config": games_per_side,
        "time_limit": time_limit,
        "seed": seed,
        "configs": configs,
        "python": sys.version,
    })

    print("=" * 78)
    print("Gomoku AI systematic evaluator")
    print("=" * 78)
    print(f"Target: {ai_path}")
    print(f"Preset: {args.preset} | game time-limit: {time_limit}s | games/side/config: {games_per_side}")
    print()

    # Static load.
    try:
        checks, features, _tree, _source = static_analysis(ai_path)
        result.checks.extend(checks)
        result.feature_checks.extend(features)
    except Exception as exc:
        result.add("Static analysis execution", "FAIL", f"{type(exc).__name__}: {exc}")
        print(f"Static analysis failed: {exc}")
        return 1

    try:
        module = load_module(ai_path)
        result.checks.extend(exact_signature_check(module))
        result.checks.extend(runtime_protocol_suite(module, seed=seed, time_limit=min(time_limit, 0.25)))
        result.tactical.extend(tactical_suite(module, seed=seed + 7))
    except Exception as exc:
        result.add("Module import/runtime setup", "FAIL", f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=1)}")
        module = None

    if module is not None and not args.no_performance:
        print("Running random-AI performance tests...")
        games, perf = performance_suite(module, games_per_side=games_per_side,
                                         time_limit=time_limit, configs=configs, seed=seed)
        result.games = games
        result.metadata["performance_by_config"] = perf

        bad_games = [g for g in games if g.result in ("target_loss", "error")]
        if bad_games:
            result.add("Random-AI game reliability", "FAIL", f"{len(bad_games)} of {len(games)} games ended in target loss/error. First: {bad_games[0].reason}")
        else:
            result.add("Random-AI game reliability", "PASS", f"No illegal move, timeout, or runtime-error game loss in {len(games)} evaluated games." )
        result.add("Random-AI performance", "INFO", "; ".join(
            f"{cfg}: win_rate={perf[cfg]['win_rate']:.1%}, avg_move={fmt_seconds(perf[cfg]['avg_target_move_time'])}, avg_len={perf[cfg]['avg_game_length']:.1f}"
            for cfg in perf
        ))

    if module is not None and not args.no_self_play:
        print("Running self-play tests...")
        sp = self_play_suite(module, games=self_games, time_limit=time_limit, config=self_config, seed=seed + 4242)
        result.metadata["self_play"] = sp
        if sp["errors"]:
            result.add("Self-play reliability", "FAIL", f"{sp['errors']} self-play game(s) had timeout/illegal/error termination.")
        else:
            result.add("Self-play reliability", "PASS", f"{sp['games']} self-play games completed without protocol errors.")

    result.project_checks = project_check(project_dir)

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else ai_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "gomoku_ai_evaluation"
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"
    md_path.write_text(markdown_report(result, ai_path), encoding="utf-8")
    json_path.write_text(json.dumps(jsonable(result), ensure_ascii=False, indent=2), encoding="utf-8")

    # Console summary.
    print()
    print("-" * 78)
    print("SUMMARY")
    print("-" * 78)
    for label, checks in [
        ("Protocol/source", result.checks),
        ("Advanced features", result.feature_checks),
        ("Tactical", result.tactical),
        ("Project", result.project_checks),
    ]:
        counts = status_counts(checks)
        print(f"{label:20s}: PASS={counts['PASS']} FAIL={counts['FAIL']} WARN={counts['WARN']} INFO={counts['INFO']}")
    print(f"Overall status        : {overall_status(result)}")
    if result.games:
        for cfg, s in result.metadata.get("performance_by_config", {}).items():
            print(f"{cfg:20s}: {s['wins']}/{s['games']} wins, {s['win_rate']:.1%} win rate, avg move {fmt_seconds(s['avg_target_move_time'])}, avg game {s['avg_game_length']:.1f} plies")
    if result.metadata.get("self_play"):
        sp = result.metadata["self_play"]
        print(f"Self-play            : P1={sp['player1_wins']} P2={sp['player2_wins']} Draw={sp['draws']} Error={sp['errors']} AvgLen={sp['avg_length']:.1f}")
    print()
    print(f"Markdown report: {md_path}")
    print(f"JSON report    : {json_path}")

    return 0 if overall_status(result) != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
