# -*- coding: utf-8 -*-
"""main_cli.py — 广义五子棋命令行程序（人人 / 人机 / 机机）。

三种模式：

    * pvp —— 人人对战：两名玩家轮流输入坐标；
    * pve —— 人机对战：玩家执指定棋色，你的 AI（或任意协议 AI）执另一方；
    * eve —— 机机对战：加载两个符合统一协议的 AI 文件自动对下。

棋盘尺寸 N 与连珠数 K 完全由参数决定，例如::

    # 人人对战，15x15 五连
    python main_cli.py --mode pvp --board 15 --win 5

    # 人机对战，玩家执白，AI 执黑，每步 3 秒
    python main_cli.py --mode pve --board 15 --win 5 --time 3 --ai gomoku_ai.py --human-color white

    # 机机对战，9x9 四连，每步 1 秒，交换先后手下两局
    python main_cli.py --mode eve --board 9 --win 4 --time 1 --ai-black gomoku_ai.py --ai-white random_ai.py --games 2

对局中玩家可以输入下列命令：

    <row> <col>   落子，例如 7 7 或 7,7
    undo          悔棋（人机模式会一次撤销 AI 和你各一步）
    board         重新打印棋盘
    help          查看帮助
    quit          退出
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from typing import List, Optional, Tuple

from ai_loader import call_get_move, describe_ai_stats, make_ai
from gomoku_game import (
    BLACK, DRAW, EMPTY, PLAYER_NAME, STONE_CHAR, WHITE, GomokuGame,
    IllegalMoveError, other_player,
)

MAX_BOARD = 25  # 仅为防止误输入超大棋盘；协议本身允许"其他取值"

HELP_TEXT = """\
输入 row col 落子（行列均从 0 开始，例如 7 7）。
坐标也可以写成 7,7 / 7,7 这类形式，允许空格。
其它命令：undo（悔棋）、board（重画棋盘）、help（帮助）、quit（退出）。"""


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def parse_move(text: str, board_size: int) -> Tuple[int, int]:
    """解析玩家输入的坐标；失败时抛出 ValueError。"""
    cleaned = text.replace(",", " ").replace("，", " ").split()
    if len(cleaned) != 2:
        raise ValueError("请输入两个整数坐标，例如 7 7")
    try:
        row, col = int(cleaned[0]), int(cleaned[1])
    except ValueError:
        raise ValueError("坐标必须是整数")
    if not (0 <= row < board_size and 0 <= col < board_size):
        raise ValueError("坐标超出范围，应在 0 到 %d 之间" % (board_size - 1))
    return row, col


def print_board(game: GomokuGame, header: Optional[str] = None) -> None:
    if header:
        print(header)
    print(game.render())
    if not game.is_over:
        print("轮到 %s" % PLAYER_NAME[game.current_player])
    else:
        print(game.result_text())


def _player_arg(value: str) -> int:
    table = {"black": BLACK, "b": BLACK, "黑": BLACK, "1": BLACK,
             "white": WHITE, "w": WHITE, "白": WHITE, "2": WHITE}
    key = value.strip().lower()
    if key not in table:
        raise argparse.ArgumentTypeError(
            "棋色只能是 black/white 或 1/2，收到 %r" % value)
    return table[key]


def _positive_time(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("时间必须是数字")
    if seconds <= 0:
        raise argparse.ArgumentTypeError("时间必须大于 0")
    return seconds


def read_human_command(game: GomokuGame, human_player: int) -> Tuple[str, Optional[Tuple[int, int]]]:
    """读取玩家输入，返回 (命令, 坐标)。命中有：move/undo/board/help/quit。"""
    while True:
        try:
            raw = input("请落子（%s）[row col / help]： " % PLAYER_NAME[human_player]).strip()
        except EOFError:
            return "quit", None
        if not raw:
            continue
        lowered = raw.lower()
        if lowered in ("q", "quit", "exit"):
            return "quit", None
        if lowered in ("h", "help", "?"):
            print(HELP_TEXT)
            continue
        if lowered in ("undo", "u"):
            return "undo", None
        if lowered in ("board", "b"):
            return "board", None
        try:
            return "move", parse_move(raw, game.board_size)
        except ValueError as exc:
            print("无效输入：%s" % exc)


def _ai_play(game: GomokuGame, ai, name: str, time_limit: float,
             verbose: bool) -> Tuple[Optional[Tuple[int, int]], Optional[str], float]:
    """让 AI 落子；返回 (move, error, elapsed)。error 非空表示判负。"""
    move, elapsed, error = call_get_move(
        ai, game.board, game.last_move, time_limit)
    if error is not None:
        return None, "%s %s" % (name, error), elapsed
    if not game.is_legal(move[0], move[1]):
        return None, "%s 返回非法落子 %r" % (name, move), elapsed
    game.play(move[0], move[1])
    if verbose:
        print("  [%s] 落子 (%d, %d)，用时 %.3fs" % (name, move[0], move[1], elapsed))
    return move, None, elapsed


# ---------------------------------------------------------------------------
# 人人对战
# ---------------------------------------------------------------------------


def run_pvp(args: argparse.Namespace) -> int:
    game = GomokuGame(args.board, args.win)
    print("=== 人人对战 | 棋盘 %dx%d | 连珠 K=%d ===" % (args.board, args.board, args.win))
    print_board(game)

    while not game.is_over:
        player = game.current_player
        command, move = read_human_command(game, player)
        if command == "quit":
            print("已退出对局。")
            return 0
        if command == "board":
            print_board(game)
            continue
        if command == "undo":
            undone = game.undo(1)
            print("已撤销：" + (", ".join(map(str, undone)) if undone else "无棋可悔"))
            print_board(game)
            continue
        try:
            game.play(move[0], move[1])
        except IllegalMoveError as exc:
            print("非法落子：%s" % exc)
            continue
        print_board(game)

    print("对局结束：%s" % game.result_text())
    print(game.stats_summary())
    return 0


# ---------------------------------------------------------------------------
# 人机对战
# ---------------------------------------------------------------------------


def run_pve(args: argparse.Namespace) -> int:
    human = args.human_color
    ai_player = other_player(human)
    game = GomokuGame(args.board, args.win)
    try:
        ai, ai_name = make_ai(args.ai, ai_player, args.board, args.win)
    except Exception as exc:  # noqa: BLE001
        print("加载 AI 失败：%s" % exc, file=sys.stderr)
        return 2

    print("=== 人机对战 | 棋盘 %dx%d | 连珠 K=%d | AI=%s（%s）==="
          % (args.board, args.board, args.win, ai_name, PLAYER_NAME[ai_player]))
    print("你执 %s。" % PLAYER_NAME[human])
    print_board(game)

    while not game.is_over:
        player = game.current_player
        if player == human:
            command, move = read_human_command(game, human)
            if command == "quit":
                print("已退出对局。")
                return 0
            if command == "board":
                print_board(game)
                continue
            if command == "undo":
                # 一次撤销 AI 与人类各一步，重新轮到人类。
                steps = 2 if game.move_count >= 2 else game.move_count
                game.undo(steps)
                print_board(game)
                continue
            try:
                game.play(move[0], move[1])
            except IllegalMoveError as exc:
                print("非法落子：%s" % exc)
                continue
            print_board(game)
        else:
            print("AI（%s）思考中..." % ai_name)
            _move, error, _elapsed = _ai_play(
                game, ai, ai_name, args.time, verbose=True)
            if error:
                print("AI 出错：%s —— 判定 %s 获胜。" % (error, PLAYER_NAME[human]))
                return 0
            print_board(game)

    print("对局结束：%s" % game.result_text())
    print(game.stats_summary())
    stats = describe_ai_stats(ai)
    if stats:
        print("AI 统计：%s" % stats)
    return 0


# ---------------------------------------------------------------------------
# 机机对战
# ---------------------------------------------------------------------------


def run_eve(args: argparse.Namespace) -> int:
    # --ai 作为双方的缺省 AI：可单独给出（自战），也可只补充黑方或白方。
    default_ai = args.ai
    path_black = args.ai_black or default_ai
    path_white = args.ai_white or default_ai
    if not path_black or not path_white:
        print("机机模式需要 --ai（同一 AI 自战），"
              "或为黑/白双方分别给出 --ai-black 与 --ai-white。", file=sys.stderr)
        return 2

    if args.seed is not None:
        random.seed(args.seed)

    print("=== 机机对战 | 棋盘 %dx%d | 连珠 K=%d | 每步时限 %.2fs | %d 局 ==="
          % (args.board, args.board, args.win, args.time, args.games))
    print("黑方 AI：%s   白方 AI：%s" % (path_black, path_white))

    score = {}
    results = []
    for game_index in range(1, args.games + 1):
        # 偶数局交换先后手，保证公平。
        if game_index % 2 == 1:
            black_path, white_path = path_black, path_white
        else:
            black_path, white_path = path_white, path_black

        try:
            black_ai, black_name = make_ai(black_path, BLACK, args.board, args.win)
            white_ai, white_name = make_ai(white_path, WHITE, args.board, args.win)
        except Exception as exc:  # noqa: BLE001
            print("加载 AI 失败：%s" % exc, file=sys.stderr)
            return 2

        game = GomokuGame(args.board, args.win)
        actors = {BLACK: (black_ai, black_name), WHITE: (white_ai, white_name)}
        score.setdefault(black_name, 0.0)
        score.setdefault(white_name, 0.0)

        print("\n--- 第 %d/%d 局：%s (X) vs %s (O) ---"
              % (game_index, args.games, black_name, white_name))
        if not args.quiet:
            print_board(game)

        winner, reason = EMPTY, ""
        while not game.is_over:
            player = game.current_player
            ai, name = actors[player]
            if not args.quiet:
                print("轮到 %s..." % name)
            _move, error, _elapsed = _ai_play(
                game, ai, name, args.time, verbose=not args.quiet)
            if error:
                winner, reason = other_player(player), error
                break
            if not args.quiet:
                print_board(game)

        if winner == EMPTY:
            winner = game.winner
            if winner == DRAW:
                reason = "和棋（棋盘下满）"
            else:
                reason = "连成 %d 子" % args.win

        if winner == DRAW:
            score[black_name] += 0.5
            score[white_name] += 0.5
            outcome = "和棋"
        elif winner == BLACK:
            score[black_name] += 1.0
            outcome = "黑方 %s 获胜" % black_name
        else:
            score[white_name] += 1.0
            outcome = "白方 %s 获胜" % white_name
        results.append((game_index, black_name, white_name, outcome,
                        game.move_count, reason))
        print("第 %d 局结果：%s（%s，共 %d 手）"
              % (game_index, outcome, reason, game.move_count))

    print("\n" + "=" * 20 + " 比赛结果 " + "=" * 20)
    for index, black_name, white_name, outcome, moves, reason in results:
        print("Game %d: %s (X) vs %s (O) -> %s [%s], %d moves"
              % (index, black_name, white_name, outcome, reason, moves))
    print("Match score: " + "  ".join(
        "%s %.1f" % (name, value) for name, value in score.items()))
    return 0


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main_cli.py",
        description="广义五子棋命令行程序：人人 / 人机 / 机机三种模式（N、K 可配置）。")
    parser.add_argument("--mode", choices=("pvp", "pve", "eve"), default="pve",
                        help="对战模式：pvp 人人 / pve 人机 / eve 机机（默认 pve）")
    parser.add_argument("--board", type=int, default=15,
                        help="棋盘边长 N（默认 15）")
    parser.add_argument("--win", type=int, default=5,
                        help="连珠数 K（默认 5）")
    parser.add_argument("--time", type=_positive_time, default=5.0,
                        help="AI 每步时限（秒，默认 5.0）")
    parser.add_argument("--ai", default=None,
                        help="人机模式使用的 AI 文件；机机模式下可同时作为双方 AI")
    parser.add_argument("--ai-black", default=None,
                        help="机机模式黑方 AI 文件")
    parser.add_argument("--ai-white", default=None,
                        help="机机模式白方 AI 文件")
    parser.add_argument("--human-color", type=_player_arg, default=BLACK,
                        help="人机模式中人类执子：black/white（默认 black）")
    parser.add_argument("--games", type=int, default=2,
                        help="机机模式对局数，偶数局交换先后手（默认 2）")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子（影响随机 AI，便于复现）")
    parser.add_argument("--quiet", action="store_true",
                        help="机机模式只输出结果，不逐步打印棋盘")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not (3 <= args.board <= MAX_BOARD):
        parser.error("--board 必须在 3 到 %d 之间" % MAX_BOARD)
    if not (3 <= args.win <= args.board):
        parser.error("必须满足 3 <= --win <= --board")
    if args.games < 1:
        parser.error("--games 必须 >= 1")

    if args.mode == "pvp":
        return run_pvp(args)
    if args.mode == "pve":
        if not args.ai:
            parser.error("人机模式必须用 --ai 指定 AI 文件")
        return run_pve(args)
    return run_eve(args)


if __name__ == "__main__":
    sys.exit(main())
