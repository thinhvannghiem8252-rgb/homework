# -*- coding: utf-8 -*-
"""run_experiments.py — 生成 report.md 所需的实验数据。

实验内容（可由命令行调整）：

    1. 目标 AI 对课程参考 random_ai.py 的胜率：每个 (N, K) 配置下
       先后手各若干局（默认 20 局），记录平均每步思考时间、平均对局长度、
       平均搜索深度 / 节点数；
    2. 目标 AI 自我对战：不同配置下各若干局，记录先后手胜负、和棋与平均长度；
    3. 不同 (N, K) 配置下的表现对比（包含在 1、2 中）；
    4. 搜索组件消融对比（深度限制 / 关闭静态战术延伸 / 关闭置换表）。

输出：
    * experiments.json —— 原始数据（便于二次统计）；
    * experiments.md   —— 汇总表（可粘贴进报告）。

用法::

    python run_experiments.py --games-per-side 20 --time 5.0
    python run_experiments.py --quick        # 冒烟：少量对局
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai_loader import call_get_move, make_ai
from gomoku_game import BLACK, DRAW, WHITE, GomokuGame

HERE = Path(__file__).resolve().parent
TARGET = HERE / "gomoku_ai.py"
RANDOM_AI = HERE / "random_ai.py"


# ---------------------------------------------------------------------------
# 单局对弈
# ---------------------------------------------------------------------------


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(p * (len(ordered) - 1)))))
    return ordered[index]


def _empty_stats() -> Dict[str, Any]:
    return {"moves": 0, "avg_time": 0.0, "p95_time": 0.0, "max_time": 0.0,
            "avg_depth": 0.0, "avg_nodes": 0.0}


def _make_ai_with_env(path, player: int, n: int, k: int,
                      env: Optional[Dict[str, str]] = None):
    """在临时环境变量下构造 AI（用于消融实验），返回 (实例, 名称)。"""
    if not env:
        return make_ai(path, player, n, k)
    saved = {key: os.environ.get(key) for key in env}
    for key, value in env.items():
        os.environ[key] = value
    try:
        return make_ai(path, player, n, k)
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def play_one(path_a, path_b, n: int, k: int, time_limit: float,
             a_player: int = BLACK, seed: int = 0,
             env_a: Optional[Dict[str, str]] = None,
             env_b: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """A 执 a_player、B 执另一方对弈一局，结果以 A 为参照。"""
    b_player = 3 - a_player
    random.seed(seed)
    try:
        ai_a, name_a = _make_ai_with_env(path_a, a_player, n, k, env_a)
        ai_b, name_b = _make_ai_with_env(path_b, b_player, n, k, env_b)
    except Exception as exc:  # noqa: BLE001
        return {"result": "error", "winner": None, "a_player": a_player,
                "moves": 0, "reason": "load failure: %r" % (exc,),
                "name_a": str(path_a), "name_b": str(path_b),
                "protocol_error": True, "offender": None,
                "a_stats": _empty_stats(), "b_stats": _empty_stats()}

    game = GomokuGame(n, k)
    ai_by_player = {a_player: ai_a, b_player: ai_b}
    name_by_player = {a_player: name_a, b_player: name_b}
    last_move: Dict[int, Optional[Tuple[int, int]]] = {BLACK: None, WHITE: None}
    times: Dict[int, List[float]] = {BLACK: [], WHITE: []}
    depths: Dict[int, List[int]] = {BLACK: [], WHITE: []}
    nodes: Dict[int, List[int]] = {BLACK: [], WHITE: []}
    winner: Optional[int] = None
    offender: Optional[int] = None
    reason = ""
    error = False

    while not game.is_over:
        player = game.current_player
        ai = ai_by_player[player]
        opponent = 3 - player
        move, elapsed, err = call_get_move(
            ai, game.board, last_move[opponent], time_limit)
        times[player].append(elapsed)
        stats = getattr(ai, "stats", None)
        if isinstance(stats, dict):
            depths[player].append(int(stats.get("depth", 0) or 0))
            nodes[player].append(int(stats.get("nodes", 0) or 0))
        if err is not None:
            winner, reason, error, offender = opponent, err, True, player
            break
        if not game.is_legal(move[0], move[1]):
            winner, reason, error, offender = opponent, "illegal move %r" % (move,), True, player
            break
        game.play(move[0], move[1])
        last_move[player] = move

    if not error:
        if game.winner == DRAW:
            result = "draw"
        elif game.winner == a_player:
            result = "a_win"
        else:
            result = "b_win"
        winner = game.winner if game.winner in (BLACK, WHITE) else None
    else:
        result = "a_loss" if winner != a_player else "a_win"

    def _stats_for(player: int) -> Dict[str, Any]:
        ts = times[player]
        return {
            "moves": len(ts),
            "avg_time": statistics.mean(ts) if ts else 0.0,
            "p95_time": _percentile(ts, 0.95),
            "max_time": max(ts) if ts else 0.0,
            "avg_depth": statistics.mean(depths[player]) if depths[player] else 0.0,
            "avg_nodes": statistics.mean(nodes[player]) if nodes[player] else 0.0,
        }

    return {
        "result": result,
        "winner": winner,
        "a_player": a_player,
        "moves": game.move_count,
        "reason": reason,
        "name_a": name_a,
        "name_b": name_b,
        "protocol_error": error,
        "offender": offender,
        "a_stats": _stats_for(a_player),
        "b_stats": _stats_for(b_player),
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


def _aggregate(games: List[Dict[str, Any]]) -> Dict[str, Any]:
    count = len(games)
    wins = sum(g["result"] == "a_win" for g in games)
    losses = sum(g["result"] in ("b_win", "a_loss") for g in games)
    draws = sum(g["result"] == "draw" for g in games)
    load_errors = sum(g["result"] == "error" for g in games)
    target_faults = sum(g.get("offender") == g.get("a_player") for g in games)
    opponent_faults = sum(g.get("protocol_error") and g.get("offender") not in (None, g.get("a_player"))
                          for g in games)
    move_times = [g["a_stats"]["avg_time"] for g in games]
    return {
        "games": count,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "load_errors": load_errors,
        "target_faults": target_faults,
        "opponent_faults": opponent_faults,
        "win_rate": (wins / count) if count else 0.0,
        "score_rate": ((wins + 0.5 * draws) / count) if count else 0.0,
        "avg_game_length": statistics.mean(g["moves"] for g in games) if games else 0.0,
        "avg_move_time": statistics.mean(move_times) if move_times else 0.0,
    }


def summarize_vs_random(games: List[Dict[str, Any]], n: int, k: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for label, side in (("target_as_black", BLACK), ("target_as_white", WHITE)):
        out[label] = _aggregate([g for g in games if g["a_player"] == side])
    out["combined"] = _aggregate(games)
    times = [g["a_stats"]["avg_time"] for g in games]
    depths = [g["a_stats"]["avg_depth"] for g in games]
    nodes = [g["a_stats"]["avg_nodes"] for g in games]
    out["config"] = "%dx%d,K=%d" % (n, n, k)
    out["avg_move_time"] = statistics.mean(times) if times else 0.0
    out["p95_move_time"] = _percentile(times, 0.95)
    out["avg_depth"] = statistics.mean(depths) if depths else 0.0
    out["avg_nodes"] = statistics.mean(nodes) if nodes else 0.0
    out["avg_game_length"] = out["combined"]["avg_game_length"]
    all_times = [value for g in games
                 for value in (g["a_stats"]["p95_time"],)]
    out["max_move_time"] = max((g["a_stats"]["max_time"] for g in games), default=0.0)
    return out


def run_vs_random(configs: List[Tuple[int, int]], games_per_side: int,
                  time_limit: float, seed: int, log=print) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    game_index = 0
    for (n, k) in configs:
        key = "%dx%d,K=%d" % (n, n, k)
        games: List[Dict[str, Any]] = []
        log("[vs random] %s: %d games/side x 2 sides, time=%.2fs"
            % (key, games_per_side, time_limit))
        for a_player in (BLACK, WHITE):
            for i in range(games_per_side):
                game_index += 1
                games.append(play_one(TARGET, RANDOM_AI, n, k, time_limit,
                                      a_player=a_player,
                                      seed=seed + game_index * 7919))
        results[key] = summarize_vs_random(games, n, k)
        results[key]["games_raw"] = games
        log("  -> win_rate=%.1f%% (B %.0f%% / W %.0f%%), avg_len=%.1f, avg_t=%.3fs, faults=%d"
            % (100.0 * results[key]["combined"]["win_rate"],
               100.0 * results[key]["target_as_black"]["win_rate"],
               100.0 * results[key]["target_as_white"]["win_rate"],
               results[key]["avg_game_length"], results[key]["avg_move_time"],
               results[key]["combined"]["target_faults"]))
    return results


def run_self_play(configs: List[Tuple[int, int]], games: int, times: List[float],
                  seed: int, log=print) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for (n, k), tl in zip(configs, times):
        key = "%dx%d,K=%d@%.2fs" % (n, n, k, tl)
        raw: List[Dict[str, Any]] = []
        log("[self-play] %s: %d games, time=%.2fs" % (key, games, tl))
        for i in range(games):
            raw.append(play_one(TARGET, TARGET, n, k, tl,
                                a_player=BLACK, seed=seed + i * 104729))
        results[key] = {
            "config": "%dx%d,K=%d" % (n, n, k),
            "time_limit": tl,
            "games": games,
            "player1_wins": sum(g["winner"] == BLACK for g in raw),
            "player2_wins": sum(g["winner"] == WHITE for g in raw),
            "draws": sum(g["result"] == "draw" for g in raw),
            "protocol_errors": sum(g["protocol_error"] for g in raw),
            "avg_length": statistics.mean(g["moves"] for g in raw) if raw else 0.0,
            "games_raw": raw,
        }
        log("  -> P1 %d : %d P2, draws=%d, avg_len=%.1f, protocol_errors=%d"
            % (results[key]["player1_wins"], results[key]["player2_wins"],
               results[key]["draws"], results[key]["avg_length"],
               results[key]["protocol_errors"]))
    return results


def run_ablation(n: int, k: int, games_per_match: int, time_limit: float,
                 seed: int, log=print) -> Dict[str, Any]:
    """默认 AI 与"组件关闭/深度受限"变体的双循环对战（A=变体，B=默认）。"""
    variants = {
        "depth1_vs_default": {"GOMOKU_AI_DEPTH": "1"},
        "no_quiescence_vs_default": {"GOMOKU_AI_NO_QSEARCH": "1"},
        "no_tt_vs_default": {"GOMOKU_AI_NO_TT": "1"},
    }
    results: Dict[str, Any] = {}
    for label, env_variant in variants.items():
        log("[ablation] %s: %d games (swap sides), time=%.2fs"
            % (label, games_per_match * 2, time_limit))
        games: List[Dict[str, Any]] = []
        for i in range(games_per_match):
            for a_player in (BLACK, WHITE):
                games.append(play_one(
                    TARGET, TARGET, n, k, time_limit, a_player=a_player,
                    seed=seed + i * 31337 + a_player,
                    env_a=env_variant, env_b=None))
        results[label] = {
            "config": "%dx%d,K=%d" % (n, n, k),
            "time_limit": time_limit,
            "games": len(games),
            "variant_wins": sum(g["result"] == "a_win" for g in games),
            "default_wins": sum(g["result"] == "b_win" for g in games),
            "draws": sum(g["result"] == "draw" for g in games),
            "protocol_errors": sum(g["protocol_error"] for g in games),
            "avg_length": statistics.mean(g["moves"] for g in games) if games else 0.0,
            "games_raw": games,
        }
        log("  -> variant %d : %d default, draws=%d"
            % (results[label]["variant_wins"], results[label]["default_wins"],
               results[label]["draws"]))
    return results


# ---------------------------------------------------------------------------
# Markdown 输出
# ---------------------------------------------------------------------------


def markdown_summary(vs_random: Dict[str, Any], self_play: Dict[str, Any],
                     ablation: Dict[str, Any], meta: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 实验数据汇总（run_experiments.py 自动生成）\n")
    lines.append("生成时间：%s\n" % meta["generated_at"])
    lines.append("目标 AI：%s\n" % meta["target"])
    lines.append("- 对随机 AI：每配置每方 %d 局，每步时限 %.2fs"
                 % (meta["games_per_side"], meta["vs_random_time"]))
    lines.append("- 自战：%s" % meta["self_play_desc"])
    lines.append("- 消融：%s" % meta.get("ablation_desc", "无"))
    lines.append("- 总耗时：%.1fs\n" % meta["total_seconds"])

    lines.append("## 1. 对 random_ai 的胜率\n")
    lines.append("| 配置 | 执黑胜率 | 执白胜率 | 合计得分率 | 平均长度 | 平均每步 | P95 每步 | 最大每步 | 平均深度 | 平均节点 | 目标失误 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, data in vs_random.items():
        lines.append("| %s | %.1f%% | %.1f%% | %.1f%% | %.1f | %.3fs | %.3fs | %.3fs | %.2f | %.0f | %d |"
                     % (key,
                        100 * data["target_as_black"]["win_rate"],
                        100 * data["target_as_white"]["win_rate"],
                        100 * data["combined"]["score_rate"],
                        data["avg_game_length"], data["avg_move_time"],
                        data["p95_move_time"], data["max_move_time"],
                        data["avg_depth"], data["avg_nodes"],
                        data["combined"]["target_faults"]))
    lines.append("")

    lines.append("## 2. 自我对战\n")
    lines.append("| 配置 | 每步时限 | 先手(黑)胜 | 后手(白)胜 | 和棋 | 协议错误 | 平均对局长度 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for key, data in self_play.items():
        lines.append("| %s | %.2fs | %d | %d | %d | %d | %.1f |"
                     % (data["config"], data["time_limit"], data["player1_wins"],
                        data["player2_wins"], data["draws"],
                        data["protocol_errors"], data["avg_length"]))
    lines.append("")

    if ablation:
        lines.append("## 3. 搜索组件消融（A=变体，B=默认完整版本，交换先后手）\n")
        lines.append("| 对局 | 变体胜 | 默认胜 | 和棋 | 协议错误 | 平均对局长度 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for key, data in ablation.items():
            lines.append("| %s | %d | %d | %d | %d | %.1f |"
                         % (key, data["variant_wins"], data["default_wins"],
                            data["draws"], data["protocol_errors"],
                            data["avg_length"]))
        lines.append("")

    lines.append("> 原始逐局数据见 experiments.json。")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="五子棋 AI 实验数据生成器")
    parser.add_argument("--games-per-side", type=int, default=20)
    parser.add_argument("--time", type=float, default=5.0,
                        help="对随机 AI 实验的每步时限（秒）")
    parser.add_argument("--self-games", type=int, default=6)
    parser.add_argument("--self-time", type=float, default=1.0)
    parser.add_argument("--self-config", default="9x5")
    parser.add_argument("--ablation-games", type=int, default=1,
                        help="每个消融对局组内每种先后手的局数")
    parser.add_argument("--ablation-time", type=float, default=0.5,
                        help="消融实验的每步时限（秒）")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--out", default="experiments")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    if args.quick:
        args.games_per_side = max(2, args.games_per_side // 5)
        args.self_games = 2
        args.ablation_games = 1

    configs = [(15, 5), (9, 4), (7, 4)]
    started = time.perf_counter()
    print("=" * 70)
    print("Gomoku AI 实验")
    print("=" * 70, flush=True)
    print("目标 AI：%s" % TARGET)
    print("对随机 AI 配置 %s，每方 %d 局，时限 %.2fs"
          % (configs, args.games_per_side, args.time), flush=True)

    vs_random = run_vs_random(configs, args.games_per_side, args.time, args.seed)
    self_n, self_k = (int(x) for x in args.self_config.lower().split("x"))
    self_play = run_self_play([(self_n, self_k), (7, 4)],
                              args.self_games, [args.self_time, 0.5],
                              args.seed + 1)
    ablation: Dict[str, Any] = {}
    if not args.skip_ablation:
        ablation = run_ablation(9, 5, args.ablation_games, args.ablation_time, args.seed + 2)

    elapsed = time.perf_counter() - started
    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target": str(TARGET),
        "games_per_side": args.games_per_side,
        "vs_random_time": args.time,
        "self_play_desc": "%s 与 7x4 各 %d 局" % (args.self_config, args.self_games),
        "ablation_desc": ("跳过" if args.skip_ablation
                          else "9x5 每步 %.2fs，每对局组每方 %d 局"
                          % (args.ablation_time, args.ablation_games)),
        "total_seconds": elapsed,
        "seed": args.seed,
        "python": sys.version,
    }
    payload = {"meta": meta, "vs_random": vs_random, "self_play": self_play,
               "ablation": ablation}

    json_path = HERE / (args.out + ".json")
    md_path = HERE / (args.out + ".md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(markdown_summary(vs_random, self_play, ablation, meta))

    print("\n完成，总耗时 %.1fs" % elapsed)
    print("已写入 %s 和 %s" % (json_path.name, md_path.name), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
