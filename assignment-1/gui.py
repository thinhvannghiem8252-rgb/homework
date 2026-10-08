# -*- coding: utf-8 -*-
"""gui.py — 广义五子棋图形界面（Tkinter），支持人人 / 人机 / 机机三种模式。

界面特点：

    * 顶部设置区可调棋盘 N、连珠 K、AI 每步时限，并可选择 AI 文件；
    * 鼠标点击交叉点落子；最后一手用红点标记，获胜连珠用红线高亮；
    * 人机 / 机机模式中 AI 在后台线程思考，界面不会卡死；
    * 机机模式自动连续对局，可设置落子间隔。

运行::

    python main.py            # 默认启动 GUI
    python gui.py             # 直接启动 GUI
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional, Tuple

from ai_loader import call_get_move, make_ai
from gomoku_game import (
    BLACK, DRAW, EMPTY, PLAYER_NAME, WHITE, GameError, GomokuGame,
    other_player,
)

HERE = Path(__file__).resolve().parent

WOOD = "#e0b46a"
GRID = "#5b4322"
BLACK_FILL = "#1b1b1b"
WHITE_FILL = "#f7f7f7"
MARK = "#d33a2c"
WIN_COLOR = "#c62828"
STAR_COLOR = "#3d2c12"


class GomokuApp:
    """把 GomokuGame 引擎与 Tkinter 界面连接起来的应用对象。"""

    def __init__(self, root: tk.Tk, autostart: bool = False) -> None:
        self.root = root
        root.title("广义五子棋 Gomoku — 人人 / 人机 / 机机")
        self.game: Optional[GomokuGame] = None
        self.ai_by_player: Dict[int, Tuple[object, str]] = {}
        self.name_by_player: Dict[int, str] = {}
        self.human_player = BLACK
        self.thinking = False
        self.auto_mode = False
        self.result_queue: "queue.Queue" = queue.Queue()
        self._generation = 0
        self._geom: Tuple[float, float, int] = (30.0, 40.0, 15)

        # 可配置项。
        self.mode = tk.StringVar(value="pve")
        self.board_size = tk.IntVar(value=15)
        self.win_length = tk.IntVar(value=5)
        self.time_limit = tk.DoubleVar(value=5.0)
        self.human_color = tk.StringVar(value="black")
        self.status = tk.StringVar(value="准备开始")
        self.ai_path = tk.StringVar(value=str(HERE / "gomoku_ai.py"))
        self.black_ai_path = tk.StringVar(value=str(HERE / "gomoku_ai.py"))
        self.white_ai_path = tk.StringVar(value=str(HERE / "random_ai.py"))
        self.eve_delay = tk.IntVar(value=250)

        self._build_ui()
        self._on_mode_change()

    # ------------------------------------------------------------------
    # 界面构建
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=8)
        outer.pack(fill="both", expand=True)

        controls = ttk.LabelFrame(outer, text="对局设置", padding=6)
        controls.pack(fill="x")

        mode_row = ttk.Frame(controls)
        mode_row.pack(fill="x", pady=2)
        ttk.Label(mode_row, text="模式：").pack(side="left")
        for text, value in (("人机对战", "pve"), ("人人对战", "pvp"),
                            ("机机对战", "eve")):
            ttk.Radiobutton(mode_row, text=text, value=value,
                            variable=self.mode,
                            command=self._on_mode_change).pack(side="left")

        cfg = ttk.Frame(controls)
        cfg.pack(fill="x", pady=2)
        ttk.Label(cfg, text="棋盘 N：").pack(side="left")
        ttk.Spinbox(cfg, from_=5, to=25, width=4,
                    textvariable=self.board_size).pack(side="left")
        ttk.Label(cfg, text="  连珠 K：").pack(side="left")
        ttk.Spinbox(cfg, from_=3, to=25, width=4,
                    textvariable=self.win_length).pack(side="left")
        ttk.Label(cfg, text="  时限(秒)：").pack(side="left")
        ttk.Spinbox(cfg, from_=0.1, to=30, increment=0.1, width=5,
                    textvariable=self.time_limit).pack(side="left")
        ttk.Label(cfg, text="  人类执：").pack(side="left")
        ttk.Combobox(cfg, values=("black", "white"), width=6,
                     state="readonly",
                     textvariable=self.human_color).pack(side="left")
        ttk.Button(cfg, text="开始新对局", command=self.new_game).pack(
            side="left", padx=8)
        ttk.Button(cfg, text="悔棋", command=self.undo).pack(side="left")

        ai_container = ttk.Frame(controls)
        ai_container.pack(fill="x", pady=2)
        self.ai_container = ai_container

        self.pve_frame = ttk.Frame(ai_container)
        ttk.Label(self.pve_frame, text="AI 文件：").pack(side="left")
        ttk.Entry(self.pve_frame, textvariable=self.ai_path).pack(
            side="left", fill="x", expand=True)
        ttk.Button(self.pve_frame, text="浏览…",
                   command=lambda: self._browse(self.ai_path)).pack(side="left")

        self.eve_frame = ttk.Frame(ai_container)
        ttk.Label(self.eve_frame, text="黑方 AI：").pack(side="left")
        ttk.Entry(self.eve_frame, textvariable=self.black_ai_path).pack(
            side="left", fill="x", expand=True)
        ttk.Button(self.eve_frame, text="浏览…",
                   command=lambda: self._browse(self.black_ai_path)).pack(side="left")
        ttk.Label(self.eve_frame, text="  白方 AI：").pack(side="left")
        ttk.Entry(self.eve_frame, textvariable=self.white_ai_path).pack(
            side="left", fill="x", expand=True)
        ttk.Button(self.eve_frame, text="浏览…",
                   command=lambda: self._browse(self.white_ai_path)).pack(side="left")
        ttk.Label(self.eve_frame, text="  落子间隔(ms)：").pack(side="left")
        ttk.Spinbox(self.eve_frame, from_=0, to=3000, increment=50, width=5,
                    textvariable=self.eve_delay).pack(side="left")

        ttk.Label(outer, textvariable=self.status, anchor="w").pack(
            fill="x", pady=4)

        self.canvas = tk.Canvas(outer, width=680, height=680, bg=WOOD,
                                highlightthickness=1,
                                highlightbackground="#7a6a4f")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Configure>", lambda _event: self._draw())

    def _on_mode_change(self) -> None:
        self.pve_frame.pack_forget()
        self.eve_frame.pack_forget()
        mode = self.mode.get()
        if mode == "pve":
            self.pve_frame.pack(fill="x")
        elif mode == "eve":
            self.eve_frame.pack(fill="x")
        self._describe_players()

    def _browse(self, variable: tk.StringVar) -> None:
        chosen = filedialog.askopenfilename(
            initialdir=str(HERE), title="选择 AI 文件",
            filetypes=[("Python 文件", "*.py"), ("所有文件", "*.*")])
        if chosen:
            variable.set(chosen)

    # ------------------------------------------------------------------
    # 对局控制
    # ------------------------------------------------------------------

    def _read_config(self):
        try:
            n = int(self.board_size.get())
            k = int(self.win_length.get())
            t = float(self.time_limit.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("参数错误", "N、K、时限必须是数字。")
            return None
        if not (3 <= n <= 25):
            messagebox.showerror("参数错误", "棋盘 N 必须在 3 到 25 之间。")
            return None
        if not (3 <= k <= n):
            messagebox.showerror("参数错误", "必须满足 3 <= K <= N。")
            return None
        if t <= 0:
            messagebox.showerror("参数错误", "每步时限必须大于 0。")
            return None
        return n, k, t

    def new_game(self) -> None:
        self._generation += 1
        self.thinking = False
        self.auto_mode = False
        self.ai_by_player = {}
        self.name_by_player = {}
        self._discard_pending_results()

        config = self._read_config()
        if config is None:
            return
        n, k, _t = config
        try:
            self.game = GomokuGame(n, k)
        except GameError as exc:
            messagebox.showerror("参数错误", str(exc))
            return

        mode = self.mode.get()
        if mode == "pve":
            self.human_player = (BLACK if self.human_color.get() == "black"
                                 else WHITE)
            ai_player = other_player(self.human_player)
            try:
                ai, name = make_ai(self.ai_path.get(), ai_player, n, k)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("加载 AI 失败", str(exc))
                self.game = None
                self._draw()
                return
            self.ai_by_player[ai_player] = (ai, name)
            self.name_by_player[ai_player] = name
        elif mode == "eve":
            self.auto_mode = True
            try:
                black_ai, black_name = make_ai(self.black_ai_path.get(), BLACK, n, k)
                white_ai, white_name = make_ai(self.white_ai_path.get(), WHITE, n, k)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("加载 AI 失败", str(exc))
                self.game = None
                self._draw()
                return
            self.ai_by_player = {BLACK: (black_ai, black_name),
                                 WHITE: (white_ai, white_name)}
            self.name_by_player = {BLACK: black_name, WHITE: white_name}

        self._draw()
        self._describe_players()
        self._maybe_step()

    def _describe_players(self) -> None:
        if self.game is None:
            return
        mode = self.mode.get()
        if mode == "pvp":
            self.status.set("人人对战：%s。点击棋盘落子。" % self.game.stats_summary())
        elif mode == "pve":
            ai_name = self.name_by_player.get(other_player(self.human_player), "AI")
            self.status.set("人机对战：你执 %s，AI = %s。%s"
                            % (PLAYER_NAME[self.human_player], ai_name,
                               self.game.stats_summary()))
        else:
            self.status.set("机机对战：X = %s，O = %s。%s"
                            % (self.name_by_player.get(BLACK, "?"),
                               self.name_by_player.get(WHITE, "?"),
                               self.game.stats_summary()))

    def undo(self) -> None:
        if self.game is None or self.thinking:
            return
        if self.mode.get() == "eve":
            self.status.set("机机模式暂不支持悔棋。")
            return
        self._generation += 1
        self.thinking = False
        steps = 2 if self.mode.get() == "pve" else 1
        self.game.undo(steps)
        self._draw()
        self._describe_players()
        self._maybe_step()

    def _on_click(self, event) -> None:
        if self.game is None or self.game.is_over or self.thinking:
            return
        mode = self.mode.get()
        if mode == "eve":
            return
        if mode == "pve" and self.game.current_player != self.human_player:
            return
        margin, cell, n = self._geom
        if cell <= 0:
            return
        col = int(round((event.x - margin) / cell))
        row = int(round((event.y - margin) / cell))
        if not (0 <= row < n and 0 <= col < n):
            return
        x = margin + col * cell
        y = margin + row * cell
        if abs(event.x - x) > cell * 0.5 or abs(event.y - y) > cell * 0.5:
            return
        if not self.game.is_legal(row, col):
            return
        self.game.play(row, col)
        self._draw()
        self._maybe_step()

    # ------------------------------------------------------------------
    # AI 调度（后台线程 + after 轮询）
    # ------------------------------------------------------------------

    def _maybe_step(self) -> None:
        if self.game is None:
            return
        if self.game.is_over:
            self._announce()
            return
        mode = self.mode.get()
        player = self.game.current_player
        if mode == "pvp":
            self.status.set("轮到 %s。点击棋盘落子。" % PLAYER_NAME[player])
            return
        if mode == "pve" and player == self.human_player:
            self.status.set("轮到你（%s）。点击棋盘落子。" % PLAYER_NAME[player])
            return
        name = self.name_by_player.get(player, "AI")
        self.status.set("%s 思考中…" % name)
        delay = int(self.eve_delay.get()) if mode == "eve" else 30
        generation = self._generation
        self.root.after(max(0, delay),
                        lambda: self._start_ai(player, generation))

    def _start_ai(self, player: int, generation: int) -> None:
        if generation != self._generation or self.game is None:
            return
        if self.game.is_over or self.thinking:
            return
        entry = self.ai_by_player.get(player)
        if entry is None:
            return
        ai, _name = entry

        # Tkinter 对象只能由主线程访问。在线程启动前读取配置并
        # 复制棋局快照，避免后台线程因跨线程访问 Tcl/Tk 而卡住。
        try:
            limit = float(self.time_limit.get())
        except (tk.TclError, ValueError):
            limit = 5.0
        board_snapshot = [row[:] for row in self.game.board]
        last_move = self.game.last_move

        self.thinking = True
        thread = threading.Thread(
            target=self._ai_worker,
            args=(player, ai, board_snapshot, last_move, limit, generation),
            daemon=True,
        )
        thread.start()
        self.root.after(30, lambda: self._poll(player, generation))

    def _ai_worker(self, player: int, ai, board, last_move,
                   limit: float, generation: int) -> None:
        """在后台执行 AI；这里不得读取任何 Tkinter 或游戏 UI 状态。"""
        move, elapsed, error = call_get_move(ai, board, last_move, limit)
        self.result_queue.put((player, move, elapsed, error, generation))

    def _discard_pending_results(self) -> None:
        """移除上一局遗留的 AI 结果，防止其终止新一局的轮询。"""
        while True:
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                return

    def _poll(self, player: int, generation: int) -> None:
        if generation != self._generation:
            return
        try:
            item = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(30, lambda: self._poll(player, generation))
            return
        got_player, move, elapsed, error, item_generation = item
        if item_generation != self._generation:
            # 旧对局的后台线程可能在新对局开始后才结束。忽略该结果，
            # 但保持当前对局的轮询，不能让新 AI 永远停在“思考中”。
            self.root.after(0, lambda: self._poll(player, generation))
            return
        self.thinking = False
        if self.game is None:
            return
        name = self.name_by_player.get(got_player, "AI")
        if error is not None:
            self.game.winner = other_player(got_player)
            self.game.winning_line = []
            self._draw()
            messagebox.showinfo("AI 判负",
                                "%s 出现 %s，判定对手获胜。" % (name, error))
            self._announce()
            return
        if not self.game.is_legal(move[0], move[1]):
            self.game.winner = other_player(got_player)
            self.game.winning_line = []
            self._draw()
            messagebox.showinfo("AI 判负",
                                "%s 返回非法落子 %r。" % (name, move))
            self._announce()
            return
        self.game.play(move[0], move[1])
        self._draw()
        if not self.game.is_over:
            self.status.set("%s 落子 (%d, %d)，用时 %.3fs。"
                            % (name, move[0], move[1], elapsed))
        self._maybe_step()

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------

    def _draw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        if self.game is None:
            return
        n = self.game.board_size
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        if width <= 1:
            width = int(canvas["width"])
        if height <= 1:
            height = int(canvas["height"])
        size = max(200, min(width, height))
        margin = max(26.0, size * 0.07)
        span = max(1, n - 1)
        cell = (size - 2 * margin) / span
        self._geom = (margin, cell, n)

        end = margin + span * cell
        for i in range(n):
            pos = margin + i * cell
            canvas.create_line(margin, pos, end, pos, fill=GRID)
            canvas.create_line(pos, margin, pos, end, fill=GRID)
            canvas.create_text(margin + i * cell, margin * 0.55, text=str(i),
                               fill="#333", font=("Arial", 9))
            canvas.create_text(margin * 0.5, margin + i * cell, text=str(i),
                               fill="#333", font=("Arial", 9))

        # 天元 / 星位（仅在棋盘足够大时）。
        if n >= 13:
            center = (n - 1) // 2
            star = center if n % 2 == 1 else None
            if star is not None:
                for (rr, cc) in ((star, star),):
                    x = margin + cc * cell
                    y = margin + rr * cell
                    canvas.create_oval(x - 3, y - 3, x + 3, y + 3,
                                       fill=STAR_COLOR, outline="")

        radius = max(4.0, cell * 0.42)
        for row in range(n):
            for col in range(n):
                value = self.game.board[row][col]
                if value == EMPTY:
                    continue
                x = margin + col * cell
                y = margin + row * cell
                if value == BLACK:
                    canvas.create_oval(x - radius, y - radius, x + radius,
                                       y + radius, fill=BLACK_FILL, outline="#000")
                else:
                    canvas.create_oval(x - radius, y - radius, x + radius,
                                       y + radius, fill=WHITE_FILL, outline="#555")

        if self.game.last_move is not None:
            row, col = self.game.last_move
            x = margin + col * cell
            y = margin + row * cell
            d = max(2.0, radius * 0.3)
            canvas.create_oval(x - d, y - d, x + d, y + d, fill=MARK, outline="")

        if len(self.game.winning_line) >= 2:
            (r0, c0) = self.game.winning_line[0]
            (r1, c1) = self.game.winning_line[-1]
            canvas.create_line(margin + c0 * cell, margin + r0 * cell,
                               margin + c1 * cell, margin + r1 * cell,
                               fill=WIN_COLOR, width=4)

    def _announce(self) -> None:
        if self.game is None:
            return
        text = self.game.result_text() + "  " + self.game.stats_summary()
        self.status.set(text)
        messagebox.showinfo("对局结束", text)


def main(argv=None) -> int:
    root = tk.Tk()
    app = GomokuApp(root)
    app.new_game()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
