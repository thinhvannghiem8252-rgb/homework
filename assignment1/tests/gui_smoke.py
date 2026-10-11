# -*- coding: utf-8 -*-
"""GUI 冒烟测试：不进入 mainloop，仅构造窗口并模拟一次点击。"""
import tkinter as tk
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gui import GomokuApp

root = tk.Tk()
root.withdraw()
app = GomokuApp(root)
app.mode.set("pvp")
app.board_size.set(9)
app.win_length.set(5)
app.new_game()
assert app.game is not None, "game not created"
margin, cell, n = app._geom
assert n == 9

class Event:
    x = margin
    y = margin

app._on_click(Event())
assert app.game.board[0][0] == 1, app.game.board
app._draw()
root.update()
# 修改配置后重开
app.board_size.set(5)
app.win_length.set(3)
app.new_game()
assert app.game.board_size == 5 and app.game.win_length == 3
root.update()
root.destroy()
print("GUI_SMOKE_OK")
