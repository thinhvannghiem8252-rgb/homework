# -*- coding: utf-8 -*-
"""main.py — 广义五子棋统一入口。

用法::

    python main.py                 # 启动图形界面（Tkinter）
    python main.py --gui           # 同上
    python main.py --cli [参数...] # 命令行模式，参数透传给 main_cli.py

命令行模式示例::

    python main.py --cli --mode pve --board 15 --win 5 --time 3 --ai gomoku_ai.py
    python main.py --cli --mode eve --board 9 --win 4 --time 1.0 --ai gomoku_ai.py

若系统缺少 tkinter，会自动退回命令行模式并打印提示。
"""

from __future__ import annotations

import sys

USAGE = """\
广义五子棋 — 统一入口

  python main.py                 启动图形界面
  python main.py --gui           同上
  python main.py --cli [参数...] 命令行模式（参数见 main_cli.py --help）

命令行常用参数：
  --mode {pvp,pve,eve}   人人 / 人机 / 机机
  --board N --win K      棋盘尺寸与连珠数
  --time T               AI 每步时限（秒）
  --ai FILE              人机模式 AI；机机模式双方共用
  --ai-black / --ai-white  机机模式双方的 AI 文件
  --games G              机机模式对局数
"""


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if args and args[0] in ("-h", "--help", "help") and "--cli" not in args:
        print(USAGE)
        return 0

    if args and args[0] == "--cli":
        from main_cli import main as cli_main
        return cli_main(args[1:])
    if "--cli" in args:
        args.remove("--cli")
        from main_cli import main as cli_main
        return cli_main(args)

    if args and args[0] not in ("--gui",):
        # 未显式指定 --gui 却带了其它参数时，提示用法而不是静默忽略。
        print("未知参数：%s\n" % " ".join(args))
        print(USAGE)
        return 2

    try:
        import tkinter  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print("未检测到 tkinter（%s），改用命令行模式。" % exc)
        from main_cli import main as cli_main
        return cli_main([])

    from gui import main as gui_main
    return gui_main()


if __name__ == "__main__":
    raise SystemExit(main())
