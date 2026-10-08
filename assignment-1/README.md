# 广义五子棋（Assignment 1）

在 N x N 棋盘上、连成 K 子获胜的广义五子棋，支持三种模式：
人人对战 / 人机对战 / 机机对战。(N, K) 完全可配置，
不写死尺寸或连珠数。

## 文件结构

| 文件 | 说明 |
|---|---|
| gomoku_ai.py | 统一对战协议 v1 的 AI（MiniMax + Alpha-Beta + 迭代加深 + PVS + TT + 战术延伸） |
| gomoku_game.py | 棋局引擎：落子、K 连判定、和棋判定、悔棋、渲染 |
| main.py | 统一入口：默认启动 GUI，加 --cli 进入命令行 |
| main_cli.py | 命令行程序（人人 / 人机 / 机机） |
| gui.py | Tkinter 图形界面 |
| ai_loader.py | 统一协议加载器（看门狗超时、异常隔离） |
| random_ai.py | 课程提供的随机 AI（测试基线） |
| arena.py | 课程提供的裁判程序 |
| run_experiments.py | 生成 report.md 所需的实验数据 |
| make_figures.py | 由实验数据生成报告插图（figures/） |
| figures/ | 报告插图（图 1–图 6） |
| evaluate_gomoku_ai.py | 自编的系统化评测脚本 |
| report.md | 实验报告 |
| tests/ | 单元测试与集成测试 |

## 快速开始

    # 图形界面（人人 / 人机 / 机机，界面内可配置 N、K、时限与 AI 文件）
    python main.py

    # 人机对战：玩家执黑，AI 执白
    python main.py --cli --mode pve --board 15 --win 5 --time 3 --ai gomoku_ai.py

    # 人人对战
    python main.py --cli --mode pvp --board 15 --win 5

    # 机机对战：9x9 四连，每步 1 秒，交换先后手
    python main.py --cli --mode eve --board 9 --win 4 --time 1 \
        --ai-black gomoku_ai.py --ai-white random_ai.py --games 2

    # 用课程裁判程序与随机 AI 对战
    python arena.py gomoku_ai.py random_ai.py --board 15 --win 5

## 运行测试

    python -m unittest discover -s tests -v

## 依赖

仅使用 Python 标准库，详见 requirements.txt。
