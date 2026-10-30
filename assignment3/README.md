# 血糖调控智能体：复现指南

课程要求保留 `assignment3/` 目录。请在其上一级目录放置课程提供的、未经修改的 `glucose_env.py` 和 `sanity_check.py`；这两个课程文件不应提交。

```text
课程仓库/
├── glucose_env.py          # 课程提供，本地运行用，不提交
├── sanity_check.py         # 课程提供，本地运行用，不提交
└── assignment3/            # 本目录及其内容
```

使用 Python 3.12，在上一级目录运行：

```bash
python -m pip install -r assignment3/requirements.txt
python sanity_check.py
python -m unittest assignment3.test_agents -v
python -m unittest assignment3.test_improvements -v
python -m assignment3.main
```

统一入口 `python -m assignment3.main` 先重新采集数据，运行消融、补充种子实验及两组在线实验，再自动运行补充改进实验，一次重建主报告引用的全部七张图，并更新 `improvements.md`。所有训练和测试种子、窗口大小、评价口径见 `report.md`。终端将打印各模型的回报。程序不会保存轨迹和模型权重；可通过 `--summary 路径.json` 在仓库外临时输出原主实验的统计摘要，该 JSON 不包含补充改进实验。固定版本与本次报告生成环境一致；不同平台的浮点与图像显示可能略有差异。

如只需原实验，可运行 `python -m assignment3.main --main-only` 重建图 1-6；如只需补充实验，可运行 `python -m assignment3.improvements`，运行学习率、重复遍历、状态历史、模型惩罚、增加数据、定向采样和在线探索对照，并重建 `improvements.md` 与图 7。默认统一入口已包含这两部分，无需再重复运行补充命令。`report.md` 是撰写好的主报告，运行命令不会覆盖其正文。补充实验使用五份独立离线训练数据及每组固定的在线训练步数，评估定义与限制详见补充报告。以上改进仅供比较，不替换课程评分所需的原始算法接口。

模拟器仅用于教学研究，实验结果不构成临床建议。作业手册要求独立完成；请根据课程对 AI 辅助和提交的规定自行审阅、复现并决定如何披露或使用这些材料。
