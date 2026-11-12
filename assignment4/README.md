# 医学数据的分类与回归

[实验报告](report.md) · [课程讨论题](analysis.md)

使用课程提供的 Cleveland 数据与固定五折划分。将课程原文件放在仓库根目录下的 assignment4-data/，或放在本目录下同名子目录。实验输入为 heart_cleveland.csv 和 splits.json。

在仓库根目录使用 Python 3.13 运行以下命令。

    python -m pip install -r assignment4/requirements.txt
    python assignment4/main.py

主程序将 Markdown 结果表输出到终端，并重建 figures/ 中的 18 张图。理论记号对照与分析文字保存在 report.md。classify.py、regress.py、ablations.py 分别实现分类、回归及消融实验。verification.py 核对课程基线并运行回归转分类实验。

也可使用随课程数据提供的 baselines.py 对照本项目的指标。

    python assignment4/main.py --mine-json mine.json
    cd assignment4-data
    python baselines.py --verify ../mine.json

报告中的阈值比较和调参结果采用课程固定五折，面向课程实验。参考值来源为课程提供的 baselines.py，数据来源为 UCI Heart Disease，许可为 CC BY 4.0。
