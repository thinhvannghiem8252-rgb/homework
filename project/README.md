# IS-RNA-Scout v7.1（BME1322 人工智能 2026 秋 Final Project）

面向原核生物 IS110 Bridge RNA / IS1111 seekRNA 系统的零幻觉神经-符号多模态智能体（覆盖完整四阶段架构、Layer 2 校准、MMseqs2 零泄露蒸馏、978 跨门扩容、Phase 3 187 真实 NCBI 基因组零窥探盲筛及本地 AlphaFold 3 + 离线 Foldseek 三维结构确证）。

## 1. 目录结构（对应任务书第 4.2 节，并含工程扩展目录）

> 说明：在任务书第 4.2 节基础目录（`README.md`、`proposal.md`、`report.md`、`data.md`、`ai-usage.md`、`src/`、`results/`、`figures/`）之外，本仓库额外提供了 `scripts/`、`tests/`、`environment.yml` 与 `video_script.md` 作为可复现工程扩展。

```text
project/
├── README.md        # 复现说明：环境、命令、随机种子、预期输出与耗时（本文件）
├── proposal.md      # 项目计划书（限一页，每部分 <=150 字，附全新 v7.1 架构图）
├── report.md        # 书面报告（正文 <=4000 字，含 5 张正文主图、附表、9 张附录图与贡献声明）
├── data.md          # 数据来源、许可与具体获取命令（不提交大体积原始基因组或模型权重）
├── ai-usage.md      # AI 使用声明与 5 处核查纠错实例
├── video_script.md  # 3 分钟演示视频分镜脚本（含 >=30 秒真实运行录像要求）
├── environment.yml  # Conda 复现环境依赖清单（锁定 trl==1.14.2 等）
├── src/             # 全部核心源码（感知、多拷贝候选袋、贝叶斯融合、反事实决策、约束解码与校验）
├── scripts/         # v7.1/v7.2 编排脚本、离线 Demo 及 4 个上游核心评测/零泄露模块
├── tests/           # 自动化单元测试套件（共 31 项测试用例）
├── figures/         # 全部 14 组核心原理图、v7.1 架构图与出版级实验图表（PNG + 矢量 PDF）
└── results/         # 无 BOM UTF-8 统一汇总：results.csv、全部校验 JSON 产物与 Phase 3 交付件
```

## 2. 运行环境与固定随机种子

- **硬件环境**：单卡 NVIDIA A40-16Q vGPU（15.80 GiB VRAM），CPU 8 核
- **软件栈**：Python 3.10、PyTorch 2.6.0+cu124、TRL 1.14.2、ViennaRNA、MMseqs2、minimap2、pyhmmer、pyrodigal、AlphaFold 3、离线 Foldseek
- **固定随机种子**：全部抽样、洗牌与 Bootstrap（`B=5000`）均固定 **`seed = 42`**

```bash
conda env create -f environment.yml
conda activate is-rna-scout-a40
```

## 3. 一键复现命令、预期输出与实测耗时

> 注：下表“随包核查产物路径”均严格对应提交仓 `project/results/` 下的真实相对路径（全部为无 BOM UTF-8）。

| 步骤 | 复现命令 | 随包核查产物路径与关键指标 | 实测耗时 |
| :--- | :--- | :--- | :---: |
| **0. 零 GPU 离线单基因座 Demo** | `python scripts/v7_1/demo_single_locus.py --locus L2_00261` | 快速验货脚本（读冻结 Top 25 演示 `verifier.py` 拦截与 Foldseek 输出；视频实跑需录制 GPU 端到端流程） | `<1 s`（CPU） |
| **1. 自动化单测** | `pytest -q tests/` | 全部核心校验、BPE 约束解码、边界切片与门控测试通过（**31 项**） | `~6 s` |
| **2. Layer 2 校准** | `python scripts/v7_1/calibrate_v7_1_layer2.py` | `results/v7_1_calibration_provenance.json`（`t_ood=1.85`, `val60 NLL=0.6971`） | `~2 min` |
| **3. 固定近端束搜索校验** | `python scripts/v7_1/validate_beam_on_layer2.py` | `results/val60_generalization_check_r3.json`（`val_60` 校准验证 `0.6204 → 0.7015`） | `~2.6 min` |
| **4. Phase A 消融与门控验收** | `python scripts/v7_1/run_v7_1_phase_a_and_gate.py` | `results/v7_1_benchmark_summary.json`（L3b Full `0.9666/0.7389`, 5' 误差 `15.0 bp`） | `~20 min` |
| **5. Phase B 零泄露蒸馏与评测** | `python scripts/v7_1/run_v7_1_phase_b_distill.py` | `results/v7_1_distill_pool_leakage_audit.json`（`0/0`, `779` 条）与 `results/v7_1_phase_b_summary.json`（L3 7B `0.9111`, 幻觉 `0.0%`） | `~65 min` |
| **6. 离线 Foldseek 基准核验** | `python scripts/v7_1/verify_offline_foldseek.py` | `results/offline_foldseek_hits.json`（`S1K_01157` `<30%` 暮光区 `alnTM=0.8859`, `E=7.97e-21`） | `~15 s` |
| **7. Phase 3 187 基因组盲筛** | `python scripts/v7_1/run_v7_1_phase3_ncbi187.py --stage all` | `results/v7_1_phase3/phase3_summary.json`、`phase3_novel_candidates_top25.csv`、`case_studies_top3.md`（7/7 AF3+Foldseek 确证） | `~3.8 h` |
| **8. v7.2 隔离消融与 P2-1a/P2-2** | `python scripts/v7_2/run_v7_2_upgrade.py --stage all` | `results/v7_2_zero_leak_audit.json`（`0/0/0`）、`results/val60_oos_full_pareto.json`、`results/p2_1a_v7_1_constrained_wild18_audit.json` | `~2.2 h` |
