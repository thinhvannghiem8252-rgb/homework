# IS-RNA-Scout（Release v7.4.1 · BME1322 人工智能 2026 秋 Final Project）

面向原核生物 IS110 Bridge RNA / IS1111 seekRNA 系统的零幻觉神经-符号多模态智能体。系统以未注释原核基因组 FASTA 为唯一输入，在单卡 `15.80 GiB` 显存约束下闭环完成多模态感知、Layer 2 样本外贝叶斯校准、四重 MMseqs2 零泄露双轨蒸馏（SFT + 1:1 同前缀 SFT-Anchored DPO）、预算可控护栏 ReAct、Test-Time Compute Scaling 评测、Stage 4 二核苷酸频率保持型序列置换对抗评测，以及 978/187 基因组盲筛与本地 AlphaFold 3 + 离线 Foldseek 三维结构同源确证。

## 1. 仓库目录结构（对照任务书 §4.2 与 §5.3）

> 说明：在任务书 §4.2 基础目录（`README.md`、`proposal.md`、`report.md`、`data.md`、`ai-usage.md`、`src/`、`results/`、`figures/`）基础上，本仓库补充提供 `scripts/`、`tests/`、`workbench/` 与 `environment.yml` 作为完整复现与演示支持。图片按任务书 §5.3 要求存放于 `figures/` 并以相对路径引用。

```text
project/
├── README.md        # 复现说明：环境、命令、随机种子、预期输出与耗时（本文件）
├── proposal.md      # 项目计划书（限一页，每部分 <=150 字，附系统架构图）
├── report.md        # 书面报告（正文严格 <=4000 字，含 6 张主图、1 张主表、附表 A1–A6、附图 S1–S10 与贡献声明）
├── data.md          # 数据来源、许可协议与公开获取命令（不提交大体积原始基因组或模型权重）
├── ai-usage.md      # AI 使用声明与 5 处核查纠错实例
├── environment.yml  # Conda 复现环境依赖清单（锁定 PyTorch 2.6.0+cu124、TRL 1.14.2 等）
├── src/             # 核心源码（多模态感知、多拷贝候选袋、贝叶斯融合、反事实护栏、ReAct 与符号校验）
├── scripts/         # v7.1–v7.4.1 全阶段编排脚本、离线 Demo、对抗评测与出版级绘图脚本
├── tests/           # 自动化单元测试套件（共 49 项测试用例，覆盖 v5/v7/v7.4 核心组件与校验器）
├── workbench/       # 本地桌面科研工作台（FastAPI + 3Dmol.js WebGL + 离线中文配音与实机录像）
├── figures/         # 全部 16 组核心原理图、架构图与实验图表（PNG + 矢量 PDF）
└── results/         # 无 BOM UTF-8 统一汇总：results.csv、零泄露审计、v7.4.1 评测 JSON 与 Phase 3 交付件
```

## 2. 运行环境与固定随机种子

- **硬件约束**：单卡 NVIDIA A40-16Q vGPU（`15.80 GiB` VRAM），8 核 CPU
- **软件栈**：Python 3.10、PyTorch `2.6.0+cu124`、TRL `1.14.2`、Transformers `>=4.48.0`、ViennaRNA、MMseqs2、minimap2、pyhmmer、pyrodigal、AlphaFold 3、离线 Foldseek
- **固定随机种子**：全部数据抽样、二核苷酸置换与 Bootstrap（`B = 5000`）均固定 **`seed = 42`**

```bash
conda env create -f environment.yml
conda activate is-rna-scout-a40
```

## 3. 分阶段复现命令、核心产物路径与实测耗时

> 注：下表“随包核查产物路径”均对应本仓库 `results/` 下的真实相对路径（无 BOM UTF-8 编码）。

| 步骤 | 复现命令 | 随包核查产物路径与关键指标 | 实测耗时 |
| :--- | :--- | :--- | :---: |
| **0. 零 GPU 单基因座快速验货** | `python scripts/v7_1/demo_single_locus.py --locus L2_00261` | 离线演示 `verifier.py` 校验拦截与 Foldseek 检索输出（CPU 验货） | `<1 s` |
| **1. 全套自动化单元测试** | `pytest -q tests/` | 校验器、BPE 约束解码、边界切片、护栏 ReAct 与 v7.4 队列单测全通过（**49 项**） | `~8 s` |
| **2. Layer 2 样本外校准** | `python scripts/v7_1/calibrate_v7_1_layer2.py` | `results/v7_1_eval/`（`t_ood=1.85`, 独立校准集 `val_60` 零假阳） | `~2 min` |
| **3. 固定近端束搜索校验** | `python scripts/v7_1/validate_beam_on_layer2.py` | `results/v7_1_eval/`（`val_60` 校准验证 `0.6204 → 0.7015`） | `~2.6 min` |
| **4. Phase A 消融与门控验收** | `python scripts/v7_1/run_v7_1_phase_a_and_gate.py` | `results/v7_1_eval/`（Cloud `CF-BoN3` L3b `0.9666/0.7389`, 5' 误差 `15.0 bp`） | `~20 min` |
| **5. 离线 Foldseek 基准核验** | `python scripts/v7_1/verify_offline_foldseek.py` | `results/v7_1_eval/`（`S1K_01157` `<30%` 暮光区 `alnTM=0.8859`, `E=7.97e-21`） | `~15 s` |
| **6. Phase 3 187 基因组盲筛** | `python scripts/v7_1/run_v7_1_phase3_ncbi187.py --stage all` | `results/v7_1_phase3/`（342 条严格未见位点，7/7 AF3+Foldseek `prob=1.0` 确证） | `~3.8 h` |
| **7. 463 位点 Guarded ReAct 与预算帕累托** | `python scripts/v7_1/run_agentic_ablation.py --run-full-eval` | `results/agentic_ablation_summary.json`、`results/agentic_self_repair_case.md`（野生升级 `72.2% → 20%–30%`，通过率 `96.49%`） | `~45 min` |
| **8. v7.2 / v7.3 隔离消融对照** | `python scripts/v7_2/run_v7_2_upgrade.py --stage all` & `python scripts/v7_3/run_v7_3_aligned_distill.py --stage all` | `results/v7_2_eval/`、`results/v7_3_eval/`（`Compact` 与 `SkewedDPO` 消融对照） | `~4.0 h` |
| **9. v7.4 四重防泄露采集与观测压缩重训（最终主力）** | `python scripts/v7_4/prepare_v7_4_manifests.py` → `python scripts/run_v7_4_staged_daemon.py` → `python scripts/v7_4/rebuild_and_train_v7_4_1.py` | `results/v7_4_zero_leak_audit.json`（`8/8=0`, 431 独立位点）、`results/v7_4_daemon/`（`5,252/5,252` 零丢样；留存 `2.7% → 98.8%`；1:1 DPO `margin=+6.3754`） | `~6.5 h` |
| **10. v7.4.1 全量基准、扩展律与 Stage 4 序列置换对抗评测** | `python scripts/v7_4/eval_v7_4_full.py` | `results/v7_4_1_eval/v7_4_full_benchmark_summary.json`、`results/v7_4_1_eval/v7_4_stage4_three_way.json`（离线主力 L3 `0.9352/0.7168`, `val_60` `0.9398`, `Offline-ReAct` `0.8079`, Stage 1 `K=2` 峰值, Stage 4 诱饵 FPR `96%–100%`） | `~1.5 h` |
| **11. 本地桌面科研工作台（交互式演示）** | `python workbench/desktop_app.py`（或 `uvicorn workbench.server:app`） | 交互式展示 5 阶段推理闭环、2D 折叠接触矩阵与 3Dmol.js 蛋白/RNA/RNP 联动渲染（详参 `workbench/README_LAUNCH.md`） | 实时交互 |
