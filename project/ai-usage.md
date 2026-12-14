# AI 使用声明与核查纠错记录（`ai-usage.md`）

依据 BME1322 课程学术规范第 8.2 条，本项目（最终冻结版本 `Release v7.4.1`）如实声明研究与开发过程中使用的全部 AI 工具、具体应用环节，并记录 **5 处 AI 输出存在错误、经作者独立核查定位并彻底纠正的具体事例**。

## 1. 所用 AI 工具与应用环节

| 工具 / 模型 | 使用环节 | 具体用途与独立核查方式 |
| :--- | :--- | :--- |
| **AI 编程助手（Antigravity / Gemini 等）** | 代码脚手架编写、单元测试、出版级绘图脚本与学术文档润色 | 辅助编写数据防泄露清洗、PyTorch/TRL 训练、约束解码、桌面工作台与 Matplotlib 绘图代码；全部核心逻辑均经 `tests/` 下 **49 项**自动化单元测试（覆盖 `test_verifier.py`、`test_v5_modules.py`、`test_v7_core_upgrades.py`、`test_v7_1_pipeline.py`、`test_v7_2_upgrades.py`、`test_v7_react_agent.py`、`test_guarded_react_agent.py` 与 `test_v7_4_daemon_components.py`）及原始 JSONL 轨迹逐项核验 |
| **DeepSeek Cloud API（`deepseek-chat` / `deepseek-reasoner`）** | 系统被测组件（Test-Time Scaling、RFT 教师轨迹采样、Phase 3 云端精修 `CF-BoN3` 与护栏 ReAct 对照） | 通过 `SafeDeepSeekClient` 配合 AIMD 限流与固定温度调用，全量落盘轨迹并接受 `verifier.py` 确定性硬校验 |
| **本地微调模型（ESM-2 650M LoRA / DeepSeek-R1-7B QLoRA）** | 本项目核心多模态感知编码器与单卡 4-bit 离线推理主力（`IS-RNA-Scout-7B`） | 全部在本地单卡 NVIDIA A40-16Q（`15.80 GiB`）上完成四重零泄露审计、无截断 SFT/DPO 蒸馏与独立评测 |
| **AlphaFold 3 + 离线 Foldseek（本地部署）** | Phase 3 与 978 跨门基因组候选蛋白三维结构预测及外部物理预言机验证 | 本地构建 MSA 预测蛋白单体与复合物三维结构，并对照本地实验 PDB 结构库（含 `8WT6`/`8WT7`/`8WT9`）执行离线 `foldseek easy-search` 与定量 `TM-score` 复核 |

## 2. AI 输出有误、经独立核查纠正的具体事例（5 例）

### 事例一（核心训练逻辑缺陷）：AI 初版 SFT 脚本未屏蔽输入 Prompt 损失，诱发 7B 键名复读坍塌
- **错误情形**：在 Phase 2（`v6.0`）阶段，AI 辅助生成的 `SFTTrainer` 脚本未启用 `completion_only_loss=True`，直接对整段上下文（约 `1,500 tok` 工具 JSON 输入 + 约 `300 tok` 助手输出）计算交叉熵损失并仅训练 1 epoch。
- **核查发现**：人工抽查 Layer 3 与 Layer 3b 失败轨迹（`.jsonl`）时，发现本地 7B 大量复读输入 JSON 中的 `top2_orfs` 等键名，80 例盲测出现 `27` 次首轮非法 JSON 与 `17` 次终态字段缺失，Macro-F1 跌至 `0.451`。
- **纠正措施与验证效果**：查阅 TRL `1.14.2` 源码后重构 `src/v6_scaling/train_v6_1_hotfix.py`，严格按 `prompt`/`completion` 双列契约启用 `completion_only_loss=True`（将输入 token 损失掩码为 `-100`）并增至 3 epochs，最终将 80 例盲测 Schema 错误清零（`0/0`），Layer 3b Macro-F1 跃升至 `0.8295`（$p_{\text{boot}} = 0.0004$）。

### 事例二（报告表格数据错位）：初版手工汇总 Top 10 候选时产生 Assembly ID 与坐标错配
- **错误情形**：初版实验报告汇总 187 基因组 Top 10 候选时，AI 协助整理的 Markdown 表格中多条记录的 `RefSeq Assembly`、`rna_start–rna_end` 与 `paired_frac` 出现跨行错位（如将 `#01 L2_01058` 误录为 `GCF_017150655.1`、`1724–2139`，而原始 `v6_1_top10_novel_systems.tsv` 实测为 `GCF_029762335.1`、`2822–3237`）。
- **核查发现与纠正**：逐行比对报告正文与原始 TSV/JSON 产物后定位全部错位项，随即废除人工/AI 抄写表格，编写 `src/v6_scaling/generate_v6_1_report.py` 直接由原始 JSON/TSV 自动渲染全部汇总表格与 `results/results.csv`，保证数值比特级一致。

### 事例三（科学结论过度推断）：初版将单域 `BLASTP NO_HIT` 候选直接解读为“远源新 IS110 家族”
- **错误情形**：早期初筛分析将宽松口径下 `ISfinder = 0.0%` 的单域命中（如 `L2_00549`）乐观推断为潜在远源新型 Bridge RNA 系统。
- **核查发现与纠正**：引入 50× 二核苷酸洗牌 TPN Z-score 排查长度偏置，并对 4 例单域 `BLASTP NO_HIT` 候选（`L2_01033`、`L2_00593`、`L2_00358`、`L2_00549`）执行本地 AlphaFold 3 结构预测，证实 `0/4` 具备完整 IS110 双域催化折叠（`L2_01033` 仅具 N 端 DEDD 域而缺失 C 端 Tnp_20 域）。据此在终版报告中修正远源发现口径，并将该三维证伪结果作为核心假阳性警示呈现。

### 事例四（编排脚本键名与形参错误）：AI 生成的 Phase 3 导出与 Foldseek 调用代码存在接口错配
- **错误情形**：在 `scripts/v7_1/run_v7_1_phase3_ncbi187.py` 初版中，AI 在后处理函数 `_extract_candidate_summary` 里误读 `fold_info.get("dot_bracket")` 与 `fold_info.get("mfe")`（实际 `fold_rna_fast` 返回键名为 `viennarna_dot_bracket` 与 `mfe_kcal_mol`），同时调用 `run_offline_foldseek_search` 时将关键字参数 `query_struct=` 误写为 `struct_path=`。
- **核查发现与纠正**：阶段三放行前逐项核查已落盘 JSONL 摘要字段与目标函数源码签名，发现 Top 25 导出摘要的 `mfe_kcal_mol` 全为 `0.0`、`dot_bracket` 为空，并提前拦截了 AF3 后必然触发的 `TypeError`。对照源码修复形参与键名读取后，为 Top 25 实时补算真实 ViennaRNA MFE（`-31.2` 至 `-178.3 kcal/mol`）与完整点括号串，7/7 例离线 Foldseek 一次运行通过。

### 事例五（新颖度分桶口径越界）：初版案例导出脚本硬编码 `<30%` 标题与严格未见池实测矛盾
- **错误情形**：初版 `_write_case_studies_md` 将案例一标题硬编码为“超远源（`<30%`）IS110”，但在严格零泄露未见池（`342` 条）中全部 3 例 `<30%` 命中均位于历史已见子集，严格未见池最低序列一致度实为 `37.1%`（`30%–50%` 远源桶）。
- **核查发现与纠正**：审计 `phase3_stage2_novelty.json` 发现表述与原始分桶数据冲突后，将标题改为按实际分桶动态生成，并在报告与案例包中显式区分 Phase 3 `30%–50%` 远源新成员与 978 库 `<30%` 暮光区结构救援基准 `S1K_01157`，严守科研诚信边界。
