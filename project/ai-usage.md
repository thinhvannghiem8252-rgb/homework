# AI 使用声明与核查纠错记录（`ai-usage.md`）

依据 BME1322 课程学术规范第 8.2 条，本组如实声明项目中使用的全部 AI 工具、应用环节，并记录 **5 处 AI 输出有误、经本组独立核查发现并纠正的具体事例**。

## 1. 所用 AI 工具与使用环节

| 工具 / 模型 | 使用环节 | 具体用途与人工核查方式 |
| :--- | :--- | :--- |
| **AI 编程助手（Antigravity / Gemini 等）** | 代码脚手架、单元测试、绘图脚本与文档润色 | 辅助编写数据清洗、PyTorch/TRL 训练脚本、约束解码器与 Matplotlib 绘图代码；所有关键逻辑均通过 `tests/` 下全部 **31 项**自动化单测（含 `test_verifier.py`、`test_v7_core_upgrades.py`、`test_v7_1_pipeline.py`、`test_v7_2_upgrades.py`、`test_v7_react_agent.py`）及原始日志核对 |
| **DeepSeek Cloud API (`deepseek-chat` / `deepseek-reasoner`)** | 仅作为系统被测组件（Phase 1 Test-Time Scaling、Phase 2/B RFT 教师采样、Phase 3 Top 25 云端精修 `Full CF-BoN3`） | 通过 `SafeDeepSeekClient` 固定提示词与温度调用，全程留存 JSONL 轨迹并接受 `verifier.py` 确定性硬校验 |
| **本地微调模型（ESM-2 650M LoRA / DeepSeek-R1-7B QLoRA）** | 本项目核心多模态感知与单卡离线反事实仲裁模型 | 全部在本地单卡 A40-16Q（15.80 GiB VRAM）上完成训练与零泄露推理评测 |
| **AlphaFold 3 + 离线 Foldseek（本地部署）** | Phase 3 与 978 跨门库候选蛋白三维结构预测与离线实验 PDB 检索 | 本地构建同源 MSA 预测三维结构，并与本地实验 PDB 库（含 `8WT6`/`8WT7`/`8WT9`）执行离线 `foldseek easy-search` 与定量 `TM-score` 复核 |

## 2. AI 输出有误、经本组核查纠正的具体事例（5 例）

### 事例一（核心训练代码缺陷）：AI 初版 SFT 脚本未屏蔽输入 Prompt 损失，导致 7B 模型复读崩溃
- **错误情形**：在 Phase 2（`v6.0`）阶段，AI 辅助生成的 `SFTTrainer` 训练脚本未开启 `completion_only_loss=True`，直接对整段对话（~1,500 token 工具 JSON 输入 + ~300 token 助手输出）计算交叉熵损失并仅训练 1 epoch。
- **核查发现**：本组人工抽查 Layer 3 与 Layer 3b 失败轨迹（`.jsonl`）时，发现本地 7B 大量复读输入 JSON 中的 `top2_orfs` 等键名，80 例盲测中出现 `27` 次首轮非法 JSON、`17` 次终态缺失字段，Macro-F1 跌至 `0.451`。
- **纠正措施与实测效果**：本组查阅 TRL 1.14.2 源码，重构 `src/v6_scaling/train_v6_1_hotfix.py`，严格按 `prompt`/`completion` 双列契约开启 `completion_only_loss=True`（将输入 token 掩码为 `-100`）并增至 3 epochs，最终将 80 例盲测 Schema 错误彻底清零（`0/0`），Layer 3b Macro-F1 跃升至 `0.8295`（$p_{\text{boot}}=0.0004$）。

### 事例二（报告表格数据错位）：初版 Markdown 报告手工汇总 Top 10 时出现 Assembly ID 与坐标幻觉
- **错误情形**：在初版实验报告第 3.2 节汇总 187 基因组 Top 10 候选时，AI 协助整理的表格中多条记录的 `RefSeq Assembly`、`rna_start–rna_end` 与 `paired_frac` 出现错位（例如将 `#01 L2_01058` 误写为 `GCF_017150655.1`、`1724–2139`，而原始 `v6_1_top10_novel_systems.tsv` 实测为 `GCF_029762335.1`、`2822–3237`）。
- **核查发现**：本组交叉比对报告正文与原始 TSV/JSON 产物时立即定位到全部错位行。
- **纠正措施**：彻底废除人工/AI 抄写表格，编写 `src/v6_scaling/generate_v6_1_report.py` 直接从原始 JSON/TSV 自动渲染全部 Markdown 表格与 `results/results.csv`，确保比特级一致。

### 事例三（生物学结论过度推断）：初版将单域 `BLASTP NO_HIT` 候选直接解读为“远源新 IS110 家族”
- **错误情形**：早期初筛报告将宽松口径下 `ISfinder = 0.0%` 的单域候选（如 `L2_00549`）乐观解读为潜在远源新型 Bridge RNA 系统。
- **核查发现与纠正**：本组引入 50× 二核苷酸洗牌 TPN Z-score 排查长度偏置，并进一步对 4 个单域 `BLASTP NO_HIT` 候选（`L2_01033`、`L2_00593`、`L2_00358`、`L2_00549`）运行 AlphaFold 3 三维结构验证，证实 `0/4` 具备完整 IS110 双域折叠（`L2_01033` 仅具 N 端 DEDD 而缺失 C 端 Tnp_20）。本组据此在终版报告中诚实修正了远源发现口径，并将该三维证伪结果作为核心科学警示呈现。

### 事例四（v7.1 Phase 3 导出与 Foldseek 调用缺陷）：AI 生成的 Phase 3 编排脚本存在键名错配与形参错误
- **错误情形**：在 `scripts/v7_1/run_v7_1_phase3_ncbi187.py` 初版中，AI 在后处理摘要函数 `_extract_candidate_summary` 里读取 `fold_info.get("dot_bracket")` 与 `fold_info.get("mfe")`（实际 `fold_rna_fast` 返回键名为 `viennarna_dot_bracket` 与 `mfe_kcal_mol`），同时在调用 `run_offline_foldseek_search` 时将参数 `query_struct=` 误写为 `struct_path=`。
- **核查发现**：本组在阶段三放行前逐一核查已落盘 JSONL 摘要字段与目标函数源码签名，发现 Top 25 导出摘要的 `mfe_kcal_mol` 全为 `0.0`、`dot_bracket` 为空，并提前拦截了 AF3 后必然触发的 `TypeError`。
- **纠正措施与实测效果**：核对源码后修复 `query_struct=` 形参与 `viennarna_dot_bracket` / `mfe_kcal_mol` 键名读取，在阶段三导出时对 Top 25 实时补算真实 ViennaRNA MFE（`-31.2` 至 `-178.3 kcal/mol`）与完整点括号串，7/7 例离线 Foldseek 一次运行通过。

### 事例五（v7.1 案例标题新颖度口径越界）：初版案例导出脚本硬编码 `<30%` 标题导致与严格未见池实际数据矛盾
- **错误情形**：初版 `_write_case_studies_md` 将案例一标题硬编码为“超远源（`<30%`）IS110”，但在严格零泄露未见池（`342` 条）中全部 3 例 `<30%` 命中均位于历史已见子集，未见池最低序列一致度实为 `37.1%`（`30%–50%` 远源桶）。
- **核查发现与纠正**：本组审计 `phase3_stage2_novelty.json` 发现该表述与数据不符，立即将标题改为按真实分桶动态渲染并在报告与案例包中显式区分 Phase 3 `30%–50%` 远源新成员与 978 库 `<30%` 暮光区结构救援基准 `S1K_01157`，守住科研诚信边界。

