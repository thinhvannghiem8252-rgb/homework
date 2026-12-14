# IS-RNA-Scout v7.2 升级与 BME1322 终版收口任务计划（task_plan.md）

> **目标**：在严格冻结并保护既有 `v7.1` 资产的前提下，完成 P0、P1、P2-1a（约束解码）、P2-1b（候选袋 Prompt 压缩 + 零截断重训 `v7.2`）与 P2-2（`val_60` 严格 OOS `n=41` 全系三层对照），并通过 A/B 门控交付最终 BME1322 课程提交包。

## 阶段拆解与验收标准

- [ ] **Phase 0：环境核验与计划初始化**
  - 只读核验远程 A40-16Q 显存、磁盘空间、TRL/Transformers 版本、`v7_1_distill_raw.jsonl` 与 `val_internal_60` 原始文件存在性。
- [ ] **Phase 1：本地 P0 + P1 收口（零风险文档/配置/代码清洁 + 3 秒离线 CLI Demo）**
  - 修正 `ai-usage.md`（统一 5 例表述、更新 v7.1 单测数与 Foldseek/DeepSeek 模型说明）；
  - 补全 `data.md`（补充 978 跨门基因组库与 Layer 2 校准集）与 `environment.yml`（锁定 `trl==1.14.2`、补 `scipy`/`foldseek`、注明 CUDA index URL）；
  - 修复 `build_v7_1_reports_and_bundle.py` 的 `ignore_fn` 过滤 `.agy_qc.log`；
  - 消除 `src/v6_scaling/` 中 5 个脚本的硬编码 `/home/ubuntu/...` 绝对路径；
  - 新增 `scripts/v7_1/demo_single_locus.py`（3 秒离线单基因座 CLI 演示脚本，直接支持助教验机与 3 分钟视频实录），更新 `README.md` 与 `video_script.md` 并通过 `pytest`。
- [ ] **Phase 2：P2-1a（约束解码）+ P2-1b（候选袋 Prompt 压缩 & `0/0/0` 零泄露过滤）代码实现与 TDD 单测**
  - 实现紧凑版 `build_counterfactual_packet(..., compact=True)`（单侧保留 Top-3 物理候选 + 精简键名，强制保留教师选中的 `cand_id`），验证 SFT 样本 `>3072` 截断率由 `15.8% (62/392)` 降至 `0%`（或 `<2%`）；
  - 为 `Local7BV6Runner` 增加确定性 JSON/路由枚举防漂移 `LogitsProcessor`（P2-1a），防止 `final_route` 吐出 `LE/RE`；
  - 在 `scripts/v7_2/run_v7_2_upgrade.py` 中强制执行 MMseqs2 `0/0/0` 零泄露过滤（同时隔离 `Layer 3 (50)`、`Layer 3b (30)` 与 `val_60 strict OOS (41)`），零新增教师 API 费用重渲染 SFT/DPO 训练集；
  - 新增 `tests/test_v7_2_upgrades.py` 并在本地/远程全绿通过。
- [ ] **Phase 3：远程 A40-16Q 隔离训练与 P2-2 + L3/L3b + Phase 3 实测**
  - 隔离训练 `models/deepseek_r1_7b_v7_2_sft` 与 `models/deepseek_r1_7b_v7_2_dpo`（绝不覆盖 `v7_1`）；
  - 运行 **P2-2**：在 `val_60` 严格 OOS (`n=41`) 上实测 `v7.0 NoLLM` / `v7.1 NoLLM` / `v7.2 Local 7B` / `v7.1 Full CF-BoN3`（`~123` 云端调用）；
  - 运行 Dev / Diagnostic `Layer 3 (n=50)` 与 `Layer 3b (n=30)` 评测（`v7.2 Local 7B`），做严格 A/B 门控；
  - 门控通过后，在 `tmux` 后台运行 Phase 3 严格未见 `342` 条位点的 `v7.2 Local 7B` 复核（含 Top 25 共识与合法 JSON 率统计）。
- [ ] **Phase 4：自动化刷新全部图表、学术主报告 PDF、课程 `report.md` 与最终 ZIP 包**
  - 同步所有远程 `results/v7_2_*` 与 `logs/v7_2_*` 到本地；
  - 更新绘图与报告构建脚本，100% 程序化读数刷新 4 张核心图、全流程报告 PDF、穿插 14 图的 `report.md` 与干净无 `.agy_qc.log` 的最终提交 ZIP；
  - 全量视觉与脚本终检后交付。
