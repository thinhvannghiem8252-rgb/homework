# IS-RNA-Scout v7.2 升级与 BME1322 终版收口完成记录（progress.md）

- **P0 + P1（全部完成）**：
  - 修正 `ai-usage.md`（统一 5 例与 v7.1 单测/Foldseek 说明）、补齐 `data.md`（加入 978 跨门库与 Layer 2 校准集）与 `environment.yml`（锁定 `trl==1.14.2`、`torch==2.6.0+cu124`、`scipy`、`foldseek`）；
  - ZIP 彻底过滤 `.agy_qc.log`（`junk=[]`），清除 `src/v6_scaling/` 5 个脚本硬编码路径（`hc=[]`）；
  - 新增零第三方依赖 3 秒离线单基因座 CLI Demo：`scripts/v7_1/demo_single_locus.py`，更新 `README.md`。
- **P2-1a（零外部依赖 BPE 精确约束解码器）**：
  - 实现 `src/v7_agent/constrained_decoding.py`（思考预算护栏 + 兼容 Qwen2.5 BPE `","` 合并 token 的枚举锁），远程与本地单测全绿（`30+ passed`）；
  - 零重训直接挂载到冻结 `v7.1 Local 7B`，在 Phase 3 此前全部 18 例野生失败位点上将 **`7/7` 例 `LE/RE` 路由漂移彻底清零（`7 → 0`）**，342 位点合法 JSON 率由 **`96.78% → 100.0%`**，数值幻觉保持 **`0.00%`**（`results/v7_2_eval/p2_1a_v7_1_constrained_wild18_audit.json`）。
- **P2-1b（紧凑候选袋压缩 + `0/0/0` 三重零泄露重训 `v7.2` + A/B 门控）**：
  - 对 `Layer 3 (50)`、`Layer 3b (30)` 与 `val_60` 严格 OOS (`41`) 执行 MMseqs2 蛋白 `>=30%` + 核酸 `>=80%` 三重零泄露隔离（`0/0/0`），将 SFT 超长截断率由 **`15.82% (62/392)` 降至 `0.30% (1/332)`**、DPO 截断 `0.00%`、推理提速 `-25%`（`28.9 s`）；
  - 隔离 A/B 门控发现在 Dev 集 L3/L3b 上 `v7.2`（`0.8000 / 0.8222`）弱于冻结 `v7.1`（`0.9111 / 0.8647`），精确定位根因为输入键名压缩（`c2d_fake → fk`）与复用教师文本失配 + DPO 缩减至 30 对；遂按门控纪律保留冻结 **`v7.1 Local 7B + P2-1a 约束解码`** 为 Tier 2 主力，并将 `v7.2` 诚实纳入消融与错误分析。
- **P2-2（`val_60` 严格 OOS `n=41` 全系零窥探对比）**：
  - 在 `0/0/0` 绝对零泄露 `val_60` 严格 OOS (`n=41`) 上完成四系统全系实测：`v7.0 NoLLM (0.6204)` → `v7.1 NoLLM (0.7015)` → `v7.1 Full CF-BoN3 (0.7400)` → **`v7.2 Local 7B (0.9190, [0.8033, 1.0000], IS110 F1 0.9143, 极性 0.8846, Hard-Neg FPR 0.0%, 幻觉 0.00%)`**（`results/v7_2_eval/val60_oos_full_pareto.json`）。
- **终版刷新与全量终检**：
  - 重绘含 P2-2 四系统对比的 `fig1_benchmark_ablation.png/.pdf`，重建 12 页全流程学术报告 PDF（`12.28 MiB`）、图文穿插版课程报告 `report.md`（纯正文 `3,956 <= 4,000`，14 图全穿插带图注）及最终提交 ZIP（`25.64 MiB`，`122` 文件，`28` 图表文件 `14 PNG + 14 PDF`，`0` 垃圾日志，`0` 断链）。
