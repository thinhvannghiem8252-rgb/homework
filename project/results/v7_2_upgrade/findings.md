# IS-RNA-Scout v7.2 调研发现与技术事实记录（findings.md）

## 1. 远程计算环境实况（2026-12-06 核验）
- 主机：`ubuntu@10.15.29.82:22112`，工作目录：`/home/ubuntu/Desktop/BME1322-人工智能project`
- GPU：`NVIDIA A40-16Q`，`16384 MiB` 总显存，`15642 MiB` 空闲（0% 利用率）
- 磁盘：`/` 剩余 `42 GiB`，足以隔离保存 `models/deepseek_r1_7b_v7_2_sft`、`models/deepseek_r1_7b_v7_2_dpo` 与 `results/v7_2_*`
- 已有冻结蒸馏原始缓存：
  - `data/v7_1_distill_pool.jsonl`（4.28 MB）
  - `results/v7_1_eval/v7_1_distill_raw.jsonl`（5.37 MB）
  - `data/v7_1_distill_sft_balanced.jsonl`（2.32 MB）、`data/v7_1_distill_dpo.jsonl`（408 KB）

## 2. 本地 P0 / P1 待修复清单核查结果
- `ai-usage.md`：第 3 行、第 14 行写“3 处 / 3 例”，正文实际 5 例；第 9 行写“16 项单测”，需更新至 v7.1 实况并补充离线 Foldseek。
- `data.md`：第 1 节表格缺 978 跨门基因组库与 Layer 2 校准集（`val_60` / `rft_pool_300`）。
- `environment.yml`：`trl>=0.15.0` 与实测 `TRL 1.14.2` 不符，缺 `scipy`、`foldseek` 与 PyTorch cu124 index 说明。
- `IS_RNA_Scout_v7_1_BME1322_Submission.zip`：混入 5 个 `.agy_qc.log` 文件，需在 `build_v7_1_reports_and_bundle.py` 的 `ignore_fn` 过滤。
- `src/v6_scaling/`：5 个脚本存在硬编码 `/home/ubuntu/...` 绝对路径，需改为相对仓库根目录 + 环境变量。
- `scripts/v7_1/demo_single_locus.py`：待新增 3 秒离线单基因座 CLI Demo，供助教验机与 3 分钟视频实录。
