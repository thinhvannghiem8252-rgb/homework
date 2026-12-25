# 数据来源、许可协议与获取方式说明（`data.md`）

遵循 BME1322 课程仓库规范，本提交包**不附带大体积原始基因组 FASTA（187 库 906 MB / 978 跨门库 ~4.3 GB）、本地 PDB 数据库（1.4 GB）及大模型权重文件**；全部原始数据均来自公开数据库，可按下方命令完全获取与复现。

## 1. 数据来源与许可协议

| 数据集 / 资源 | 用途 | 原始来源 | 许可协议 | 规模 |
| :--- | :--- | :--- | :--- | :--- |
| **NCBI RefSeq 187 基因组精简库** | Phase 3 零窥探盲筛与 `minimap2` 空位库 | NCBI RefSeq Assembly（187 个去重原核基因组） | Public Domain (NCBI) | `187` 基因组，`794` 候选（`342` 严格未见） |
| **NCBI RefSeq 978 跨门完整基因组库** | 前置规模化扩容（方案 A+）与 `<30%` 暮光区基准来源（含 `S1K_01157`） | NCBI RefSeq Complete Genomes（`818` 细菌 + `160` 古菌） | Public Domain (NCBI) | `978` 基因组，`316.7` 万 ORF，`329` 套独立系统 |
| **Layer 2 校准验证与严格 OOS 集** | `v7.1` 贝叶斯校准验证（对 `v7.1 NoLLM`）与 `v7.4.1` 四重零泄露严格 OOS 评测 | 剔除全部 `210` 条 2D-CNN 训练集重叠后的 `val_internal_60` 与 `v6_rft_pool_300` | 派生自公开 NCBI / 文献 | `val_60`（`n=41`）+ `rft_pool`（`n=151`） |
| **IS110/IS1111 文献基准（Layer 3 / 3b）** | Dev / Diagnostic 消融评测 | Durrant et al. (*Nature* 2024)、Hiraizumi et al. (*Nature* 2024)、Siddiquee et al. (*Nat Commun* 2024) | CC-BY 4.0 / 学术公开 | `50`（L3）+ `30`（L3b） |
| **已知参考转座酶蛋白库** | Phase 3 Stage 2a MMseqs2 新颖度审计 | Layer 3 (`36`) + Layer 3b (`30`) + ISfinder (`1,085`) + v5 (`150`) + `v7.1` 蒸馏池阳性 (`598`) | 学术公开 / CC-BY | `1,899` 条参考蛋白 |
| **零泄露蒸馏清洗池** | v7.4.1 教师轨迹采样与 SFT/DPO 离线蒸馏 | 多源融合经四重 MMseqs2 零泄露去污染（`0/0/0/0` vs L3/L3b/`val_60`/Phase 3 未见池，8/8 断言为 0） | 派生自公开 NCBI / ISfinder | `2,402 → 431` 独立位点（`5,252` 条教师轨迹、压缩后 `941/946` 有效轨迹、`94` 对 1:1 DPO） |
| **Pfam Profile HMM** | Step 1 转座酶双域检索 | InterPro / Pfam (`PF01548`, `PF02371`) | CC0 1.0 | 2 套 Profile HMM |
| **离线 Foldseek PDB 数据库** | Phase 3 与暮光区基准 3D 结构检索 | RCSB PDB（via `foldseek databases PDB`） | CC0 1.0 (RCSB PDB) | 实验 PDB 结构库（含 `8WT6`/`8WT7`/`8WT9`） |
| **基础预训练模型** | 蛋白编码、本地决策微调与三维预测 | `facebook/esm2_t33_650M_UR50D`、`unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit`、AlphaFold 3 | MIT / Apache-2.0 / AF3 Academic | 权重不入库，按官方源下载 |

## 2. 公开数据与依赖资源获取方式（可复现命令）

1. **NCBI RefSeq 原核基因组（187 精简库 / 978 跨门完整库）**：
   ```bash
   # 安装 ncbi-datasets-cli（已包含在 environment.yml）后按 Assembly Accession 列表批量下载
   datasets download genome accession --inputfile accessions_187.txt --include genome --filename ncbi_187.zip
   # 978 跨门完整库可按细菌/古菌完整基因组清单同理批量拉取（对应 results/v6_1_scale_1000_stage4_summary.json）
   ```
2. **Pfam 双域 Profile HMM（`PF01548` DEDD 催化域与 `PF02371` Tnp_20 结合域）**：
   ```bash
   mkdir -p data/pfam
   curl -L "https://www.ebi.ac.uk/interpro/wwwapi//entry/pfam/PF01548?annotation=hmm" | gunzip > data/pfam/PF01548.hmm
   curl -L "https://www.ebi.ac.uk/interpro/wwwapi//entry/pfam/PF02371?annotation=hmm" | gunzip > data/pfam/PF02371.hmm
   ```
3. **离线 Foldseek 实验 PDB 结构数据库**：
   ```bash
   mkdir -p data/foldseek_db
   foldseek databases PDB data/foldseek_db/pdb tmp_fs_dl
   ```
4. **预训练模型权重**：
   - 蛋白编码器：`facebook/esm2_t33_650M_UR50D`（HuggingFace Hub 自动缓存）
   - 本地 4-bit 决策基座：`unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit`（HuggingFace Hub 自动缓存）
   - AlphaFold 3：依据 Google DeepMind 官方学术非商用协议（https://github.com/google-deepmind/alphafold3）申请模型参数并配置环境变量 `AF3_DIR` / `AF3_PYTHON`。

## 3. 零泄露校验与随包汇总数据说明
全部汇总结果、校准溯源 JSON、零泄露审计日志与 Phase 3 Top 25 CSV 均已以无 BOM UTF-8 格式随本包 `results/` 目录提供，可直接核查报告与图表中的全部数值。
