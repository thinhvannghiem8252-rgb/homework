# IS-RNA-Scout v7.1 项目报告：面向原核 IS110/IS1111 桥接 RNA 系统的神经-符号多模态智能体

## 1. 问题与目标

原核生物 IS110（LE Bridge RNA）与 IS1111（RE seekRNA，常伴 11–15 bp 亚末端倒置重复 IR）通过双域转座酶与引导 RNA 实现定点重组（附图 S1），在基因编辑工具发掘中具有重要价值。现行检索方法存在三项局限：（1）BLASTP/HMMER 仅比对蛋白，无法界定非编码 RNA 边界（IoU=N/A）；（2）野生基因组充斥单域假基因与催化近亲（TnpB）；（3）人工跨模态核验耗时数小时，纯大模型自由生成坐标易生算术幻觉。

本项目在单卡 NVIDIA A40-16Q（15.80 GiB）上冻结 **IS-RNA-Scout v7.1**，设定三项可证伪标准：① 剔除 2D-CNN 训练集的 `val_60`（n=41）上 `v7.1 NoLLM` 较 `v7.0` 提升 Macro-F1 且 `FPR=0.0%`；② 离线 4-bit 7B 在基准与野生 OOD 保持合法 JSON≥95%、条件数值幻觉率 `0.00%` 且 L3b `F1≥0.75`；③ 187 基因组未见池新系统经本地 AF3 与离线 Foldseek 命中实验 IS110/IS621 结构（`TM≥0.50`）。实测全部达成。

## 2. 方法与系统实现

系统满足智能体四项设计准则（多步状态依赖推理、六类生物物理工具调用、跨位点候选袋与情景记忆保持、确定性符号校验自修复），架构见图 1。

![图 1：IS-RNA-Scout v7.1 系统架构与神经-符号多模态智能体闭环](figures/architecture_v7_1.png)
*图 1：四阶段神经-符号闭环架构（多模态感知→Layer 2 校准与记忆路由→三层决策校验→离线三维确证与交付）。*

1. **多模态感知与 Layer 2 校准（附图 S2–S3）**：`pyrodigal` 提取多拷贝 ORF 候选袋，`pyhmmer`（PF01548+PF02371）与温度校准 ESM-2 LoRA 编码蛋白；`minimap2` 空位分解（口径 B 自屏蔽）与 Phase 0 后置条件 2-mm IR 门控锚定 DNA 边界；**固定近端束搜索**融合 1D 空洞 CNN、ViennaRNA、2D BPPM CNN（Grad-CAM 聚焦真实茎环）与 TPN 评分。参数锁定于剔除 210 条 2D-CNN 训练集的 Layer 2 集（`val_60` n=41、`rft_pool_300` n=151；`T_in=0.85`, `T_ood=1.85`, 先验 `[0.7059,0.1765,0.1176]`, 幂次 `0.65`, `dominant_flank_v7`），零窥探 L3/L3b。
2. **反事实决策、零泄露蒸馏与符号校验（图 2，附图 S4–S6）**：前期实验证实 `PVS-BoN-3`（L3 `0.8429`）显著优于三角色辩论（`0.7259`, `p=0.0072`）。`v7.1` 将决策重构为**反事实离散动作选择**，由 `verifier.py` 强制核验 Schema、正负链切片、`100–450 nt` 与折叠，条件数值幻觉率降至 `0.00%`，失败时注入诊断码自修复。蒸馏池经 MMseqs2 过滤 L3/L3b 重叠（`1,158→779`, `0/0`），均衡后（392 中 330 条 `≤3072 tok` 实训）完成 3-Epoch `completion_only_loss` SFT（Loss `1.33→0.20`, Acc `94.92%`）与 SFT-Anchored DPO（`β=0.1`, `margin=+1.0405`, `87.5%`）。复现见 `README.md`（`seed=42`）。

![图 2：v7.1 零泄露蒸馏数据管线、SFT/DPO 收敛与条件数值幻觉率评估](figures/fig2_zero_leak_distillation.png)
*图 2：(a–b) MMseqs2 0/0 过滤漏斗与 779 条清洗池构成；(c) SFT/DPO 收敛曲线；(d) 条件数值幻觉率降至 `0.00%`。*

## 3. 实验评估与核心发现

严格区分数据角色：源自 Durrant 等 (2024)、Siddiquee 等 (2024) 与 Xiang 等 (2024) 的 L3（n=50）与 L3b（n=30）为 **Dev / Diagnostic 集**（附表 A1）；`val_60`（n=41，无单碱基真值）对 `v7.1 NoLLM` 为 **Layer 2 校准验证集**，对 `0/0/0` 隔离的 `v7.2 7B` 与云端为严格 OOS；全管线零窥探泛化证据来自 Phase 3 **`342` 条严格未见野生位点**。

- **三层帕累托与 `val_60` 对比（图 3）**：① `v7.1 NoLLM`（毫秒级快速路径，0% API，L3/L3b `0.8878/0.9327`）；② `v7.1 Local 7B`（离线主力，0% API，L3 **`0.9111`** / IoU **`0.6665`**，L3b `0.8647/0.6091`，幻觉 `0.00%`；L3b 小样本略弱于 `NoLLM`，核心价值在离线多拷贝反事实迁移）；③ `v7.1 Full CF-BoN3`（云端上限，L3b 达 **`0.9666`** 与零泄露 BLASTP 持平且 IoU **`0.7389`**，5' 误差降至 `13.5/15.0 bp`，9/9 TnpB 零误报）。`val_60`（n=41）上 `v7.0`（`0.6204`）→ `v7.1 NoLLM`（`0.7015`）→ 云端（OOS `0.7400`）→ `v7.2 7B`（`0/0/0` OOS **`0.9190`**, `FPR=0.0%`；`v7.1 7B` 因与 `val_60` 存在同源重叠未纳入）。

![图 3：IS-RNA-Scout v7.1/v7.2 核心消融、边界定位误差与 val_60 泛化评估](figures/fig1_benchmark_ablation.png)
*图 3：(a–b) L3/L3b 五组消融（95% CI）；(c) 5' 中位误差降低 `85.6% / 76.2%`；(d) `val_60` 四系统对比。*

- **前置证伪与 978 基因组扩容（附图 S7–S9）**：早期 187 库 AF3 审计证实 `3/3` 双域确证 vs `0/4` 单域证伪；据此双域扩容至 978 基因组（316.7 万 ORF），滤除 `47.21%` RNA 失活命中，得 `329` 套系统与 `11` 套空位双环，Top-8 AF3 `8/8` 确证（含 2 例 `<30%`），1:1 共折叠 `ipTM` 仅 `0.11–0.18`。
- **Phase 3 盲筛与离线 Foldseek 确证（图 4–5、附表 A2）**：187 基因组 `794` 位点剥离重叠后锁定 **`342` 条严格未见位点**（`325` 阳性，双域 `95.08%`）。全部 **`25` 个 `30%–50%` 远源候选（13 基因组，含多拷贝）**三模型亚型一致率 **`92.0%`**，**`Local 7B vs Cloud` IoU 达 `0.8406`**（较 `NoLLM` `+0.2139`）。对覆盖 7 物种的 6 个非冗余远源蛋白执行 AF3 与离线 Foldseek 检索，实现 `7/7` 确证（`pTM 0.77–0.86`, 命中 `8WT7/8WT9`, `prob=1.0`, `alnTM 0.7209–0.9347`；`L2_00261`/`L2_01230` 曾见于前置审计，跨种 HGT `L2_00712` 与 5 种 *Deinococcus* 分支为 v7.1 新增，含 `255 aa` 紧凑变体 `L2_01406`），结合 `<30%` 基准 `S1K_01157`（`alnTM=0.8859`）闭环确证。

![图 4：Phase 3 零泄露盲筛分层、序列新颖度与三模型无监督共识](figures/fig3_phase3_wild_discovery.png)
*图 4：(a) 794 与 342 零泄露分层；(b) 25 个远源候选（13 基因组）；(c) `7B vs Cloud` IoU 达 `0.8406`。*

![图 5：序列暮光区三维结构离线 Foldseek 确证与代表性严格未见系统架构](figures/fig4_structural_proof_twilight.png)
*图 5：(a) 7 例 Phase 3 与 2 例离线基准全员 `prob=1.0`；(b) Top 3 严格未见系统基因组架构对比。*

## 4. 失败案例分析与局限性

1. **已解决的早期失效**：GRPO OOM 与纯 DPO 坍缩由 SFT-Anchored DPO 根治；键名复读由 `completion_only_loss` 消除；1:1 共折叠低 `ipTM`（附图 S9F）反映其依赖四聚体支架。
2. **约束解码与紧凑提示边界**：① 冻结 `v7.1 7B` 在 342 位点合法 JSON 率 `96.78%`（7 例漂移均被拦截，幻觉 `0.00%`）；零重训挂载 BPE 约束解码复测 18 例失败位点后 **`7/7` 漂移消除且 `18/18` 合法**，但 7 例缺 `assigned_route` 且 **`0/18` 通过折叠校验**，表明语法约束不能替代物理质量。② 隔离 `v7.2` 压缩提示将截断降至 `0.30%`，但键名缩写与旧教师轨迹失配致 L3/L3b（`0.8000/0.8222`）弱于 `v7.1`，门控保留 `v7.1` 主线。
3. **分布漂移与湿实验缺口**：① 野生分布下灰区升级率由 `12%–35%` 漂移至 **`72.2%`（247/342）**，需预算分位数路由控制；② 全量阳性含 `23.7%` 单域残留（未见池 `4.92%`），湿实验建议硬双域过滤；③ 混合路由 L3 回撤至 `0.8643`，活性待 RNA-seq 与湿实验验证。

## 5. 结论与未来工作

IS-RNA-Scout v7.1 实现了原核 IS110/IS1111 系统的多模态感知、Layer 2 校准、零幻觉反事实蒸馏及离线三维结构确证闭环。后续将同步对齐紧凑键名重采教师轨迹、部署自适应预算分位数路由与情景记忆，并推进四聚体共折叠与湿实验验证。

## 6. 组内贡献声明

1. **独立作者：杨炳欣 / 2023521006**（`100%`）：本项目由本人独立完成，涵盖架构设计、感知与校准、零泄露蒸馏、187/978 基因组盲筛、AF3/Foldseek 验证、图表绘制与报告撰写。
2. **确认声明**：本人已核对全部数据与复现路径，确认无误（日期：`2026-12-09`）。

---

## 附录：核心消融表、机制原理图、前置探索附图与参考文献

### 附表 A1：Layer 3（n=50）与 Layer 3b（n=30）Dev / Diagnostic 完整消融表（详见 `results/results.csv`）

| 系统 | L3 Macro-F1 (95% CI) | L3 Mean IoU | L3b Macro-F1 (95% CI) | L3b Mean IoU | 条件数值幻觉率 (L3/L3b) | API 占比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Leak BLASTP（传统基线） | `0.8857` [0.7829, 0.9677] | `N/A` | `0.9666` [0.8857, 1.0000] | `N/A` | — / — | 0% / 0% |
| Pfam HMMER Only（传统基线） | `0.8214` [0.7059, 0.9191] | `N/A` | `0.8295` [0.6864, 0.9568] | `N/A` | — / — | 0% / 0% |
| v6.1 Local 7B（上代离线基线） | `0.7486` [0.6147, 0.8619] | `0.4872` | `0.8295` [0.6889, 0.9501] | `0.5722` | 2.00% / 3.33% | 0% / 0% |
| v7.0 NoLLM（启发式融合） | `0.8661` [0.7460, 0.9471] | `0.5901` | `0.8977` [0.7662, 1.0000] | `0.7053` | 0.00% / 0.00% | 0% / 0% |
| **v7.1 NoLLM（帕累托层级 1 · 0% API）** | `0.8878` [0.7778, 0.9626] | `0.6451` | `0.9327` [0.8271, 1.0000] | `0.6663` | 0.00% / 0.00% | 0% / 0% |
| **v7.1 Local 7B（帕累托层级 2 · 0% API）** | `0.9111` [0.8119, 0.9785] | `0.6665` | `0.8647` [0.7341, 0.9696] | `0.6091` | 0.00% / 0.00% | 0% / 0% |
| v7.1 Selective CF-BoN3（灰区升级对照） | `0.8857` [0.7829, 0.9714] | `0.6477` | `0.9327` [0.8250, 1.0000] | `0.6938` | 0.00% / 0.00% | 38% / 50% |
| v7.1 Dual-Brain（7B+云端混合消融） | `0.8643` [0.7485, 0.9458] | `0.6249` | `0.9327` [0.8250, 1.0000] | `0.6890` | 0.00% / 0.00% | 38% / 50% |
| v7.2 Local 7B（紧凑重训+约束解码消融） | `0.8000` [0.6776, 0.8983] | `0.5221` | `0.8222` [0.6656, 0.9392] | `0.5607` | 0.00% / 0.00% | 0% / 0% |
| **v7.1 Full CF-BoN3（帕累托层级 3 · 云端上限）** | `0.8857` [0.7829, 0.9714] | `0.6564` | `0.9666` [0.8885, 1.0000] | `0.7389` | 0.00% / 0.00% | 100% / 100% |

### 附表 A2：Phase 3 严格未见远源候选（7 基因组 / 6 非冗余蛋白）与暮光区基准三维结构验证表

| 位点 | 物种 / 角色 | 亚型 | `max_pident` | AF3 蛋白长度 | AF3 `pTM`/`pLDDT` | Foldseek Top-1 (`fident`, `E-value`, `alnTM`/`tTM`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `L2_00261` | *Klebsiella huaxiensis* (`GCF_003261575.2`) | `IS1111` | `44.0%` | `340 aa` | `0.86`/`92.24` | `8wt9-assembly1_D` (`18.1%`, `1.80e-13`, `0.7209`/`0.7082`) |
| `L2_00712` | *Klebsiella terrigena* (`GCF_015571975.1`) | `IS1111` | `44.0%` | `340 aa` | `0.86`/`92.24` | `8wt9-assembly1_D` (`18.1%`, `1.80e-13`, `0.7209`/`0.7082`) |
| `L2_00991` | *Deinococcus aetherius* (`GCF_025997855.1`)¹ | `IS110` | `37.1%` | `345 aa` | `0.81`/`87.82` | `8wt7-assembly1_C` (`29.1%`, `2.27e-22`, `0.9099`/`0.9014`) |
| `L2_01406` | *Deinococcus radiomollis* (`GCF_045784305.1`) | `IS110` | `37.8%` | `255 aa` | `0.77`/`88.43` | `8wt7-assembly1_C` (`29.1%`, `1.19e-16`, `0.9304`/`0.7123`) |
| `L2_00984` | *Deinococcus rubellus* (`GCF_025244745.1`) | `IS110` | `39.4%` | `346 aa` | `0.79`/`87.21` | `8wt9-assembly1_D` (`29.4%`, `5.09e-22`, `0.9212`/`0.9071`) |
| `L2_00185` | *Deinococcus puniceus* (`GCF_001644565.1`) | `IS110` | `40.0%` | `342 aa` | `0.82`/`87.48` | `8wt9-assembly1_D` (`29.1%`, `7.03e-21`, `0.9298`/`0.9184`) |
| `L2_00366` | *Deinococcus psychrotolerans* (`GCF_003860465.1`) | `IS110` | `42.9%` | `336 aa` | `0.78`/`89.71` | `8wt9-assembly1_D` (`32.8%`, `5.68e-24`, `0.9347`/`0.9231`) |
| `S1K_01157` | `<30%` 暮光区结构救援基准（978 库） | `IS110` | `29.8%` | 基准 | 见附图 S9 | `8wt9-assembly1_D` (`24.0%`, `7.97e-21`, `0.8859`/`0.8727`) |

*注¹：`L2_00991` 为串联双拷贝位点（`n_orfs=2`），表内 AF3 折叠对象为主拷贝（`345 aa`），云端反事实仲裁选定相邻拷贝 `orf_idx=1`（`319 aa`）的 LE 188 nt 非编码区（见图 5b）。*

### 附录附图（机制原理图与前置探索实证，全部保存于 `figures/`）

![附图 S1：IS110/IS1111 生物学机制、空位–占位分解与 Phase 0 条件 IR 门控原理](figures/scheme1_biological_mechanism_and_empty_site.png)
*附图 S1：IS110（LE Bridge RNA）与 IS1111（RE seekRNA + 亚末端 IR）环化配对机制及空位/条件 2-mm IR 边界锚定原理。*

![附图 S2：v7.1 多模态物理感知、神经编码与 Layer 2 分层贝叶斯融合原理](figures/scheme2_multimodal_bayesian_and_cnn_pipeline.png)
*附图 S2：蛋白进化、DNA 空位/IR 与 1D/2D CNN 二级结构证据在 Layer 2 对数似然空间统一融合的算法原理（已对齐 v7.1 参数）。*

![附图 S3：ESM-2 温度校准与 2D BPPM CNN Grad-CAM 物理可解释性验证](figures/fig1_v5_esm2_and_cnn2d_gradcam.png)
*附图 S3：ESM-2 650M LoRA 在 `val_30` 的温度校准混淆矩阵与 2D BPPM CNN 聚焦真实茎环配对区的 Grad-CAM 热力图。*

![附图 S4：Test-Time Scaling（PVS-BoN vs 3-Role Debate）与双脑路由诊断原理](figures/scheme3_pvs_bon_vs_debate_and_dualbrain.png)
*附图 S4：早期 Phase 1–3 并行物理验证打分（PVS-BoN）与序贯自由辩论（过度质疑致保守弃权）及路由护栏对比原理。*

![附图 S5：Test-Time Scaling 四种推理策略在 Layer 3 与 Layer 3b 上的实证对比](figures/fig5_v6_test_time_scaling.png)
*附图 S5：PVS-BoN 随采样路数单调提升并于 K=3 饱和，显著优于自由文本三角色辩论。*

![附图 S6：v7.1 零泄露 RFT 拒绝采样与 Completion-Only SFT/DPO 蒸馏原理](figures/scheme4_rft_completion_only_sft_dpo.png)
*附图 S6：通过掩码只读 JSON 输入损失与 SFT 锚定 DPO 在单卡 15.8 GiB 显存上稳定蒸馏 4-bit 7B 的算法原理（已对齐 v7.1 参数）。*

![附图 S7：187 库 AF3 三维结构确证与单域假阳性陷阱证伪审计](figures/fig8_v6_1_af3_structure_validation.png)
*附图 S7：早期 187 库 AF3 审计证实 3/3 双域完整候选重现 IS621 折叠，而 4/4 单域 `NO_HIT` 全部证伪。*

![附图 S8：978 跨门基因组扩容级联筛选与真实空位双环 TPN 分布](figures/fig9_scale1000_discovery_and_dualloop_tpn.png)
*附图 S8：978 个完整基因组单调级联将 4,159 条 HMMER 命中精炼至 329 套独立系统与 11 套真实空位双环系统。*

![附图 S9：978 库 Top-8 AF3 单体确证与 1:1 蛋白–Bridge RNA 共折叠分析](figures/fig10_scale1000_af3_monomer_and_rna_cofold.png)
*附图 S9：978 库 Top-8 单体 8/8 吻合 8WT6（含 `<30%` S1K_01157），同时揭示 1:1 单体共折叠因缺乏四聚体支架 ipTM 仅 0.11–0.18。*

### 参考文献
1. Durrant, M. G. et al. Bridge RNAs direct programmable recombination of target and donor DNA. *Nature* **630**, 984–993 (2024).
2. Hiraizumi, M. et al. Structural mechanism of bridge RNA-guided recombination. *Nature* **630**, 994–1002 (2024).
3. Siddiquee, R. et al. Programmable RNA-guided DNA transposition by IS1111 seekRNA systems. *Nature Communications* **15**, 7311 (2024).
4. Xiang, G. et al. Evolutionary and structural characterization of IS110 recombinases. *Nature Biotechnology* (2024).
5. Sasnauskas, G. et al. TnpB structure reveals minimal functional core of Cas12 nuclease family (`PDB: 8H1J`). *Nature* **616**, 384–389 (2023).
6. Abramson, J. et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature* **630**, 493–500 (2024).
7. van Kempen, M. et al. Fast and accurate protein structure search with Foldseek. *Nature Biotechnology* **42**, 243–246 (2024).
