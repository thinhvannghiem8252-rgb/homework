# IS-RNA-Scout v7.1 Phase 3 — 187 真实 NCBI 基因组代表性新系统案例包（严格未见池）

> **零泄露与新颖度边界声明**：以下 3 个案例均来自 187 基因组中严格未参与 `v7.1` 蒸馏/SFT/DPO、`val60` 校准及 2D-CNN 训练的 `342` 条严格未见位点（`is_strict_unseen = True`），且全部经冻结版 `v7.1 NoLLM`、`v7.1 Local 7B (0% API)` 与 `v7.1 Full CF-BoN3` 三模型独立复核。全量 187 基因组中仅有的 3 例 `<30%` 超远源阳性均位于历史训练/校准子集中（`is_strict_unseen = False`），因此严格零泄露未见池中的最远源发现均位于 `30%–50%` 区间（最低 `max_pident = 37.1%`）。


## 案例一：远源（`30%-50%`, `max_pident=37.1%`，严格未见池最低序列一致度）IS110 新系统发现与 3D 结构验证

- **位点 ID**：`L2_00991` | **物种 / 基因组**：`Deinococcus aetherius (bacteria)` (`GCF_025997855.1`, `GCF_025997855.1|NZ_AP026563.1`)
- **新颖度（MMseqs2 vs 全部已知参考库）**：`max_pident = 37.1%`（分桶：`30%-50%`，最近参考：`ISFINDER|KNOWN_IS110_A0ACE2RVQ4`）
- **三模型共识**：NoLLM=`IS110` / Local 7B=`IS110` / Full CF-BoN3=`IS110` （亚型完全一致=`True`，三模型平均区间 IoU=`0.3333`）
- **ORF 与多拷贝信息**：位点内合格 ORF 数=`2`，最终裁决 `orf_idx=1`，窗内坐标 `[3297, 4254)`（链 `+`，长度 `319 aa`，域完整度 `DUAL_DOMAIN(PF01548+PF02371)`）
- **预测 Bridge RNA 坐标与物理证据**：侧翼 `LE`，窗内坐标 `[3109, 3297)`（长度 `188 nt`）；`MFE = -85.9 kcal/mol`（`-0.4569 kcal/mol/nt`）；`FAKE_HAIRPIN = 0.1476`，亚型折叠概率=`0.7765`；`TPN = 6 bp`（`WEAK`）；DNA 锚点=`none`。
- **亚末端倒置重复（Subterminal IR）详情**：`found=True`, `ir_len=15`, `mismatches=1`, `confidence=high`, `left_ir=CGCTGACCGCGCTGG`, `right_ir=CCAGCGCGCTCAGCG`
- **本地 AlphaFold 3 3D 预测质量**：`pTM = 0.81`, `mean pLDDT = 87.82`, `ranking_score = 0.84`, `MSA depth = 256`
- **离线 Foldseek Top-3 实验 PDB 命中**：
  - `8wt7-assembly1_C`：`fident=0.291`, `E-value=2.269e-22`, `prob=1.0`, `alnTM=0.9099`, `qTM=0.8025`, `tTM=0.9014`
  - `8wt9-assembly1_D`：`fident=0.291`, `E-value=2.51e-22`, `prob=1.0`, `alnTM=0.9026`, `qTM=0.8068`, `tTM=0.8916`
  - `8wt6-assembly1_D`：`fident=0.306`, `E-value=2.973e-21`, `prob=1.0`, `alnTM=0.9003`, `qTM=0.819`, `tTM=0.8869`

**预测 Bridge RNA 序列与 ViennaRNA 二级结构（dot-bracket）**：

```text
RNA (188 nt): CUCCAGGACGCUGGGGUCCGGGGAGGGAUGAACACGGAUGUCUCGCUGGGGUUUGACCUCGCGCAGGAGAUGCGGUCGCCCUCCCCCAGCUCUCUGGGUCGAACGGAAUCGUAGGCCCCGUAUUGCGGUGAGCCUGAAUGAACAAGCGGGACCGGCGAGCACCUCCUCCCCCAAGCGUCGGAGGUUCU
MFE (-85.9 kcal/mol): ((((..((((((((((...((((((((.(((.(.((.((.(((.((((((((...)))))).)).))).)).))))))))))))))..((((.((((.(((..........((((((((((...)))).).)))))..........)))..)))).))))........)))).)))))))))).....
```


## 案例二：高质量 IS1111 新系统（含亚末端倒置重复 IR 锚定特征与 3D 结构验证）

- **位点 ID**：`L2_00261` | **物种 / 基因组**：`Klebsiella huaxiensis (enterobacteria)` (`GCF_003261575.2`, `GCF_003261575.2|NZ_CP036175.1`)
- **新颖度（MMseqs2 vs 全部已知参考库）**：`max_pident = 44.0%`（分桶：`30%-50%`，最近参考：`ISFINDER|ISFINDER_ISMahy7_IS110_IS1111`）
- **三模型共识**：NoLLM=`IS1111` / Local 7B=`IS1111` / Full CF-BoN3=`IS1111` （亚型完全一致=`True`，三模型平均区间 IoU=`1.0`）
- **ORF 与多拷贝信息**：位点内合格 ORF 数=`1`，最终裁决 `orf_idx=0`，窗内坐标 `[2000, 3023)`（链 `+`，长度 `341 aa`，域完整度 `DUAL_DOMAIN(PF01548+PF02371)`）
- **预测 Bridge RNA 坐标与物理证据**：侧翼 `RE`，窗内坐标 `[3023, 3297)`（长度 `274 nt`）；`MFE = -78.1 kcal/mol`（`-0.285 kcal/mol/nt`）；`FAKE_HAIRPIN = 0.2516`，亚型折叠概率=`0.2525`；`TPN = 7 bp`（`HALF_MATCH_EXPANDED_CANDIDATE`）；DNA 锚点=`subterminal_ir_mm2`。
- **亚末端倒置重复（Subterminal IR）详情**：`found=True`, `ir_len=15`, `mismatches=2`, `confidence=low`, `left_ir=AGATGGTCTACCCCC`, `right_ir=GGGGGAAGACCATAT`
- **本地 AlphaFold 3 3D 预测质量**：`pTM = 0.86`, `mean pLDDT = 92.24`, `ranking_score = 0.86`, `MSA depth = 256`
- **离线 Foldseek Top-3 实验 PDB 命中**：
  - `8wt9-assembly1_D`：`fident=0.181`, `E-value=1.797e-13`, `prob=1.0`, `alnTM=0.7209`, `qTM=0.6509`, `tTM=0.7082`
  - `8wt6-assembly1_D`：`fident=0.185`, `E-value=2.417e-13`, `prob=1.0`, `alnTM=0.6966`, `qTM=0.6445`, `tTM=0.6867`
  - `8wt7-assembly1_C`：`fident=0.182`, `E-value=5.333e-13`, `prob=1.0`, `alnTM=0.7589`, `qTM=0.6807`, `tTM=0.7491`

**预测 Bridge RNA 序列与 ViennaRNA 二级结构（dot-bracket）**：

```text
RNA (274 nt): AAUAAGAAGUUGAAACAGGGUAAUUUAUACCGUUAACUCCAGCAUUGCGUAGAAAGCAGAAACGAUGAAAAACAGGUCAAACCUGCAUAUCGAAAACCUGGGAUCGGGGCUUGGCCAGAAUUAAUCAAGGCCGUGUAAGCGUUAAGGACGAUAUGCGCGAAUGUUUCAUCAAGGCCAGAAGCAGUAGCUUCAUCAACAGGCCGAAUAUACGAAAGCAAACCUGUUACUUUCAUUGUCACUGCGUUCUUGCAAUACGGGGGAAGACCAUAUAGGU
MFE (-78.1 kcal/mol): ..................((((.....))))(((..((((.(.((((((.((((.((((..((((((((((((((((.......((((((((....((((....))))((((((((............))))....))))........))))))))((...(((........((((.(((((....))))).......))))......)))...))..)))))))..)))))))))..)))).)))))))))).).))))..))).........
```


## 案例三：多拷贝转座酶位点（Multi-ORF）精准解析案例

- **位点 ID**：`L2_01406` | **物种 / 基因组**：`Deinococcus radiomollis (bacteria)` (`GCF_045784305.1`, `GCF_045784305.1|NZ_CP129909.1`)
- **新颖度（MMseqs2 vs 全部已知参考库）**：`max_pident = 37.8%`（分桶：`30%-50%`，最近参考：`ISFINDER|ISFINDER_ISWen2_IS110_unknown`）
- **三模型共识**：NoLLM=`IS110` / Local 7B=`IS110` / Full CF-BoN3=`IS110` （亚型完全一致=`True`，三模型平均区间 IoU=`1.0`）
- **ORF 与多拷贝信息**：位点内合格 ORF 数=`2`，最终裁决 `orf_idx=0`，窗内坐标 `[2000, 2768)`（链 `+`，长度 `256 aa`，域完整度 `DUAL_DOMAIN(PF01548+PF02371)`）
- **预测 Bridge RNA 坐标与物理证据**：侧翼 `LE`，窗内坐标 `[1740, 2000)`（长度 `260 nt`）；`MFE = -87.8 kcal/mol`（`-0.3377 kcal/mol/nt`）；`FAKE_HAIRPIN = 0.3435`，亚型折叠概率=`0.4852`；`TPN = 9 bp`（`STANDARD_DONOR_MATCH_NO_EMPTY_SITE`）；DNA 锚点=`none`。
- **亚末端倒置重复（Subterminal IR）详情**：`found=True`, `ir_len=15`, `mismatches=0`, `confidence=high`, `left_ir=CTCGTGGGGCAGCCT`, `right_ir=AGGCTGCCCCACGAG`
- **本地 AlphaFold 3 3D 预测质量**：`pTM = 0.77`, `mean pLDDT = 88.43`, `ranking_score = 0.8`, `MSA depth = 256`
- **离线 Foldseek Top-3 实验 PDB 命中**：
  - `8wt7-assembly1_C`：`fident=0.291`, `E-value=1.192e-16`, `prob=1.0`, `alnTM=0.9304`, `qTM=0.8463`, `tTM=0.7123`
  - `8wt9-assembly1_D`：`fident=0.29`, `E-value=3.218e-16`, `prob=1.0`, `alnTM=0.9253`, `qTM=0.8489`, `tTM=0.7036`
  - `8wt6-assembly1_D`：`fident=0.292`, `E-value=2.809e-14`, `prob=1.0`, `alnTM=0.909`, `qTM=0.8582`, `tTM=0.6975`

**预测 Bridge RNA 序列与 ViennaRNA 二级结构（dot-bracket）**：

```text
RNA (260 nt): GUCAGGCAUGUCGGUUAUGAUUCCAGACUUCUACCUUAUAUCUAGGUCGCGGCAACAUUCCUGAUCAGAAUGAGCUGUCCGGCCAGUCCGGAUCAGCAAGCCAGUACGCACUUUUGGUCGUUCGAGGCCGUGCCUUAGACCUGGCUGAUCCGGGCGCUUUCUUGCAGACUGCACCCUAUCCAAGGCUUCGAGCCUGCAUAUAAGAGACAGUCCGAGUAAAGCACUGCUGACCUGACCACCCCACUUUUCAGGGAGGUUUU
MFE (-87.8 kcal/mol): ((((((((.(((((........)).)))................(((((.((((.(((((.......)))))...))))))))).((((((((((((.((.......((((....((((......)))))))).......)).))))))))))))(((((((((..((((((..........(((((...)))))..........).))))))))).))))).....)).))))))(..(((........)))..)....
```

