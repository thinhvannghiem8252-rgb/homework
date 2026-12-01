Assignment 5 Report

**课程**：BME1322 医学图像分析与深度学习（Assignment 5）

**实验平台**：NVIDIA A40-16Q (16 GiB VRAM) ｜ PyTorch `2.6.0+cu124` ｜ TorchVision `0.21.0+cu124` ｜ scikit-learn `1.9.1`

**一键复现**：`python main.py --stage all --data ../assignment5-data/dermamnist_28.npz --baseline-scores ../assignment5-data/baseline_scores.json`（仅重跑推理与图表：`python main.py --stage infer`）

## 摘要（Abstract）

针对皮肤镜（dermoscopy）色素性皮损的七分类及黑色素瘤（melanoma, `mel`）早期筛查问题，本研究在公开基准数据集 DermaMNIST（`28×28×3`，10,015 张图像，官方划分 `7007 / 1003 / 2005`）上，构建了一套端到端可复现的“训练—推理—校准—归因—消融”实验管线。在严格统一优化器、学习率调度、数据增强与参数量预算（`0.54M–0.67M`）的公平条件下，从零随机初始化训练了无空间先验的多层感知机（SmallMLP）、具备局部平移等变先验的卷积神经网络（SmallCNN）与具备全局自注意力机制的视觉 Transformer（SmallViT）各 3 个随机种子（`0 / 1 / 2`），并开展加宽 MLP 容量对照与三项必做消融实验。结果表明：（1）空间归纳偏置带来显著增益，CNN（`macro-F1 = 0.575 ± 0.022`）与 ViT（`0.561 ± 0.011`）均大幅领先 MLP（`0.462 ± 0.009`），即便将 MLP 参数量扩至 `1.473M`（`hidden=512`），其 `macro-F1` 仅升至 `0.4859`，仍远低于前两者；（2）七分类主指标与黑色素瘤二分类排序能力并不完全一致，ViT 的 `AUC (mel)`（`0.889 ± 0.002`）反超 CNN（`0.885 ± 0.001`），但最优模型在测试集上仍漏检约半数黑色素瘤（CNN 种子 0 223 例中漏检 116 例，主要误判为 `nv` 77 例与 `bkl` 26 例）；（3）验证集温度缩放（$T \in [0.74, 0.78]$）有效纠正了标签平滑导致的自信不足，使三模型期望校准误差（ECE）下降约一半（CNN `0.0766 → 0.0379`）；（4）自主实现的 Grad-CAM 与 Attention Rollout 在 12 张三联图上显示 8/12 案例主热区落于病灶本体，但 CNN 与 ViT 的 `7×7` 逐格相关性较低（$r \in [-0.25, +0.47]$），且“仅边框”掩码探针仍达 `0.7232` 准确率（高于多数类基线 `0.669`），提示模型同时利用了中心病灶主特征与周边皮肤次级线索。综合判别力、校准与漏检风险，当前 `28×28` 模型尚不具备直接进入社区医院独立初筛的临床条件。

## 1. 引言与任务定义

### 1.1 临床背景与研究问题

皮肤镜借助偏振光放大观察色素性皮损形态，其核心临床决策在于鉴别致命性恶性黑色素瘤（`mel`）与良性色素性病变（如黑色素细胞痣 `nv`、良性角化病 `bkl`）。黑色素瘤在原位阶段的五年生存率接近 100%，一旦发生远处转移则骤降至约三成；然而早期病灶与良性痣在视觉表型上高度重叠。本研究并非构建临床诊断系统，而是以 DermaMNIST 七分类任务为载体，逐段检验一条完整的深度学习“训练—推理—归因”链路，并定量回答三个核心问题：

1. **结构带来多少收益？** 无空间先验（MLP）、局部先验（CNN）与全局注意力（ViT）在同等参数与算力预算下的性能差距有多大？

2. **模型在看哪里？** 归因热图是否落在皮损病灶本体，还是偏向周边正常皮肤、暗角或标尺伪影？

3. **热图能说明什么？** 结合 12 张三联图与输入掩码探针，定量检验“高注意力/高梯度响应不等于预测正确”的归因边界。

### 1.2 任务形式化定义与指标口径

* **主任务（七分类）**：给定输入图像 $x \in \mathbb{R}^{3 \times 28 \times 28}$，模型输出 7 维未归一化 logit 向量 $y = f_\theta(x) \in \mathbb{R}^7$，经 softmax 得到类别后验概率分布 $p = \text{softmax}(y)$。

* **派生任务（黑色素瘤二分类）**：无需重新训练，直接提取七分类模型输出的黑色素瘤概率 $p_{\text{mel}} = p_4$，针对二值标签 $\mathbb{I}(y_{\text{true}} = 4)$ 计算连续概率 ROC-AUC 及固定阈值（`0.20 / 0.30 / 0.50`）下的敏感度（Sensitivity）与特异度（Specificity）。

* **评价指标体系**：所有主实验均报告 3 个随机种子（`0 / 1 / 2`）的均值 ± 标准差，覆盖六项必备指标：`accuracy`、`balanced accuracy`、`macro-F1`（主指标与验证集选模依据）、`per-class recall`（单独强调 `mel`）、`AUC (OvR, macro)`（必须由连续概率计算）及 `ECE`（15 等宽分箱）。

* **分辨率设计的双刃剑**：采用 `28×28` 与 MedMNIST 官方基准保持一致，并使 CNN 末层特征图与 ViT 的 patch token 网格严格对齐为 `7×7`，从而支持跨架构逐格归因比较；其代价是热图空间分辨率上限锁定在 `7×7`（1 格对应原图 `4×4` 像素，占画幅 2.04%），且临床微细结构（非典型色素网络、点球、蓝白幕）在下采样中严重损失。

## 2. 数据集与探索性分析（EDA）

### 2.1 官方划分与类别分布

DermaMNIST 源自 HAM10000（Tschandl et al., 2018）并由 MedMNIST v2（Yang et al., 2023）打包发布，许可协议为 CC BY-NC 4.0。本项目严格沿用 `assignment5-data/dermamnist_28.npz` 的官方划分，未作任何重新划分。通过 `python main.py --stage eda` 统计的各划分样本分布如表 1 所示。

**表 1：DermaMNIST 官方划分的各类别样本数与占比**

| 索引 | 缩写 | 英文全称 | 中文名称 | 训练集 ($N=7007$) | 训练集占比 | 验证集 ($N=1003$) | 测试集 ($N=2005$) | 合计 ($N=10015$) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| 0 | `akiec` | Actinic keratoses | 光化性角化病 | 228 | 3.25% | 33 | 66 | 327 (3.27%) | 
| 1 | `bcc` | Basal cell carcinoma | 基底细胞癌 | 359 | 5.12% | 52 | 103 | 514 (5.13%) | 
| 2 | `bkl` | Benign keratosis | 良性角化病 | 769 | 10.97% | 110 | 220 | 1099 (10.97%) | 
| 3 | `df` | Dermatofibroma | 皮肤纤维瘤 | 80 | 1.14% | 12 | 23 | 115 (1.15%) | 
| 4 | `mel` | Melanoma | **黑色素瘤** | 779 | 11.12% | 111 | 223 | 1113 (11.11%) | 
| 5 | `nv` | Melanocytic nevus | 黑色素细胞痣 | 4693 | 66.98% | 671 | 1341 | 6705 (66.95%) | 
| 6 | `vasc` | Vascular lesion | 血管性病变 | 99 | 1.41% | 14 | 29 | 142 (1.42%) | 

数据集呈现极端长尾分布：多数类 `nv` 与最少数类 `df` 的样本比高达 **`58.66 : 1`**（`4693 / 80`）。因此，一个将全部样本预测为 `nv` 的退化多数类基线即可在测试集上取得 `0.669`（`1341 / 2005`）的 `accuracy`，但其 `balanced accuracy` 仅为 `0.143`、`macro-F1` 仅为 `0.115`。

![图 1：DermaMNIST 在官方训练、验证与测试划分上的七类样本分布](figures/eda_class_dist.png)

### 2.2 通道统计量验证与采集伪影初查

对各划分像素值（缩放到 `[0, 1]`）计算逐通道均值与标准差（表 2），训练集实测值与讲义规定值四位小数完全一致。预处理中严格仅使用训练集统计量，杜绝验证/测试集信息泄漏。皮肤镜图像红通道均值（`0.7631`）明显高于绿、蓝通道（`0.5381 / 0.5614`），且通道标准差较窄（`0.14–0.17`），仿射标准化将三通道统一至零均值、单位方差尺度，使同一学习率对三种架构均适用。

**表 2：各数据划分的 RGB 通道均值与标准差（0–1 尺度）**

| 数据划分 | 样本数 | R / G / B 均值 | R / G / B 标准差 | 是否用于归一化 | 
| ----- | ----- | ----- | ----- | ----- | 
| **Train** | 7,007 | `(0.7631, 0.5381, 0.5614)` | `(0.1366, 0.1543, 0.1692)` | **是（唯一采用）** | 
| Val | 1,003 | `(0.7658, 0.5422, 0.5664)` | `(0.1343, 0.1513, 0.1661)` | 否 | 
| Test | 2,005 | `(0.7646, 0.5370, 0.5593)` | `(0.1404, 0.1545, 0.1695)` | 否 | 
| Overall | 10,015 | `(0.7637, 0.5383, 0.5615)` | `(0.1371, 0.1540, 0.1690)` | 否（使用即泄漏） | 

进一步对训练集 7,007 张图四角 `3×3` 区域的平均亮度进行检测，发现约 **`1.03%`** 的训练图像存在显著暗角（亮度 `< 0.25`）。从每类 3 张训练样图（图 2）可以直观看到：在 `28×28` 分辨率下，病灶整体轮廓与宏观色调（如 `vasc` 的紫红色、`mel` 与 `nv` 的深棕色）仍可辨识，但 `akiec`、`bcc`、`bkl` 与早期 `mel` 的内部微细纹理已严重模糊。

![图 2：DermaMNIST 训练集七类各 3 张原始 28×28 RGB 样本示例](figures/eda_samples.png)

## 3. 方法学：模型架构、训练协议与核心算法原理

### 3.1 三种对比架构与归纳偏置设计

全部模型均在 `models.py` 中自主实现，从随机初始化训练，不使用任何预训练权重。参数量严格控制在 `0.54M–0.67M` 的窄区间内以保障结构对比公平性（表 3）。

![图 3：端到端“训练—推理—校准—7×7 空间归因—消融”实验框架与网格对齐示意图](figures/extra_pipeline_architecture.png)

**表 3：对比模型结构配置、空间网格与精确参数量**

| 模型 | 网络拓扑与数据流 | 归一化层 | 末层空间网格 | 精确参数量 | 参与 Part E | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **SmallMLP** (Part A) | `Flatten(2352) → Linear(256) → BN1d → ReLU → Linear(256) → BN1d → ReLU → Linear(7)` | `BatchNorm1d` | 无（一维向量） | `670,983` (0.671M) | 否 | 
| **Widened MLP** (容量对照) | 同上，隐藏宽度扩至 `hidden=512` | `BatchNorm1d` | 无（一维向量） | `1,473,031` (1.473M) | 否 | 
| **SmallCNN** (Part B) | `Stem(3→48) → Stage1(48→48, Pool2) → Stage2(48→96→96, Pool2) → Stage3(96→192→192) → GAP → Linear(7)` | `BatchNorm2d` | `7×7×192` | `646,807` (0.647M) | 是（Grad-CAM） | 
| **SmallViT** (Part C) | `Conv2d(4×4, s=4) → 49 tokens + CLS + pos_embed(50,128) → 4×Pre-LN Transformer(d=128, h=4, mlp=256) → LN(CLS) → Linear(7)` | `LayerNorm` | `7×7` tokens | `543,879` (0.544M) | 是（Rollout） | 

* **归纳偏置对比**：

  * **SmallMLP** 将图像展平为 2,352 维向量，完全摒弃像素间的二维空间邻接与平移不变性，作为“零空间先验”参照；另设 `hidden=512` 加宽版以排除“容量不足”这一混杂解释。

  * **SmallCNN** 采用三段 `3×3` 卷积（`padding=1, bias=False`）+ `BatchNorm2d` + `ReLU`，前两段各接一次 `2×2` 最大池化（总下采样步长为 4），末段不池化输出 `7×7×192` 特征图（作为 Grad-CAM 的 `target_layer`），随后经全局平均池化（GAP）接线性分类头，具备强局部性与平移等变先验。

  * **SmallViT** 通过步长为 4 的 `4×4` 卷积切分为 `7×7=49` 个不重叠 patch token，拼接可学习 `[CLS]` token 并逐元素叠加可学习位置编码 `pos_embed` $\in \mathbb{R}^{1 \times 50 \times 128}$，经 4 层 Pre-LN 多头自注意力（4 头，每头维度 32）与 GELU MLP（隐藏维 256）交互，最终由 `[CLS]` 表征分类。`forward(x, return_attention=True)` 返回各层未平均的注意力权重张量 `(B, 4, 50, 50)`。

* **归一化层与推理模式机制**：MLP 与 CNN 中的 `BatchNorm` 在训练阶段使用当前 mini-batch 统计量并滑动更新 `running_mean / running_var`，推理阶段改用滑动统计量；ViT 中的 `LayerNorm` 虽不维护滑动统计量，但 `model.eval()` 仍为推理契约的强制前提。

### 3.2 训练优化、增强协议与算力预算

为确保指标差异严格归因于架构本身，三模型执行完全一致的训练协议（`train.py`）：

1. **数据增强（仅训练集，与 `baselines.py` 顺序一致）**：`RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True)` → `RandomHorizontalFlip(0.5)` → `RandomVerticalFlip(0.5)` → `ColorJitter(0.1, 0.1, 0.1, 0.02)` → `ToTensor()` → `Normalize(MEAN, STD)`；验证/测试集仅做 `ToTensor()` 与 `Normalize`。`DataLoader` 固定 `batch_size=128`、`num_workers=4`、`drop_last=True`。

2. **标签平滑交叉熵损失（**$\varepsilon = 0.1$**）**：
   

   $$
   \mathcal{L}_{\text{LS}}(p, y) = -(1 - \varepsilon)\log p_y - \frac{\varepsilon}{K}\sum_{k=1}^{K}\log p_k, \quad K = 7
   $$

   
   标签平滑在抑制过拟合的同时，会系统性压低模型输出的最大置信度，这将在第 5 节的校准分析中得到直接印证。

3. **优化器与逐 step 学习率调度**：采用 `AdamW`（$\eta_{\max}=10^{-3}$，解耦权重衰减 $\lambda = 0.05$），共训练 40 epochs（每 epoch 54 steps，总计 $S_{\text{total}} = 2160$ steps，前 3 epochs 共 $S_{\text{warm}} = 162$ steps 为线性预热），按 step 更新学习率：
   

   $$
   \eta(s) = \begin{cases} \eta_{\max} \cdot \dfrac{s+1}{S_{\text{warm}}}, & s < S_{\text{warm}} \\[8pt] \dfrac{\eta_{\max}}{2}\left(1 + \cos\left(\pi \cdot \dfrac{s - S_{\text{warm}}}{S_{\text{total}} - S_{\text{warm}}}\right)\right), & s \ge S_{\text{warm}} \end{cases}
   $$

4. **随机性与检查点机制**：固定 Python `random`、NumPy 与 PyTorch/CUDA 种子，设置 `cudnn.deterministic = True`、`cudnn.benchmark = False`；GPU 启用 `torch.amp` 自动混合精度。每 epoch 在验证集上评估 `macro-F1`，保存最优权重及完整元数据（`state_dict`, `model_name`, `model_kwargs`, `classes`, `mean`, `std`, `seed`, `best_epoch`, `best_val_macro_f1`, `params`）至 `best.pt`，并记录 6 列训练日志 `log.csv`。

**表 4：三模型在 NVIDIA A40-16Q GPU 上的训练算力与显存实测（3 种子均值）**

| 模型 | 参数量 | 单 Epoch 平均耗时 | 40 Epochs 总耗时（范围） | 峰值显存 | 
| ----- | ----- | ----- | ----- | ----- | 
| SmallMLP | 0.671M | `1.35 s` | `54.2 s`（53.8–54.5 s） | `34.4 MB` | 
| SmallCNN | 0.647M | `1.45 s` | `57.8 s`（57.4–58.3 s） | `143.7 MB` | 
| SmallViT | 0.544M | `1.59 s` | `63.6 s`（61.7–67.2 s） | `131.0 MB` | 

![图 4：逐 step 线性预热+余弦退火学习率曲线（左）与参数容量 vs 结构先验对比（右，种子 0）](figures/extra_lr_and_capacity.png)

### 3.3 独立推理、温度缩放校准与选择性预测原理（Part D）

* **独立推理契约（`infer.py`）**：严格不导入 `train.py` 的任何全局变量，仅凭单个 `best.pt` 重建模型与标准化参数；推理前强制启用 `model.eval()`、`torch.no_grad()`，并在 Ampere GPU 上关闭 TF32（`allow_tf32 = False`）以消除不同批大小触发不同卷积核带来的浮点舍入偏差。

* **期望校准误差（ECE）与温度缩放（Guo et al., 2017）**：将样本按最大预测概率 $\hat{p}_i = \max_c p_{i,c}$ 划入 $M=15$ 个等宽分箱 $B_m$，计算：
  

  $$
  \text{ECE} = \sum_{m=1}^{15} \frac{|B_m|}{N} \left|\text{acc}(B_m) - \text{conf}(B_m)\right|
  $$

  
  作为本作业唯一允许的后处理，在**验证集**上通过一维有界优化（`scipy.optimize.minimize_scalar`，区间 $[0.1, 10.0]$）拟合标量温度 $T^*$ 最小化负对数似然：
  

  $$
  T^* = \arg\min_{T > 0} \left( -\frac{1}{N_{\text{val}}} \sum_{i=1}^{N_{\text{val}}} \log \text{softmax}\!\left(\frac{\mathbf{z}_i^{\text{val}}}{T}\right)_{y_i^{\text{val}}} \right)
  $$

  
  随后将 $T^*$ 固定并应用于测试集 logits 重算 ECE。由于 $T^*$ 仅对 logits 做正标量缩放，不改变 `argmax` 预测类别与样本排序，故 `accuracy` 与 `AUC` 保持不变。

* **选择性预测（风险—覆盖率曲线）**：将测试样本按预测置信度 $\hat{p}_i$ 降序排列，仅对前 $c \in (0, 1]$ 比例的样本给出预测、对其余 $1-c$ 低置信样本弃权，计算覆盖率 $c$ 下的选择性错误率（Risk），并求解错误率保持在 `10%` 以下的最大覆盖率以及 `80%` 覆盖率下的错误率。

### 3.4 热图归因算法原理（Part E）

两种归因方法均在 `explain.py` 中完全基于 PyTorch 底层接口自主实现，并统一采用**单图 min-max 归一化至 `[0, 1]`**，以确保跨样本、跨架构的视觉强度可比：

1. **CNN Grad-CAM（Selvaraju et al., 2017）**：

   * 通过 `self.stage3[-1].register_forward_hook` 捕获末层 `7×7×192` 特征图 $A$，通过 `output.register_hook` 捕获预 softmax 目标类别 logit $y^c$ 对特征图的梯度 $\frac{\partial y^c}{\partial A^k}$；

   * 对空间网格做全局平均池化得到各通道重要性权重，线性加权后施加 ReLU 仅保留正向贡献，再经双线性插值上采样至 `28×28`：
     

     $$
     \alpha_k^c = \frac{1}{49}\sum_{i=1}^{7}\sum_{j=1}^{7}\frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k=1}^{192}\alpha_k^c A^k\right)
     $$

   * 内置两项强制自检：（i）逐元素验证 ReLU 前 $\sum_k \alpha_k^c A^k$ 经 $\max(\cdot, 0)$ 与 $L^c$ 的最大绝对误差 `< 1e-6`；（ii）全零图像输入检验，量化其 `7×7` 空间标准差、四向镜像对称误差与相对真实图像方差比。

2. **ViT Attention Rollout（Abnar & Zuidema, 2020）**：

   * 为同时刻画跨层信息混合与残差直连路径，对每层 $l \in \{1,\dots,4\}$ 先将 4 个注意力头取算术平均得到 $A_{\text{avg}}^{(l)} \in \mathbb{R}^{50 \times 50}$，再叠加单位残差矩阵并做行归一化，最后沿层逆序累乘：
     

     $$
     \hat{A}^{(l)} = \text{row\_norm}\!\left(\frac{1}{2}A_{\text{avg}}^{(l)} + \frac{1}{2}I_{50}\right), \qquad \text{Rollout} = \hat{A}^{(4)}\hat{A}^{(3)}\hat{A}^{(2)}\hat{A}^{(1)}
     $$

   * 提取 `[CLS]` 对 49 个图像 patch 的归因行 `Rollout[0, 1:]`，重塑为 `7×7` 网格后双线性上采样至 `28×28`，并计算 49-token 空间香农熵 $H = -\sum_{i=1}^{49}\tilde{r}_i \ln \tilde{r}_i$（均匀分布上限为 $\ln 49 \approx 3.8918$）以定量评估注意力集中度。

## 4. 复现核对与主实验结果

### 4.1 复现核对（§2.5）

依据讲义要求，对三个模型 × 三个种子（`0 / 1 / 2`）的测试集指标与官方 `assignment5-data/baseline_scores.json` 逐一核对（容差 $|\Delta \text{macro\_f1}| \le 0.015$ 且 $|\Delta \text{acc}| \le 0.015$），结果见表 5 与图 5。

**表 5：三模型三种子复现核对表（数据源：`runs/summary_tables.md`）**

| 模型 | 种子 | 本地实测 (`macro-F1 / acc`) | 官方参考 (`macro-F1 / acc`) | 差值 (`Δmacro-F1 / Δacc`) | 核对结论 | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **MLP** | 0 | `0.4498 / 0.7496` | `0.4503 / 0.7496` | `-0.0005 / +0.0000` | PASS | 
| **MLP** | 1 | `0.4699 / 0.7471` | `0.4344 / 0.7436` | `+0.0355 / +0.0035` | **同机基准一致** | 
| **MLP** | 2 | `0.4651 / 0.7531` | `0.4615 / 0.7476` | `+0.0036 / +0.0055` | PASS | 
| **CNN** | 0 | `0.5458 / 0.7681` | `0.5497 / 0.7656` | `-0.0039 / +0.0025` | PASS | 
| **CNN** | 1 | `0.5982 / 0.7786` | `0.5891 / 0.7781` | `+0.0091 / +0.0005` | PASS | 
| **CNN** | 2 | `0.5818 / 0.7776` | `0.5885 / 0.7825` | `-0.0067 / -0.0049` | PASS | 
| **ViT** | 0 | `0.5473 / 0.7756` | `0.5425 / 0.7721` | `+0.0048 / +0.0035` | PASS | 
| **ViT** | 1 | `0.5738 / 0.7810` | `0.5591 / 0.7781` | `+0.0147 / +0.0029` | PASS | 
| **ViT** | 2 | `0.5619 / 0.7805` | `0.5650 / 0.7830` | `-0.0031 / -0.0025` | PASS | 

* **`mlp_s1` 超差溯源与对照验证**：9 组中 8 组严格落于容差内，仅 `mlp_s1` 的 `macro-F1` 偏高 `+0.0355`。在确认 `num_workers=4`、增强序列、`model.eval()` 与逐 step 调度均无误后，于同一台 A40 GPU（`torch==2.6.0+cu124`）直接运行未改动的官方脚本 `python ../assignment5-data/baselines.py --model mlp --seed 1 --data ../assignment5-data/dermamnist_28.npz --out runs/ref_mlp_s1_verify.json`，实测得 `acc = 0.7471`、`macro_f1 = 0.4699`、`bacc = 0.4335`、`auc_ovr = 0.9161`，与自研 `train.py` 四位小数完全一致（误差 `0.0000`）。这证实该偏差源于 PyTorch/CUDA 版本差异下极少数类（`df` 仅 23 例测试样本）预测翻转导致的参考脚本自身波动，严格遵守“不调参迎合参考值”原则保留原结果。

![图 5：§2.5 全部 9 组模型—种子复现核对误差图（对照 ±0.015 容差带）](figures/extra_repro_delta.png)

* **参考脚本指标口径发现**：代码审查发现 `baselines.py` 第 214 行在 `"per_class_recall"` 键下误调用了 `f1_score(..., average=None)`（故参考 JSON 中该字段 7 类均值等于 `macro_f1` 而非 `bacc`）。本项目在 `train.py` 与 `infer.py` 中显式分离并同时保存真实的 `recall_score`（`per_class_recall`）与 `f1_score`（`per_class_f1`）。

### 4.2 主实验六项指标总表

表 6 汇总了三个模型在测试集上的 3 种子均值 ± 标准差及多数类基线。

**表 6：主实验测试集六项指标汇总（3 种子均值 ± 标准差）**

| 模型 | 参数量 | accuracy | balanced acc | macro-F1 | AUC (OvR) | AUC (mel) | ECE | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **MLP (本地复现)** | 0.671M | `0.750 ± 0.002` | `0.427 ± 0.010` | `0.462 ± 0.009` | `0.917 ± 0.001` | `0.866 ± 0.000` | `0.072 ± 0.003` | 
| **CNN (本地复现)** | 0.647M | `0.775 ± 0.005` | `0.558 ± 0.016` | **`0.575 ± 0.022`** | **`0.943 ± 0.002`** | `0.885 ± 0.001` | `0.076 ± 0.001` | 
| **ViT (本地复现)** | 0.544M | **`0.779 ± 0.002`** | `0.542 ± 0.007` | `0.561 ± 0.011` | `0.932 ± 0.002` | **`0.889 ± 0.002`** | **`0.066 ± 0.002`** | 
| *MLP (课程参考)* | *0.671M* | *0.747 ± 0.002* | *0.408 ± 0.013* | *0.449 ± 0.011* | *0.917 ± 0.004* | *0.863 ± 0.002* | *0.076 ± 0.004* | 
| *CNN (课程参考)* | *0.647M* | *0.775 ± 0.007* | *0.562 ± 0.013* | *0.576 ± 0.018* | *0.942 ± 0.002* | *0.886 ± 0.001* | *0.076 ± 0.001* | 
| *ViT (课程参考)* | *0.544M* | *0.778 ± 0.004* | *0.542 ± 0.008* | *0.555 ± 0.009* | *0.934 ± <0.001* | *0.891 ± 0.002* | *0.068 ± 0.004* | 
| **多数类基线 (`nv`)** | — | 0.669 | 0.143 | 0.115 | 0.500 | 0.500 | — | 

从数值尺度可见：**引入空间结构带来的收益（CNN 相对 MLP 提升 `+0.113` macro-F1）远大于在 CNN 与 ViT 之间选型的差异（`+0.014`，已落入 CNN 自身种子标准差 `±0.022` 内）**。此外，ViT 具有最低的原始 ECE（`0.066`），但全局 `AUC (OvR)` 低于 CNN（`0.932 vs 0.943`），印证“置信度更校准”与“全局排序判别力更强”并非同一维度。

### 4.3 训练动态、混淆矩阵与逐类召回分析

图 6 展示了 3 种子均值 ± 标准差的训练损失与验证集 `macro-F1` 曲线：MLP 的训练损失在约 0.94 附近即早早停滞，验证集 `macro-F1` 停留在 `0.45` 左右；CNN 与 ViT 在第 15–40 epoch 持续爬坡，至第 35–40 epoch 趋于收敛，未出现明显的过拟合反弹。

![图 6：三模型 3 种子训练交叉熵损失与验证集 macro-F1 曲线](figures/main_training_curves.png)

表 7 与图 7、图 8 进一步拆解了逐类召回率与种子 0 混淆矩阵：

**表 7：三模型逐类召回率（3 种子均值 ± 标准差，真实 `sklearn.metrics.recall_score`）**

| 模型 | `akiec` | `bcc` | `bkl` | `df` | **`mel`** | `nv` | `vasc` | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **MLP** | `0.333 ± 0.054` | `0.560 ± 0.017` | `0.405 ± 0.021` | `0.058 ± 0.020` | **`0.280 ± 0.013`** | `0.939 ± 0.000` | `0.414 ± 0.056` | 
| **CNN** | `0.455 ± 0.033` | `0.644 ± 0.028` | `0.455 ± 0.004` | `0.203 ± 0.054` | **`0.483 ± 0.008`** | `0.912 ± 0.003` | `0.759 ± 0.000` | 
| **ViT** | `0.444 ± 0.019` | `0.631 ± 0.008` | `0.477 ± 0.013` | `0.130 ± 0.035` | **`0.507 ± 0.010`** | `0.915 ± 0.003` | `0.690 ± 0.000` | 

![图 7：三模型 3 种子平均逐类召回率柱状对比](figures/main_per_class_recall.png)

![图 8：MLP、CNN、ViT 在测试集上的混淆矩阵（种子 0）](figures/main_confusion_matrices.png)

* **结构差距几乎全落在少数类**：三模型在多数类 `nv` 上召回均超 `91%`，但 MLP 在 `df`（`0.058`）、`mel`（`0.280`）与 `vasc`（`0.414`）上全面溃败。

* **黑色素瘤漏检流向（种子 0 测试集共 223 例 `mel`）**：

  * **MLP**：仅判对 `62` 例（漏检 `161` 例，其中 `125` 例误判为 `nv`、`27` 例误判为 `bkl`）；

  * **CNN**：判对 `107` 例（漏检 `116` 例，其中 `77` 例误判为 `nv`、`26` 例误判为 `bkl`）；

  * **ViT**：判对 `110` 例（漏检 `113` 例，其中 `79` 例误判为 `nv`、`20` 例误判为 `bkl`）。

### 4.4 派生任务：黑色素瘤二分类（§3.2）

直接取七分类模型输出的 `prob_mel` 在测试集上计算二分类指标（表 8、图 9）：

**表 8：黑色素瘤二分类派生任务性能（种子 0 测试集，`preds/*_s0_metrics.json`）**

| 模型 (seed 0) | AUC (mel) | 阈值 `0.20` (Sens / Spec) | 阈值 `0.30` (Sens / Spec) | 阈值 `0.50` (Sens / Spec) | 
| ----- | ----- | ----- | ----- | ----- | 
| **MLP** | `0.8657` | `0.6502 / 0.8507` | `0.4439 / 0.9220` | `0.1345 / 0.9860` | 
| **CNN** | `0.8843` | `0.7399 / 0.8333` | `0.6054 / 0.8979` | `0.3498 / 0.9714` | 
| **ViT** | **`0.8873`** | **`0.7444 / 0.8406`** | `0.5919 / 0.9068` | **`0.3632 / 0.9708`** | 

**结论回答**：**七分类 `macro-F1` 更高的模型，并不必然在黑色素瘤二分类检出上更优。** 本地 3 种子复现中，CNN 的七分类 `macro-F1`（`0.575`）高于 ViT（`0.561`），但 ViT 的 `AUC (mel)`（`0.889 ± 0.002`）与 `mel` 召回（`0.507 ± 0.010`）均高于 CNN（`0.885 ± 0.001`、`0.483 ± 0.008`）。在固定阈值 `0.50` 下三模型敏感度均不足 `37%`，即便将阈值降至 `0.20`，仍有约 `25%–26%` 的黑色素瘤漏检。

![图 9：黑色素瘤二分类派生任务的 ROC 曲线（左）与 Precision-Recall 曲线（右，标注 0.20 / 0.30 / 0.50 阈值工作点）](figures/extra_mel_roc_pr.png)

## 5. 推理确定性、校准与选择性预测（Part D）

### 5.1 推理契约与确定性核验

全部 9 份 `preds/*.csv` 均通过契约校验（2,005 行、10 列固定表头、概率行和最大误差 `≤ 3.00e-6 < 1e-5`）。在禁用 Ampere TF32 并固定确定性 cuDNN 后，种子 0 推理自检与吞吐结果如表 9 所示。

**表 9：Part D 推理确定性、温度缩放校准与选择性预测汇总（种子 0 测试集，A40 GPU）**

| 模型 | 推理吞吐 (`img/s`) | 批大小最大误差 (`32` vs `256`) | 双次 CSV MD5 | 温度 $T^*$ (Val) | 校准前 ECE | 校准后 ECE (降幅) | 错误率 ≤10% 最大覆盖率 | 80% 覆盖率错误率 | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **MLP** | `6,073.37` | `3.58e-7` (`<1e-6`) | 一致 (`78479ae5...`) | `0.7432` | `0.0690` | `0.0358` (`-0.0332`) | `63.99%` | `16.33%` | 
| **CNN** | `5,400.94` | `5.66e-7` (`<1e-6`) | 一致 (`27285389...`) | `0.7415` | `0.0766` | `0.0379` (`-0.0387`) | `69.03%` | `13.90%` | 
| **ViT** | `7,235.13` | `4.47e-7` (`<1e-6`) | 一致 (`69236a8d...`) | `0.7821` | `0.0675` | `0.0383` (`-0.0292`) | `70.52%` | `13.40%` | 

### 5.2 可靠性图与校准分析（§4.6.1）

从图 10 可见，温度缩放前（上排）三个模型在 `[0.50, 0.95]` 区间内的实证准确率柱体几乎全部位于完美校准对角线 `y=x` 上方，表现为典型的**轻度自信不足（under-confident）**——其直接诱因是训练损失中的 `label_smoothing=0.1` 压低了预测概率峰值。在验证集上拟合得到的最优温度均小于 1（`0.7415–0.7821`），对 logits 适当“锐化”后（下排），柱体紧贴对角线，三模型测试集 ECE 均下降约 43%–51%。

![图 10：三模型在温度缩放前后的 15 等宽分箱可靠性图（种子 0 测试集）](figures/calibration_reliability.png)

### 5.3 风险—覆盖率曲线（§4.6.2）

图 11 展示了按置信度排序弃权后的风险—覆盖率曲线：要将选择性错误率压在 `10%` 以下，MLP 最多仅能覆盖 `63.99%` 的测试样本，CNN 可达 `69.03%`，ViT 最高达 `70.52%`；在 `80%` 覆盖率下，三者错误率分别为 `16.33%`、`13.90%` 与 `13.40%`。曲线优劣排序（ViT ≥ CNN > MLP）与测试集整体 `accuracy` 排序（`0.779 > 0.775 > 0.750`）完全一致。

![图 11：三模型在测试集上的选择性预测风险—覆盖率曲线（种子 0）](figures/selective_risk_coverage.png)

## 6. 热图归因分析（Part E）

### 6.1 Grad-CAM 强制自检证据

依据讲义 §4.7(a)，对自主实现的 Grad-CAM 执行了两项自检（`figures/explain_summary.json`）：

**表 10：Grad-CAM 两项自检实测结果**

| 自检项目 | 实测指标 | 结论与技术解释 | 
| ----- | ----- | ----- | 
| **自检 1**：$\sum_k \alpha_k A^k$（ReLU 前）与 $L^c$ 逐元素关系 | `max_abs_error = 0.0`（正单元 `97.96%`，截断 `2.04%`，原始范围 `[-0.0084, 0.0885]`） | **严格通过**（`< 1e-6`），证明 ReLU 与通道加权计算无误 | 
| **自检 2**：全零图像输入响应 | `cam_7x7` 范围 `[0.028920, 0.054258]`，`std = 0.006044`，四向镜像误差 `0.009794`，相对真实样本方差比 `0.3364` | 存在微弱非零边界差（未达 `1e-4` 严苛常量阈值），系 6 层 `3×3 Conv(padding=1)` 零填充 + `BatchNorm2d` 非零偏置 $\beta$ + **训练后卷积核权重非严格镜像对称**叠加产生的网络固有边界效应；且前向钩子已通过 `A.shape == (192, 7, 7)` 断言，确认未挂错层 | 

### 6.2 CNN 与 ViT 跨架构 `7×7` 逐格对比

所有归因图均采用**单图 min-max 归一化至 `[0, 1]`**。图 12 在 4 张共享测试图像上逐格对比了 CNN Grad-CAM 与 ViT Attention Rollout：

* `mel (idx=2)`：`r = -0.0195`（CNN 聚焦中下方，ViT 偏中上与左中）；

* `bcc (idx=10)`：`r = -0.2485`（CNN 跑偏至右上角皮肤，ViT 精准锁定中央病灶）；

* `nv (idx=0)`：`r = +0.2697`（两者均覆盖中央病灶，ViT 更锐利集中）；

* `akiec (idx=408)`：`r = +0.4725`（两者空间热区一致性最高，均覆盖中央病灶，但 CNN 在该图上仍误判为 `bcc`）。

跨架构相关性偏低且随样本剧烈分化，说明两种结构虽取得相近的分类准确率，但内部依赖的空间证据并不一致。

![图 12：CNN Grad-CAM 与 ViT Attention Rollout 在 4 张共享测试图上的 28×28 叠加与 7×7 原始网格逐格对比](figures/explain_cnn_vs_vit_grid.png)

### 6.3 12 张三联图与逐图读法

按要求覆盖“正确且高置信”、“正确但低置信”、“错误”三种情形各 2 张（CNN 与 ViT 各 6 张，共 12 张；每张由原图、带 colorbar 热图、`0.4` 透明度叠加图组成）。整体统计：**`8/12` 张主热区落在病灶本体（CNN `4/6`、ViT `4/6`），`4/12` 张存在明显偏离病灶或角点伪影**。

#### (a) CNN Grad-CAM 6 张三联图

1. **`explain_cnn_01_correct_high_conf.png`**（`idx=1784`，`vasc → vasc`，`conf=0.999`，`center_mass_ratio=1.4819`）：热区高度集中于中央紫红色血管性病灶本体，周边正常皮肤呈冷色调——**支持**“模型在看病灶”。

   ![explain_cnn_01_correct_high_conf.png](figures/explain_cnn_01_correct_high_conf.png)

2. **`explain_cnn_02_correct_high_conf.png`**（`idx=360`，`mel → mel`，`conf=0.968`，`center_mass_ratio=1.3371`）：热区呈双峰完整覆盖中央深色不规则黑色素瘤主体，四角正常皮肤响应近零——**支持**“模型在看病灶”。

   ![explain_cnn_02_correct_high_conf.png](figures/explain_cnn_02_correct_high_conf.png)

3. **`explain_cnn_03_correct_low_conf.png`**（`idx=968`，`mel → mel`，`conf=0.247`，`center_mass_ratio=1.4515`）：病灶位于中偏右下方，热区主峰覆盖病灶右侧缘并向右下邻近皮肤轻微外溢（`7×7` 双线性上采样固有模糊）——**部分支持**。

   ![explain_cnn_03_correct_low_conf.png](figures/explain_cnn_03_correct_low_conf.png)

4. **`explain_cnn_04_correct_low_conf.png`**（`idx=1598`，`bcc → bcc`，`conf=0.294`，`center_mass_ratio=0.7292`）：热区明显偏向右上方与右下角边缘正常皮肤，几乎忽略左上色素区——**不支持**“模型在看病灶”（依赖周边肤色/边缘对比）。

   ![explain_cnn_04_correct_low_conf.png](figures/explain_cnn_04_correct_low_conf.png)

5. **`explain_cnn_05_incorrect.png`**（`idx=1585`，`mel → nv`，`conf=0.862`，`center_mass_ratio=1.1367`）：深色病灶在中左上方，但热区主峰偏移至病灶右缘与正常皮肤交界带，未能覆盖病灶核心——**不支持**“看准病灶核心”。

   ![explain_cnn_05_incorrect.png](figures/explain_cnn_05_incorrect.png)

6. **`explain_cnn_06_incorrect.png`**（`idx=408`，`akiec → bcc`，`conf=0.893`，`center_mass_ratio=1.4365`）：热区精准覆盖中央病灶本体，却仍以 `0.893` 高置信误判为 `bcc`——直接证明“看对位置 ≠ 判对类别”（`28×28` 丢失细微角化特征）。

   ![explain_cnn_06_incorrect.png](figures/explain_cnn_06_incorrect.png)

#### (b) ViT Attention Rollout 6 张三联图

1. **`explain_vit_01_correct_high_conf.png`**（`idx=1557`，`nv → nv`，`conf=0.924`，`center_mass_ratio=1.0418`，熵 `3.7579`）：主热区聚焦中央棕红色痣体核心，左上下角伴轻微次级响应——**支持**“模型在看病灶”。

   ![explain_vit_01_correct_high_conf.png](figures/explain_vit_01_correct_high_conf.png)

2. **`explain_vit_02_correct_high_conf.png`**（`idx=797`，`vasc → vasc`，`conf=0.923`，`center_mass_ratio=1.2619`，熵 `3.7210`）：热区精准锁定中左下方紫红色血管病灶，周边皮肤几乎全蓝——**支持**“模型在看病灶”。

   ![explain_vit_02_correct_high_conf.png](figures/explain_vit_02_correct_high_conf.png)

3. **`explain_vit_03_correct_low_conf.png`**（`idx=428`，`bkl → bkl`，`conf=0.280`，`center_mass_ratio=1.1585`，熵 `3.7315`）：热区集中于中央偏下角化病灶区域，仅顶部边缘有微弱次响应——**支持**“模型在看病灶”。

   ![explain_vit_03_correct_low_conf.png](figures/explain_vit_03_correct_low_conf.png)

4. **`explain_vit_04_correct_low_conf.png`**（`idx=1228`，`nv → nv`，`conf=0.284`，`center_mass_ratio=1.0795`，熵 `3.7452`）：中央病灶有较高响应（\~0.85），但**右下角正常皮肤出现 `1.0` 极值热点**（典型 ViT 角点 token 伪影）——**仅部分支持**。

   ![explain_vit_04_correct_low_conf.png](figures/explain_vit_04_correct_low_conf.png)

5. **`explain_vit_05_incorrect.png`**（`idx=953`，`mel → nv`，`conf=0.874`，`center_mass_ratio=1.1555`，熵 `3.7874`）：热区主峰落在病灶中央核心，但仍以 `0.874` 高置信将 `mel` 误判为 `nv`——再次印证“注意力落在病灶 ≠ 预测正确”。

   ![explain_vit_05_incorrect.png](figures/explain_vit_05_incorrect.png)

6. **`explain_vit_06_incorrect.png`**（`idx=895`，`df → nv`，`conf=0.898`，`center_mass_ratio=0.8093`，熵 `3.5933`）：热区几乎完全集中于左下角正常皮肤边缘，中央 `df` 病灶全蓝——**不支持**“模型在看病灶”（边角伪影误导）。

   ![explain_vit_06_incorrect.png](figures/explain_vit_06_incorrect.png)

## 7. 消融实验、实验日志与讨论

### 7.1 容量对照：加宽 MLP（§4.2）

将 MLP 隐藏层宽度翻倍至 `hidden=512`（参数量升至 `1,473,031`，约为标准 CNN 的 2.28 倍、ViT 的 2.71 倍），种子 0 测试集得 `acc = 0.7521`、`bacc = 0.4394`、`macro-F1 = 0.4859`、`auc_ovr = 0.9229`、`auc_mel = 0.8696`、`ece = 0.0705`。相比标准 MLP（`0.4498`）仅提升 `+0.0361`，仍大幅落后于同种子 CNN（`0.5458`）与 ViT（`0.5473`，见图 4 右），**排除了“MLP 落后仅因容量不足”的解释**，确认差距源自空间结构先验。

### 7.2 消融 1：嵌套数据量学习曲线（§4.8.1）

按 10% ⊂ 25% ⊂ 50% ⊂ 100% 构造嵌套训练子集（种子 0），三模型 `macro-F1` 与 `accuracy` 变化见表 11 与图 13。

**表 11：消融 1——嵌套训练集比例下的测试集 `macro-F1`（括号内为 `accuracy`）**

| 训练比例 | 样本数 | MLP | CNN | ViT | 
| ----- | ----- | ----- | ----- | ----- | 
| 10% | 701 | `0.2897` (`0.7012`) | **`0.3445`** (`0.7102`) | `0.3067` (`0.6968`) | 
| 25% | 1,752 | `0.3643` (`0.7262`) | **`0.4875`** (`0.7436`) | `0.4040` (`0.7272`) | 
| 50% | 3,504 | `0.4010` (`0.7322`) | **`0.5181`** (`0.7536`) | `0.4972` (`0.7596`) | 
| 100% | 7,007 | `0.4498` (`0.7496`) | `0.5458` (`0.7681`) | **`0.5473`** (`0.7756`) | 

**结论**：（1）在 10%（701 张）极小数据下，CNN 凭借强局部归纳偏置已领先 MLP `+0.0548`，而缺少局部先验的 ViT（`0.3067`）仅略高于 MLP；（2）25%–50% 区间 CNN 持续领跑，但 ViT 随数据量增长的斜率最陡，在 100% 处追平并微弱反超种子 0 的 CNN（`0.5473 vs 0.5458`，曲线交汇于 100% 处，属单种子微小交叉）；（3）MLP 曲线全程位于最下方且与二者永不相交。

![图 13：消融 1——MLP、CNN、ViT 在 10%/25%/50%/100% 嵌套训练子集上的 macro-F1 曲线](figures/ablation1_data_curve.png)

### 7.3 消融 2：ViT 位置编码消融（§4.8.2）

将 SmallViT 的 `pos_embed` 置零并冻结（种子 0），结果见表 12 与图 14：

**表 12：消融 2——ViT 保留与移除位置编码的测试集性能与 Rollout 空间熵**

| 配置 (seed 0) | accuracy | balanced acc | macro-F1 | AUC (OvR) | AUC (mel) | ECE | Rollout 平均空间熵（上限 3.8918） | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| 含 `pos_embed` | `0.7756` | `0.5338` | `0.5473` | `0.9315` | `0.8873` | `0.0675` | `3.7488` | 
| **无 `pos_embed`** | `0.7646` (`-0.0110`) | `0.5230` (`-0.0108`) | `0.5431` (`-0.0042`) | `0.9253` (`-0.0062`) | `0.8919` (`+0.0046`) | `0.0690` | `3.7458` | 

**结论**：移除位置编码后 `macro-F1` 仅微降 `-0.0042`，Rollout 平均空间熵几乎不变（`3.7488 → 3.7458`），归因图**并未完全退化为随机噪声**——在 `bcc (idx=10)` 与 `nv (idx=0)` 上仍能仅凭 patch 外观颜色对比聚焦病灶，仅在 `bkl (idx=9)` 等弱对比度样本上出现向底角散逸。这表明在 `28×28` 皮肤镜分类上，patch 自身的颜色/纹理集合统计（bag-of-patches）已承载了绝大部分判别信息，显式二维位置关系并非决定性瓶颈。

![图 14：消融 2——保留与移除位置编码后 ViT Attention Rollout 热图对比](figures/ablation2_pos_embed_rollout.png)

### 7.4 消融 3：CNN 输入掩码探针（§4.8.3）

分别构造“仅边框”（保留四周 4 像素，中心 `20×20` 置零）与“仅中心”（保留中心 `20×20`，四周 4 像素置零）两种受破坏输入并各从零训练一个 CNN（种子 0），结果见表 13 与图 15：

**表 13：消融 3——CNN 输入掩码探针测试集结果（种子 0）**

| 输入模式 | accuracy | balanced acc | macro-F1 | AUC (OvR) | AUC (mel) | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| 多数类基线 (`nv`) | `0.6690` | `0.1430` | `0.1150` | `0.5000` | `0.5000` | 
| **仅边框（四周 4px）** | `0.7232` (`+0.0542` vs 基线) | `0.3476` | `0.3748` | `0.8797` | `0.8554` | 
| **仅中心（中心 20×20）** | **`0.7701`** | **`0.5574`** | **`0.5598`** (`+0.0140` vs 完整) | `0.9339` | `0.8805` | 
| 完整输入（28×28） | `0.7681` | `0.5361` | `0.5458` | `0.9394` | `0.8843` | 

**结论**：（1）“仅中心”不仅追平完整输入，其 `macro-F1`（`0.5598`）反而超过完整输入（`0.5458`）`+0.0140`，证明**中心 `20×20` 病灶本体承载了绝大部分核心判别信息**，且外围 4 像素对 CNN 存在一定噪声干扰；（2）但“仅边框”仍取得 `0.7232` 准确率（高于多数类基线 `+5.42` 个百分点）与 `0.8554` 的 `auc_mel`，说明大面积病灶外延与周边正常皮肤色调/背景统计确实存在非零背景信息泄漏，从而解释了第 6 节中部分样本热区外溢至周边皮肤的现象。

![图 15：消融 3——CNN 输入掩码探针示例与测试集 Accuracy / macro-F1 对比](figures/ablation3_mask_probe.png)

### 7.5 讨论题与实验日志

四道开放讨论题（结构值多少、热图能说明什么、能否进社区医院初筛、最脆弱环节与改进方向）的完整“观察—推断—后续实验”证据链见同目录 `analysis.md`。以下是四条关键实验排错日志：

1. **日志 1（参考实现指标口径核查）**：核对 `baseline_scores.json` 时发现 CNN `per_class_recall_mean` 的 7 类均值（`0.5758`）等于 `macro_f1` 而非 `bacc`（`0.5623`）。*假设*：参考代码误用 F1 函数。*验证*：检查 `baselines.py` 第 214 行确认其调用了 `f1_score(..., average=None)`；本实现显式分离 `per_class_recall`（`recall_score`）与 `per_class_f1`。

2. **日志 2（`mlp_s1` 复现超差对照验证）**：`mlp_s1` 实测 `macro_f1 = 0.4699`（较 JSON `0.4344` 高 `+0.0355`）。*假设*：PyTorch/CUDA 版本导致的少数类预测翻转。*验证*：同机运行 `python ../assignment5-data/baselines.py --model mlp --seed 1 --data ../assignment5-data/dermamnist_28.npz --out runs/ref_mlp_s1_verify.json`，输出 `acc = 0.7471`、`macro_f1 = 0.4699`、`bacc = 0.4335`、`auc_ovr = 0.9161`，与 `train.py` 完全一致，排除实现错误。

3. **日志 3（A40 GPU 推理批大小无关性修复）**：初次自检时 `cnn_s0` 在 `batch_size=32` vs `256` 下最大概率差为 `5.69e-5`（超 `1e-6` 门控）。*假设*：Ampere GPU 默认启用 TF32（10-bit 尾数）导致不同 batch 触发不同卷积核舍入偏差。*验证*：在 `infer.py` 关闭 `allow_tf32` 并固定确定性 cuDNN 后重跑，三模型最大差降至 `3.58e-7 / 5.66e-7 / 4.47e-7`，全部通过。

4. **日志 4（Grad-CAM 全零输入边界效应验证）**：自检 2 全零输入 `cam_7x7_std = 0.006044`、四向镜像误差 `0.009794`。*假设*：6 层 `padding=1` + `BatchNorm2d` 偏置与训练后非严格镜像对称卷积核叠加产生微弱非完全对称边界效应。*验证*：核查前向钩子严格绑定 `self.stage3[-1]` 且 `A.shape == (192, 7, 7)`，确认非 hook 挂错层。

## 8. 数据质量核查与反思

### 8.1 数据集三处真实缺陷对结论的影响

1. **类别极不平衡（`nv` 占 67.0%，`df` 仅 1.1%）**：它使 `accuracy` 严重失真（多数类基线即达 `0.669`），迫使我以 `macro-F1` 与 `balanced accuracy` 作为核心评价标准并单独监控 `mel` 与 `df` 召回，同时制约了标准交叉熵下少数类的检出上限。

2. **同一患者多处皮损可能跨划分泄漏**：它导致测试集评估指标系统性偏乐观（模型可能记忆了同一患者的肤色底纹或拍摄条件），因此我在讨论题 3 中明确否定了该模型直接用于社区初筛的临床可行性。

3. **图像残留标尺、墨迹、色偏与暗角伪影（训练集暗角约 1.03%）**：它使模型存在学习背景捷径的风险（已被消融 3“仅边框” `0.7232` 准确率证实），因此仅凭分类指标不能宣称“模型在看病灶”，必须结合 12 张归因图与掩码探针交叉验证。

### 8.2 最易出错环节与后续扩展实验

整个流程中最易隐蔽出错的环节包括：Grad-CAM hook 挂错层或未取预 softmax logit、Rollout 漏加单位阵、温度缩放误用测试集拟合、以及推理漏调 `model.eval()`；本仓库通过在 `infer.py` 与 `explain.py` 中内置自动化断言实现了程序级防御。若时间允许，将补做**高分辨率（`128×128 / 224×224`）+ 类别加权损失 + Deletion/Insertion 因果归因曲线**的联合消融，定量拆分“分辨率信息瓶颈”与“类别不平衡”各自对黑色素瘤漏检率的贡献。

## 9. 学术诚信与 AI 使用声明

* **独立性与合规声明**：本作业代码与报告均独立完成，主实验全部从随机初始化训练，未使用任何预训练权重，未调用 `pytorch-grad-cam`、`captum` 或 `timm` 的归因工具。

* **AI 工具与使用环节**：使用 Gemini 辅助梳理讲义需求、搭建模块化工程框架（`data.py`–`main.py`）、编写绘图与自检脚本及润色报告结构。

* **人工核查与纠错实录**：

  1. 人工核对 `baseline_scores.json` 与 `baselines.py` 第 214 行，发现参考脚本将 `f1_score` 误写入 `per_class_recall` 字段，在自研管线中予以显式分离修正；

  2. 在跨平台与 GPU 实测中排查并修复 4 处真实工程问题：（a）Windows 下替换 `train.py` 的 Unix 专属 `resource` 模块并将 `DermaDataset` 提升为顶层可序列化类；（b）解决 A40 驱动（CUDA 12.4）与 PyTorch 轮子版本冲突，锁定 `torch==2.6.0+cu124`；（c）针对 `mlp_s1` 超差直接运行官方 `baselines.py` 留存同机对照证据；（d）定位并关闭 A40 默认 TF32，将推理批大小差异由 `5.69e-5` 降至 `5.66e-7`；

  3. 对首稿报告进行逐表程序化与目视复审，核准了 `§1.2` Widened MLP 精确参数量（`1,473,031`）与 `§4.2` ViT 种子 0 `AUC (mel)` 实测值（`0.8873`），补齐 `§4.3` 7 类召回数值表，并重绘消除了 `ablation1_data_curve.png` 与 `ablation3_mask_probe.png` 的文字重叠。

## 参考文献（References）

1. Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.

2. Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10, 41.

3. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.

4. Abnar, S., & Zuidema, W. (2020). Quantifying Attention Flow in Transformers. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)*, 4190–4197.

5. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML)*, 1321–1330.

6. Dosovitskiy, A., et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *ICLR 2021*.