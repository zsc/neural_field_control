# 第4章 神经隐式场与空间表示学习

## 4.1 Neural Implicit Representations 概览

### 4.1.1 范式转移：从离散体素到连续函数

在计算机科学的传统中，表达一个三维物体或场景通常依赖于**离散化**的数据结构：点云（Point Clouds）是空间的采样集合，体素（Voxels）是空间的离散量化，网格（Meshes）是表面的多边形逼近。这些表示方法都有一个共同的瓶颈：**精度与内存的权衡**。要将分辨率提高一倍，体素网格的内存消耗通常要增加八倍（$O(N^3)$）。

**神经隐式表示（Neural Implicit Representations, NIR）**，或称为坐标网络（Coordinate-based Networks），提出了一种全新的范式：**将场景视为个连续函数，而神经网络就是这个函数的通用逼近器。**

我们不再存储数据，而是存储产生数据的“规则”。定义一个映射函数 $f_\theta : \mathbb{R}^m \to \mathbb{R}^n$，其中 $\theta$ 是网络参数：

$$
\text{Val} = f_\theta(\mathbf{x})
$$

这里 $\mathbf{x}$ 是时空坐标（如 $(x, y, z, t)$），$\text{Val}$ 是该位置的属性（如占据概率、SDF值、颜色、语义特征）。这种表示方法具有**无限分辨率（Infinite Resolution）**的数学性质——我们可以以任意精度的浮点数查询网络，网络总会返回一个平滑插值后的结果。

### 4.1.2 谱偏差与高频细节的捕捉

早期的实验发现，直接将坐标 $(x, y, z)$ 输入标准的多层感知机（MLP），网络倾向于学习低频平滑的信号，而无法捕捉图像中的纹理或场景中的尖锐边缘。这种现象被称为**谱偏差（Spectral Bias）**。

从神经正切核（Neural Tangent Kernel, NTK）理论来看，标准 ReLU 网络的特征值随频率衰减极快，导致高频分量的收敛速度极慢。为了解决这个问题，现代神经场引入了两种关键技术：

1.  **位置编码（Positional Encoding / Fourier Features）**：
    受 Transformer 和傅里叶光学的启发，我们在将坐标输入网络前，先将其映射到高维的正弦/余弦空间：
    $$ \gamma(v) = [\dots, \cos(2^k \pi v), \sin(2^k \pi v), \dots] $$
    这种映射调整了 NTK 的频谱，使得网络能够“看见”并学习高频细节。这解释了为何 NeRF 能够合成照片级清晰度的图像。

2.  **周期激活函数（SIREN）**：
    另一种方法是直接改变激活函数。SIREN（Sinusoidal Representation Networks）使用 $\sin(\omega_0 x)$ 代替 ReLU。由于正弦导数仍是正弦，SIREN 能够很好地拟合信号的一阶甚至二阶导数（如拉普拉斯算子），这对于求解物理偏微分方程（PDE）约束的场至关重要。

---

## 4.2 Occupancy / SDF / NeRF：几何与外场

在自动驾驶中，我们关注的核心不是“好看”，而是“几何及其可穿越性”。

### 4.2.1 占据场：概率的二值边界

占据场（Occupancy Fields）将空间分类为“占用”与“空闲”。
$$ f_\text{occ}(\mathbf{x}) \in [0, 1] $$
通常使用 Sigmoid 激活函数输出概率。其等值面 $S = \{ \mathbf{x} \mid f_\text{occ}(\mathbf{x}) = \tau \}$ 定义了物体表面。
*   **优点**：鲁棒性强，易于从 LiDAR 点云生成的二值标签中学习（使用交叉熵损失）。
*   **缺点**：**梯度信息贫乏**。在自由空间中，占据概率几乎处处为 0，导致梯度 $\nabla f \approx 0$。这意味着如果轨迹规划器试图将车辆推出障碍物，它无法直接从占据场中获得“移动方向”的指导，必须依赖额外的距离变换。

### 4.2.2 符号距离场 (SDF)：导航的黄金标准

符号距离场（Signed Distance Function）是路径规划最理想的表示。它不仅告诉我们“是否碰撞”，告诉我们“距离碰撞还有多远”以及“怎么走能最快脱离碰撞”。

$$ f_\text{sdf}(\mathbf{x}) = s, \quad s \in \mathbb{R} $$

SDF 具有极其优美的数学性质，即满足 **Eikonal 方程**：
$$ \|\nabla_\mathbf{x} f_\text{sdf}(\mathbf{x})\| = 1 $$
这意味着 SDF 的梯度就是指向最近表面的单位法向量。对于规划算法中的碰撞代价项 $L_\text{col}$，我们可以直接利用链式法则：
$$ \frac{\partial L_\text{col}}{\partial \mathbf{x}} = \frac{\partial L_\text{col}}{\partial s} \cdot \underbrace{\nabla_\mathbf{x} s}_{\text{方向}} $$
这为基于梯度的轨迹优化（Gradient-based Trajectory Optimization）提供了无缝支持。

### 4.2.3 神经辐射场 (NeRF)：自监督的桥梁

虽然 NeRF 原本用于图形渲染，但在自动驾驶中，它扮演了**可微传感器模拟器**的角色。
$$ f_\text{nerf}(\mathbf{x}, \mathbf{d}) \to (\mathbf{c}, \sigma) $$
其中 $\sigma$ 是体密度（与占据概率正相关），$\mathbf{d}$ 是角。通过体渲染（Volumetric Rendering）积分，我们可以从场中合成图像或深度图。
这种机制允许我们使用原始 RGB 图像作为监督信号来反向优化几何结构（$\sigma$），从而在缺乏 3D 激光雷达标注的情况下学习场景几何。

---

## 4.3 BEV 表示：多传感器对齐到统一平面

在自动驾驶的实际落地中，完全的 3D 神经场（Voxels）计算成本过高，且在垂直方向（Z轴）上的信息往往是冗余的（车辆主要在地面行驶）。因此，**鸟瞰图（Bird's Eye View, BEV）** 成为了行业事实标准。BEV 本质上是一个被“压扁”的神经场，或者是定义在 2D 流形上的特征场。

### 4.3.1 从透视图 (PV) 到鸟瞰图 (BEV) 的变换

构建 BEV 场的关键在于将多路相机（Perspective View）的特征精确地“升维”并散射到 BEV 平面上。主流方法分为两类：

1.  **几何投影派 (LSS - Lift, Splat, Shoot)**：
    *   **Lift**: 为图像的每个像素测一个离散的深度分布 $\alpha_d$。
    *   **Splat**: 结合相机内参和外参，将像素特征根据深度分布“发射”到 3D 空间，形成视锥点云（Frustum Point Cloud）。
    *   **Shoot**: 将这些特征点在 Z 轴方向池化（Pooling）并投影到 BEV 网格上。
    *   *特点*：显式利用了几何先验，对标定误差敏感，但在深度估计准确时效果极佳。

2.  **隐式查询派 (Transformer / Query-based)**：
    *   预定义一组 BEV 空间的 Grid Queries（可学习参数）。
    *   利用相机参数构建 Cross-Attention 机制，让每个 BEV Query 主动去图像特征图中“索引”对应区域的特征。
    *   *特点*：数据驱动，容忍度高，能够隐式地学习几何对应关系。

### 4.3.2 连续的 BEV 特征场

经过 View Transformation 后，我们得到了一个 BEV 特征图 $F \in \mathbb{R}^{H \times W \times C}$。虽然它在计算机内存中是离散的张量，但在逻辑上，我们应将其视一个连续场的采样：
$$ \Phi(x, y) = \text{Interp}(F, x, y) $$
在这个高维特征场上，我们可以挂载多个轻量级的解码头（Heads）：
*   **Map Head**: 解码道路结构、车道线。
*   **Detection Head**: 解码物体中心热力图（Heatmap）。
*   **Motion Head**: 解码像素级的运动矢量。

这种“One Backbone, Multiple Heads”的紧凑设计是现代端到端自动驾驶系统的基石。

---

## 4.4 时空神经场：4D Occupancy & Flow 的建模方式

世界不仅是三维的，更是随时间流动的。4D 神经场旨在解决**一致性（Consistency）**问题：如何保证上一帧检测到的车，在下一帧不仅还在，而且移动符合物理规律？

### 4.4.1 4D 占据场与隐式流动

我们将时间 $t$ 引入神经场：$f(\mathbf{x}, t)$。为了捕捉动态，通常引入**场景流（Scene Flow）**的概念。
神经流场 $v(\mathbf{x}, t)$ 描述了空间点瞬时的速度矢量。基于流体力学的**平流方程（Advection Equation）**，我们可以建立跨时间的约束：

$$ f_\text{occ}(\mathbf{x} + v(\mathbf{x}, t)\Delta t, t+\Delta t) \approx f_\text{occ}(\mathbf{x}, t) $$

这意味着物体在 $t$ 时刻的特征，经过流场“搬运”后，应该与 $t+1$ 时刻在该位置观测到的特征一致。

### 4.4.2 显式解耦：静态场 + 动态场

在工程实践中，直接学习一个巨大的 4D 场往往收敛困难。一种高效的策略是**时空解耦**：

1.  **静态场 (Static Field)**: $f_\text{static}(\mathbf{x})$。建模道路、建筑、树木。这部分不随时间变化（或变化极慢），仅依赖空间坐标。
2.  **动态场 (Dynamic Field)**: $f_\text{dynamic}(\mathbf{x}, t)$。建模车辆、行人。这部分通常是稀疏的。
3.  **合成 (Composition)**:
    $$ \text{Result} = \mathcal{T}(f_\text{static}, f_\text{dynamic}) $$
    通常使用 Max Pooling（占据概率取最大）或更复杂的遮挡处理逻辑进行融合。

这种解耦使得网络可以专注于学物体的运动，而不需要在每一帧都重新“记忆”背景地图。

---

## 4.5 自监督与对比学习：无标注场的学习

神经场的训练通常不依赖昂贵的人工标注（如 3D Bounding Box），而是利用传感器原始数据进行自监督。

### 4.5.1 可微渲染作为监督信号

如果我们有一个预测的 SDF 场或 Occupancy 场，我们可以通过**光线步进（Ray Marching）**算法模拟激光雷达的扫描过程：
对于一条射线 $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$，我们可以计算它与隐式表面的交点距离 $\hat{D}$。
损失函数定义为预测深度 $\hat{D}$ 与真实激光雷达点云深度 $D_\text{gt}$ 之间的差异：
$$ \mathcal{L}_\text{depth} = \| \hat{D}(\theta) - D_\text{gt} \|^2 + \lambda_\text{reg} \|\nabla f - 1\|^2 $$
由于 Ray Marching 过程是可微的，误差可以反向传播给神经网络的权重，从而修正空间的几何形状。

### 4.5.2 时空对比学习 (Spatiotemporal Contrastive Learning)

除了几何监督，特征的一致性也是强大的信号。
对于 4D 场中的一个点 $\mathbf{x}_t$，如果我们知道它的流速 $\mathbf{v}_t$，那么它在下一帧的位置 $\mathbf{x}_{t+1} = \mathbf{x}_t + \mathbf{v}_t \Delta t$ 处的特征向量 $F(\mathbf{x}_{t+1})$ 应该与 $F(\mathbf{x}_t)$ 高度相似（正样本），而与其他位置的特征不相似（负样本）。
$$ \mathcal{L}_\text{contrast} = -\log \frac{\exp(\text{sim}(F_t, \text{Warp}(F_{t+1})))}{\sum \exp(\text{sim}(F_t, F_\text{neg}))} $$
这种对比学习使得神经场能够在没有显式类别标签的情况下，学会区分“移动的物体”和“静止的背景”。

---

## 4.6 神经场 vs. 栅格 / 向量地图：优劣与折中

| 特性 | 栅格地图 (Grid / Voxel) | 向量地图 (Vector Map) | 神经场 (Neural Implicit) |
| :--- | :--- | :--- | :--- |
| **数学本质** | 离散采样 $V[i,j,k]$ | 几何图元集合 $\{P_i\}$ | 连续函数 $f(x)$ |
| **分辨率** | 固定，受限于内存 ($O(N^3)$) | 无限（由浮点精度决定） | 无限（由网络容量决定） |
| **内存效率** | 低 (包含大量冗余空气) | 极高 (仅存关键点) | 高 (仅存权重) |
| **拓扑表达** | 弱 (像素无连接关系) | 强 (显式定义连接) | 隐式 (需后处理提取) |
| **可微性** | 差 (离散跳变) | 困难 (顶点可导，结构不可导) | **完美 (天然可微)** |
| **查询代价** | $O(1)$ (查表) | 高 (几何求交) | 中 (网络前向推理) |
| **适用阶段** | 粗搜索 (A*), 占据图 | 高精地图, 规则约束 | 轨迹优化, 感知融合 |

**Rule of Thumb (工程选择建议)**：
*   如果需要**快速**进行全局路径搜索（如 A*），请将神经场“烘焙（Bake）”成低分辨率的 **Grid**。
*   如果需要进行**精细**的轨迹平滑或优化（如 MPC, Gradient Descent），请直接查询 **Neural SDF** 获取梯度。
*   如果需要与下游传统的预测/规划模块接口，请使用解码头将场转换为 **Vector** 实例

---

## 本章小结

本章建立了一个全新的空间表示观：**空间即函数**。
1.  **从离散到连续**：神经隐式表示通过 MLP + 位置编码，实现了对复杂 3D/4D 场景的高保真、连续建模，克服了体素化的分辨率限制。
2.  **场的语义**：SDF 提供了最优的几何与导航梯度；Occupancy 提供了最稳健的占据估计；NeRF 提供了自监督的桥梁。
3.  **BEV 核心地位**：作为 2.5D 的特征场，BEV 有效平衡了 3D 的几何准确性和 2D 的计算效率，是连接感知与规划的通用接口。
4.  **4D 动态**：通过流场（Flow）和特征对齐，神经场可以自然地扩展到时空维度，实现对动态交通流的预测。

理解了如何“构建”一个场之后，接下来的挑战是如何“使用”这个场。在第5章中，我们将探讨如何在神经场上定义代价（Cost）与价值（Value），从而引导智能体做出决策。

---

## 常见陷阱与错误 (Gotchas)

1.  **SDF 的梯陷阱 (Gradient Vanishing in SDF)**:
    *   *现象*：使用 $L_1$ 或 MSE 训练 SDF 时，网络容易在物体边界收敛，但在远离物体的自由空间输出杂乱的值，导致规划时的长程梯度（Long-range Gradient）失效。
    *   *对策*：必须引入 **Eikonal Regularization** ($\||\nabla f| - 1\|^2$)，强制网络在整个空间内保持单位梯度性质，确保“远处”的梯度也能正确指向障碍物。

2.  **坐标系对齐灾难 (Coordinate System Hell)**:
    *   *现象*：BEV 特征图与 LiDAR 点云对不上，或者动态物体在多帧融合时产生“重影”。
    *   *原因*：混淆了 **Ego 坐标系**（随车移动）和 **World 坐标系**（固定）。神经场如果定义在 Ego 系，必须显式补偿车辆自身的运动（Ego-motion Compensation）。
    *   *技巧*：对于静态地图构建，使用 World 系；对于实时避障和动态物体检测，使用 Ego 系并配合流场校正。

3.  **空空间的幻觉 (Hallucination in Empty Space)**:
    *   *现象*：在传感器看不见的遮挡区或视场外，神经场生成了不存在的墙或障碍物。
    *   *原因*：神经隐式表达是全局拟合，未观测区域没有数据约束，网络会根据归纳偏置（Inductive Bias）随意填充数值。
    *   *对策*：引入“不知为不知”的机制。例如，同时学习一个**不确定性场 (Uncertainty Field)**，或者在 Loss 中对未观测区域施加“倾向于为空”的先验约束。

4.  **推理延迟 (Inference Latency)**:
    *   *现象*：模型效果很好，但查询一次 SDF 需要跑一次庞大的 Transformer Backbone，导致无法用于实时 MPC（需要查询成千上万次）。
    *   *对策*：**特征缓存 (Feature Caching)**。感知模型每 100ms 运行一次生成 BEV 特征图；规划模块在接下来的 100ms 内，只使用轻量级的 MLP 头（Head）在缓存的特征图上进行双线性插值查询，而不是重新运行整个骨干网络。
