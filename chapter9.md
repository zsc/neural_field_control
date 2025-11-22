# 第9章 BEV Occupancy、Flow 与 World Model

## 9.1 开篇：从“看见”到“预见”的场演化

在自动驾驶的经典感知栈中，世界是由离散的物体（Objects）组成的：车辆是边界框（Bounding Box），行人是圆柱体。这种**拉格朗日（Lagrangian）视角**试图追踪每一个个体的身份和轨迹。然而，面对复杂的城市环境——如连绵的施工围挡、异形工程车、密集的人群或被遮挡了一半的物体——“先检测，后跟踪”的范式显得捉襟见肘。一旦检测器失效（False Negative），下游的预测和规划将无从谈起。

本章将引领读者进入**欧拉（Eulerian）视角**。我们不再执着于问“那是什么物体？”，而是问“这块空间未来会被占据吗？”以及“这块空间的物质向哪里动？”。我们将建立一个基于 **BEV (Bird's Eye View)** 的时空场模型。

这一章的核心在于**World Model（世界模型）**的概念。如果说感知是“把现在的世界映射到隐空间”，那么世界模型就是“在隐空间中推演未来的平行宇宙”。通过结合 Occupancy Grid（占据栅格）的鲁棒性和 Optical Flow（光流）的动力学特性，我们将构建一个能够不仅能“看见”当前，更能基于物理常识“预见”未来的神经模拟器。这是迈向端到端自动驾驶和通用具身智能的关键一步，因为它允许智能体在不做任何危险实车动作的情况下，在“大脑”中预演千万次可能的未来。

---

## 9.2 文字论述

### 9.2.1 Occupancy Grid 预测：多时间步占据场

预测问题的本质是估计后验概率 $P(O_{t+1:t+H} \mid X_{t-k:t})$，其中 $O$ 是占据状态，$X$ 是传感器观测。在 BEV 空间下，这意味着我们需要生成一系列随时间演化的 2D 图像

#### 离散化与分类分布
最直接的建模方式是将 BEV 平面网格化（例如 $200 \times 200$ 的网格，每格 $0.5m$）。对于每个网格单元 $(i, j)$ 和未来时刻 $\tau$，网络输出一个分类分布：
$$ p_{i,j}^\tau \in \Delta^{C-1} $$
其中 $C$ 通常取 3 类：**Free (空闲)**、**Occupied (占据)**、**Unknown (未知/遮挡)**。

这种像素级预测的最大优势在于其**零样本泛化能力**。对于一个从未见过的异形障碍物（比如一辆翻倒的装满气球的卡车），物体检测器可能会失效，但 Occupancy 网络依然会根据激光雷达的回波判定该区域为“Occupied”。这为安全驾驶提供了底线保障。

#### 模糊性（Blurriness）与多模态未来
在训练多步预测模型时，初学者常会遇到“图像随时间迅速变模糊”的现象。
这并非单纯的模型能力不足，而是**不确定性（Aleatoric Uncertainty）**的体现。未来的交通场景具有多模态特性（例如前车可能直行，也可能左转）。如果我们使用 $L_2$ 或 Cross-Entropy 损失函数训练确定性模型，模型倾向于输出所有可能模态的**期望（Mean）**。
*   模态 A：车向左移动。
*   模态 B：车向右移动。
*   模型输出：车变成了一团横跨左右车道的模糊云雾。

> **Rule of Thumb 9.1 (模糊是特征而非Bug):**
> 在规划层面，一定程度的模糊是有益的，它代表了概率上的风险分布。不要盲目追求锐利的预测图像而使用 GAN 等生成对抗网络去“猜”一个单一的高频结果，除非你的规划器能够处理这种“过度自信”的幻觉。

### 9.2.2 Occupancy Flow / Velocity Field：群体流场建模

静态的 Occupancy 序列丢失了帧与帧之间的**对应关系（Correspondence）**。规划器不仅需要知道“哪里有车”，还需要知道“这辆车是那辆车移动过来的”，以便估计速度和加速度。

在此，我们引入流体力学的视角。我们将交通流视一种可压缩流体，定义一个速度矢量场（Velocity Field）或流场（Flow Field） $V(x, y, t) \in \mathbb{R}^2$。

#### 输运方程与一致性约束
理想情况下，占据概率的演化应遵循**对流扩散方程（Advection-Diffusion Equation）**的变体。忽略扩散项，纯对流（Advection）过程可描述为：
$$ \frac{\partial O}{\partial t} + \nabla \cdot (O \mathbf{v}) = 0 $$
这意味着 t+1 时刻某位置的占据概率，是由 t 时刻上游位置的概率“流”过来的。

在深度学习实现中，我们通常显式预测一个 **Backward Flow (反向流)** $\mathcal{F}_{t \leftarrow t+1}$。
$$ O_{t+1}(p) \approx \text{Sample}(O_t, p + \mathcal{F}_{t \leftarrow t+1}(p)) $$
通过这种 **Warping (扭曲)** 操作，我们强制网络学习到的占据预测与流场预测保持物理上的一致性。如果占据图显示车向前移了，那么流场必须有对应的向前矢量，否则 Loss 会急剧增加。

#### 实例流 vs. 语义流
Occupancy Flow 不仅仅是像素的移动，它隐含了实例分割的信息。空间上相邻且流场矢量一致的像素点，大概率属于同一个刚体物体。这种“自底向上”的运动聚类，使得我们无需显式做 3D Bounding Box 检测，也能理解物体的运动趋势。

### 9.2.3 隐式 Occupancy Flow：用神经隐式场编码 4D 时空

传统的 3D 卷积（Conv3D）或 ConvRNN 在处理高分辨率 4D 时空（$H \times W \times Z \times T$）时，显存消耗呈立方级增长。为了打破分辨率限制，我们可以采用**神经隐式表示（Neural Implicit Representations）**。

我们将时空场建模为一个连续函数 $f_\theta$，输入时空坐标，输出该点的属性：
$$ f_\theta(x, y, z, t) \rightarrow (\sigma, \mathbf{v}, \mathbf{c}) $$
*   $\sigma$: 占据密度 (Density)
*   $\mathbf{v}$: 瞬时速度 (Velocity)
*   $\mathbf{c}$: 语义特征 (Semantics)

#### 神经 ODE 与连续推演
利用神经常微分方程（Neural ODE），我们可以通过积速度场来推演状态：
$$ \mathbf{z}(t + \Delta t) = \mathbf{z}(t) + \int_t^{t+\Delta t} \mathbf{v}(\mathbf{z}(\tau), \tau) d\tau $$
这种方法的巨大优势在于**时间分辨率的解耦**。
*   训练时：可以使用 10Hz 的传感器数据作为监督。
*   推理时：如果高速场景下的 MPC 需要 100Hz 的碰撞检测，我们只需在 ODE 求解器中设定更细的步长，即可查询任意时刻的占据状态，而无需重新运行庞大的主干网络。

### 9.2.4 World Model 视角：用神经场预测未来世界演化

World Model 的核心在于：它不仅仅是视频预测（Video Prediction），它是**以动作为条件（Action-Conditioned）**的状态转移模型。

#### 形式化定义
定义状态 $S_t$（可以是 BEV 特征图或 Latent Vector），自车动作 $a_t$（油门、转向），观测 $O_t$。世界模型通常包含三个部分：
1.  **Encoder (感知):** $S_t = E(O_t, S_{t-1})$
2.  **Transition (动力学):** $\hat{S}_{t+1} \sim P(S_{t+1} \mid S_t, a_t)$
3.  **Decoder (观测重建):** $\hat{O}_{t+1} \sim P(O_{t+1} \mid S_{t+1})$ 或 直接解码 Cost/Affordance。

```ascii
      +---------+        +---------+
      | Previous|        |  Current|
      |  State  |        |  Action |
      |  S_{t}  |        |   a_{t} |
      +---------+        +---------+
            \                 /
             \               /
              v             v
        +-------------------------+
        |      World Model        |
        |    (Transition P)       | <--- Latent Dynamics
        +-------------------------+      (Transformer/RNN)
                    |
                    v
      +-----------------------------+
      | Predicted Next State S_{t+1}|
      +-----------------------------+
       /            |            \
      v             v             v
+-----------+ +-----------+ +-----------+
| Occupancy | |   Flow    | |   Cost    | <--- Decoders
|   Head    | |   Head    | |   Head    |
+-----------+ +-----------+ +-----------+
```

#### 幻想交互 (Dreaming Interactions)
与传统的轨迹预测不同，World Model 允许自车动作 $a_t$ 改变环境状态。虽然在短期内，自车动作不太可能改变其他车辆的物理位置，但在长期（>3秒），自车的减速可能诱发后车的变道，自车的激进变道可能迫使旁车避让。
优秀的 World Model 能够捕捉这种**博弈与交互**，这通常通过在 Latent Space 中使用 Transformer 或 GNN 建模 Agent 之间的注意力来实现。

### 9.2.5 用 World Model 做规划：Sampling / CEM / Value Iteration

一旦拥有了可微分或可快速推演的 World Model，规划问题就变成了在模型中寻找最优动作序列 $a_{0:H}$ 的优化问题。

#### 1. 交叉熵方法 (CEM) - 基于采样的优化
这是目前最流行的方法，因为它不需要模型完全可微，且不易陷入局部极小值。
*   **Step 1:** 初始化动作分布（如高斯分布 $\mathcal{N}(\mu, \Sigma)$）。
*   **Step 2:** 从分布中采样 $N$ 条动作列。
*   **Step 3:** 将动作序列输入 World Model 进行“幻想”，得到未来的 Occupancy/Cost 场。
*   **Step 4:** 评估每条序列的累积代价（碰撞概率 + 舒适度 + 进度）。
*   **Step 5:** 选取代价最低的 Top-K 条序列（Elites），重新拟合高斯分布的参数 $\mu, \Sigma$。
*   **Step 6:** 重复迭代直至收敛。

#### 2. 梯度下降 (Gradient Descent)
如果 World Model 是完全可微的（包括从 Occupancy 到 Collision Loss 的计算），我们可以直接对动作 $a$ 求梯度：
$$ a \leftarrow a - \eta \nabla_a \sum_{t=1}^H J(\text{Model}(S_t, a_t)) $$
这种方法收敛快，但对初始化敏感，容易陷入局部最优（例如陷入两条车道中间）。通常结合 CEM 使用：先用 CEM 找粗解，再用梯度精修。

### 9.2.6 Occupancy / Flow 场与 Cost / Q-field 的联合学习

在一个高效的系统中，我们不应该只预测物理量（占据），还应该预测经济量（价值）。

*   **联合学习架构**: Encoder 共享，Decoder 分出多个头。
*   **互补性**:
    *   **Occupancy $\to$ Value**: 占据预测教会了 Value 网络哪里是硬约束（绝对不能去的地方，Value极低）。
    *   **Value $\to$ Flow**: 价值场的梯度方向往往暗示了合理的交通流向（车流总是向着价值高的地方流动）。

这种联合训练使得 Latent Space 能够同时编码几何结构和任务语义。在推理时，我们甚至可以不需要显式解码出 Occupancy Image，直接在 Latent Feature 上进行规划，这就是所谓的 **Latent Planning**。

### 9.2.7 大规模城市级 World Model

随着数据量的爆发，自动驾驶领域正在经历类似 NLP 领域的 Scaling Law。大规模 World Model（如基于 Video Generation 或 Token-based 的模型）正在兴起。

#### 离散化 Token 与 Autoregressive Modeling
为了处理长尾场景，现代方法借鉴了 VQ-VAE 的思路，将 BEV 特征图量化为离散的 **Codebook Indices (Tokens)**。
于是，驾驶场景的演化变成了 Token 序列的预测问题，可以使用类似 GPT 的 Transformer 架构进行训练：
$$ P(S_{t+1} \mid S_{t}) \approx P(Tokens_{t+1} \mid Tokens_{t}) $$

这类模型的强大之处在于，它们在大规模数据上训练后，能够涌现出对物理常识的理解。比如，看到路边有球滚出来，模型预测的 Occupancy Flow 可能会自动显示出车辆减速的趋势，即使没有显式的规则约束。

---

## 9.3 本章小结

本章构建了基于场的动态预测与规划系统的完整图景：

1.  **状态重构**：从稀疏的物体列表转向了稠密的 **BEV Occupancy**，解决了开放世界中的一般障碍物表示问题。
2.  **动力学注入**：通过 **Flow Field** 和 **输运方程**，赋予了静态栅格时间上的连续性和物理约束，使网络学会了“物体守恒”和“运动惯性”。
3.  **决策核心**：定义了 **World Model** 为 $S_{t+1} \sim P(S \mid S, a)$，将预测和规划统一在同一个可微的仿真框架内。
4.  **优化求解**：展示了如何利用 **CEM** 等采样方法或梯度方法，在这个神经模拟器中搜索出安全、高效的驾驶策略。

关键概念回顾：
*   **Eulerian View**: 关注空间位置状态的变化，而非物体个体的移动。
*   **Scene Flow / Warping**: 连接前后帧的物理桥梁。
*   **Action-Conditioned Prediction**: 区分“看视频”与“做决策”的关键。

---

## 9.4 常见陷阱与错误 (Gotchas)

### 1. 消失的车辆 (The Vanishing Vehicle Problem)
*   **现象**: 在预测未来几秒的 Occupancy 时，移动的车辆逐渐变淡，最后完全消失，仿佛蒸发了一样。
*   **原因**:
    *   循环网络（RNN）中的梯度消失。
    *   Warping 操作中的双线性插值导致高频信息（锐利的边缘）不断被平滑，多次迭代后变成背景噪声。
    *   损失函数中背景（Free space）权重过大，网络倾向于预测“空地”以最小化整体 Loss。
*   **调试技**:
    *   使用 **Instance Balance Loss** 或 **OHEM (Online Hard Example Mining)**，增加前景物体的权重。
    *   在 Latent Space 进行长时序推演，只在最后一步解码为 Image，而不是在 Image Space 循环 Warp。
    *   引入 **Skip Connections** 传递静态背景信息。

### 2. 鬼影与拖尾 (Ghosting and Smearing)
*   **现象**: 预测的车辆后面拖着长长的尾巴，或者原来的位置没有被清空。
*   **原因**: Flow 预测不准确，未能将上一帧的像素完全搬运走；或者 Recurrent 单元这记住了过多的历史惯性。
*   **调试技巧**:
    *   可视化 Flow Field，检查是否在物体边缘有清晰的运动边界。
    *   施加 **Cycle Consistency Loss**（前向流和后向流应互逆）。

### 3. 规划器陷入“冻结机器人” (The Freezing Robot Problem)
*   **现象**: World Model 预测未来不确定性很大（模糊一团），规划器发现无论往哪走都会碰到概率不为 0 的障碍，于是定原地停车。
*   **原因**: 模型混淆了“认知不确定性”（数据不足，我不知道那是不是墙）和“偶然不确定性”（那是行人，但他可能走也可能停）。
*   **调试技巧**:
    *   区分并显式建模认知不确定性（Epistemic Uncertainty）。
    *   在规划 Cost 中引入风险容忍度，或者使用 **Conditional Prediction**（假设行人让路的情况下，我该怎么走）。

### 4. 训练与推理的分布偏移 (Exposure Bias)
*   **现象**: 单步预测指标（IoU）很高，但在闭环测试中，一旦有一点误差，误差会迅速累积，导致模型崩溃。
*   **原因**: 训练时总是用 Ground Truth 的上一帧来预测下一帧（Teacher Forcing），而推理时只能用自己预测的上一帧作为输入。
*   **调试技巧**:
    *   在训练中引入 **Scheduled Sampling**，逐渐让模型使用自己的预测作为输入。
    *   加入一定量的噪声扰动训练，提高模型的鲁棒性。
