# 第5章 神经 Cost Map 与值函数场

## 5.1 开篇：决策几何学

在前面的章节中，我们解决了“感知”的问题——如何用神经隐式表示来描述环境的占据（Occupancy）和流（Flow）。然而，感知只是手段，决策才是目的。如果说占据场构建了物理世界的**硬约束**（Hard Constraints），那么本章要构建的是决策空间的**软几何**（Soft Geometry）。

在传统的自动驾驶栈中，规划（Planning）往往被视为一个纯粹的优化问题，在离散的栅格或采样点上进行搜索。而在“神经空间场”的范式下，我们将规划问题重构为一个在**高维流形（Manifold）上的能量最小化过程**。

本章的核心目标是建立两层映射：
1.  **Cost Map (价场)**：定义状态空间中每一点的瞬时“痛苦程度”。
2.  **Value Function Field (值函数场)**：定义状态空间中每一点的长期“势能”。

我们将看到，通过将 Bellman 方程场化，我们可以获得一个光滑的、可微的引导场，使得车辆像水流一样自然地流向目的地，同时“柔顺”地避开障碍。

---

## 5.2 Cost Map 的形式化：从标量代价到场

### 5.2.1 广义状态空间上的代价定义
在神经场视角下，Cost Map 不再局限于 2D 图像平面的像素值。我们定义一个广义的代价函数 $C(s, \theta)$，其中 $s \in \mathcal{S}$ 是状态，$\theta$ 是环境参数（如周边车辆状态）。

$$ C: \mathbb{R}^{d_s} \times \mathbb{R}^{d_{env}} \rightarrow \mathbb{R}^+ $$

一个完备的自动驾驶 Cost 场通常包含以下分量：

1.  **几何占据代价 ($C_{geo}$)**：
    这是最基础的层。对于神经场，我们倾向于使用 **Signed Distance Function (SDF)** 而非二值占据。
    $$ C_{geo}(s) = \text{ReLU}(\epsilon - \text{SDF}(s))^\alpha $$
    这里 $\epsilon$ 是安全余量，$\alpha$ 控制惩罚的陡峭程度。SDF 的优势在于它在障碍物外部提供了非零的梯度 $\nabla C$，指引优化器推离障碍。

2.  **动力学可行性代价 ($C_{kin}$)**：
    定义在状态的导数上，如曲率 $\kappa$ 或加速度 $a$。在场论中，这表现为对轨迹光滑度的各向异性约束。
    $$ C_{kin}(s, \dot{s}) = w_v (v - v_{limit})^2 + w_a ||a||^2 + w_j ||\dot{a}||^2 $$

3.  **语义与规则代价 ($C_{rule}$)**：
    这是一个离散规则的连续化过程。例如，“不可压实线”可以建模为一个沿车道线分布的高斯势垒（Gaussian Barrier）。

### 5.2.2 势场的可视化：山峰与山谷
为了直观理解，我们可以将 Cost Map 想象成地形图：
*   **障碍物**是高耸的“山峰”。
*   **车道中心**是平坦的“峡谷”。
*   **目标点**虽然在 Cost Map 上不一定是最低点（那 Value Map 的事），但通常是低代价区域。

```text
      ^ Cost Magnitude
      |           
      |      /---\  (Obstacle Peak)
      |     /     \
      |    /       \         /---\ (Other Car)
      |___/         \_______/     \____
          \         /       
           \_______/ (Lane Center Valley)
      
      ------------------------------------> Spatial Coordinate x
```

### 5.2.3 为什么需要神经化？
传统 Cost Map 是离散栅格，存在两个问题：
1.  **精度受限**：受限于分辨率，无法精确表达“离墙 1.2cm”这种细微差别。
2.  **不可微**：无法直接对轨迹参数求导。

**神经 Cost 场 (Neural Cost Field)** 使用 MLP 或 CNN 解码器拟合上述函数，实现了**无限分辨率**和**全域可微**。这意味着我们可以直接计算 $\nabla_s C(s)$，让梯度下降算法自动调整轨迹位置。

---

## 5.3 值函数 $V(s)$ 与动作值 $Q(s,a)$ 作为势场

Cost Map 只是描述了“当下”的代价。如果只看 Cost Map 规划，车辆可能会为了避开眼前的小坑而掉进前方的悬崖。我们需要引入时间维度，这就是**值函数场**。

### 5.3.1 从 Bellman 到 Hamilton-Jacobi-Bellman (HJB)
在强化学习（RL）中，值函数 $V(s)$ 定义为从状态 $s$ 出发的期望累积代价（或负回报）。在连续时间、连续空间的极限下，Bellman 方程转化为偏微分方程 —— HJB 方程：

$$ 0 = \min_{u \in \mathcal{U}} \left[ C(s, u) + \nabla V(s) \cdot f(s, u) \right] $$

其中 $f(s, u) = \dot{s}$ 是系统动力学。

**物理意义**：
$V(s)$ 构成了一个**全局导航势场（Global Navigation Potential）**。
*   在 Cost Map 上，障碍物周围是高地。
*   在 Value Field 上，整个空间像一个大漏斗，漏斗的最低点是目的地。
*   任何位置的负梯度 $-\nabla V(s)$ 指示了通向目标的最优方向（Optimal Transport Direction）。

### 5.3.2 Q 场：向量化的势能
$V(s)$ 压缩了动作信息，而 $Q(s, a)$ 保留了动作维度。
在自动驾驶中，我们可以将 Q 场理解为一个定义在 $SE(2) \times \mathbb{R}^2$（位置+朝向+速度+转角）上的超曲面。

*   **可行驶性 (Affordance)**：如果某处的 $V(s)$ 极高（或 $Q$ 极低），意味着该区域是“不可行区域”（死胡同或必撞区）。
*   **流场对齐**：最优策略 $\pi^*(s)$ 实际上就是 Q 场山脊线（Ridge）或 V 场流线的切向量。

### 5.3.3 神经值函数场的特性
训练一个网络 $V_\theta(s)$ 来逼近真实值函数，会产生一种平滑效应（Smoothing Effect）。
*   它会自动填平局部极小值（Local Minima）。
*   它具有**长程感知能力**。即使当前位置 $s_t$ 无障碍，如果 100 米外堵死了，神经场在 $s_t$ 处的 $V$ 值也会升高，从而在远端就开始换道。

---

## 5.4 在 Cost / Value 场上规划：搜索、MPC 与梯度走坡

有了场，如何生成轨迹？我们不再需要复杂的启发式规则，规划变成了在场上的“行”。

### 5.4.1 梯度优化 (Optimization-based Planning)
这是神经场最强大的应用场景。假设轨迹由参数 $\xi$ 控制（如 B-样条控制点），我们可以直接定义 Loss：

$$ \mathcal{L}(\xi) = \sum_{t} \left( \underbrace{C_{neural}(s_t)}_{Cost场} + \underbrace{V_{neural}(s_T)}_{Value场作为终端势能} \right) + \lambda ||\text{smoothness}|| $$

通过反向传播计算 $\nabla_\xi \mathcal{L}$，我们可以像训练网络一样“训练”一条轨迹。
*   **优点**：速度极快，利用 GPU 并行计算，天然平滑。
*   **缺点**：只能找到局部最优。

### 5.4.2 采样与模型预测控制 (MPC)
对于非凸场（Non-convex Field），我们需要结合随机采样。
**MPPI (Model Predictive Path Integral)** 是神经场的绝配：
1.  在场中并行撒出 $K=1000$ 条轨迹。
2.  利用 $V_\theta(s)$ 快速评估每条轨迹的末端代价（无需 rollout 到终点，V场提供了 infinite-horizon 的估计）。
3.  根据能量分布加权均，更新均值。

### 5.4.3 混合架构：图搜索引导 + 场优化
**Rule of Thumb**：不要试图用梯度下降解决迷宫问题。
最鲁棒的系统通常是分层的：
1.  **粗粒度拓扑搜索**：在低分辨率栅格上运行 A* 或 Hybrid A*，基于 $C_{geo}$ 找到大致的“通道”（Homotopy class）。
2.  **精细场优化**：将 A* 的结果作为初始猜测（Initial Guess），在神经 Cost/Value 场上进行梯度平滑，将折线拉直成符合动力学的曲线。

---

## 5.5 分布式价值：风险敏感、CVaR 与 Tail Events

普通的 $V(s)$ 输出的是期望值 $\mathbb{E}[\sum C]$。但在自动驾驶中，平均安全是没有意义的，我们需要**最坏情况下的安全**。

### 5.5.1 不确定性的场表示
神经场不仅输出标量值，还可以输出分布参数。
$$ Q_\theta(s, a) \rightarrow (\mu(s,a), \sigma^2(s,a)) $$
或者输出分位数（Quantiles）：$Z_\tau(s,a)$ 表示累积代价分布的第 $\tau$ 分位点。

### 5.5.2 风敏感规划
在狭窄的街道上，两车交会。
*   **期望视角**：对面车大概率会让，期望代价低 $\rightarrow$ 激进通过。
*   **CVaR (Conditional Value at Risk) 视角**：有 5% 的概率对面是醉驾，这 5% 的代价是毁灭性的 $\rightarrow$ CVaR 值极高 $\rightarrow$ 减速避让。

在优化目标中引入方差惩罚：
$$ \min_\tau \mathbb{E}[V(\tau)] + \beta \cdot \sqrt{\text{Var}[V(\tau)]} $$
这迫使规划器不仅寻找低代价区域，还要寻找**低不确定性（Low Epistemic Uncertainty）**区域——即“我知道这里很安全”的地方，避开盲区。

---

## 5.6 多模态与多任务：一张场里容纳多种驾驶风格

人类司机的行为是多模态的（Multimodal）。一个训练良好的神经场不应只学习“平均行为”。

### 5.6.1 隐变量条件场 (Latent Conditioned Fields)
我们可以向网络注入一个隐变量 $z$ 或风格向量 $c$：
$$ C(s, c) \quad \text{where } c \in \{\text{aggressive}, \text{conservative}, \text{emergency}\} $$
*   当 $c = \text{aggressive}$ 时，Cost 场中的车距惩罚项 $w_{dist}$ 变小，超车收益变大。
*   当 $c = \text{conservative}$ 时，Cost 场中的安全边界“膨胀”，虚拟障碍物变大。

这使得同一套网络权重可以服务于不同的下游任务（如高速巡航 vs 拥堵跟车）。

### 5.6.2 能量基模型 (EBM) 与多解性
在复杂路口，既可以左转也可以直行。如果是单峰回归，网络可能会输出中间值（撞向交通岛）。
EBM 视角下，Cost Map 应该在左转轨迹和直行轨迹上都有“深谷”，而在中间有“高墙”。
$$ p(s) \propto \exp(-E(s)) $$
在规划时，我们需要多初值优化（Multi-start Optimization），分别落入不同的局部极小值，然后由上层逻辑选择最终意图。

---

## 5.7 神经 Cost / Value 场与 End-to-End Policy 的关系

最后，我们讨论神经场与当前火热的“端到端策略网络”（End-to-End Policy）的哲学差异与合。

### 5.7.1 隐式规划 vs. 显式策略
*   **Explicit Policy ($\pi(s)$)**: 输入状态，直接输出动作。这是一种“肌肉记忆”，反应快，但遇到未见场景（Out-of-Distribution）容易失效，且难以解释。
*   **Implicit Planning (via Fields)**: 学习环境的几何 ($C$) 和 评价标准 ($V$)，在线求解 $\arg\min$。这是一种“理性思考”，泛化性更强（比如路障换了个形状，只要 SDF 变了，规划自然会变）。

### 5.7.2 联合架构：Actor-Critic 的空间版
最先进的系统往往结合两者：
1.  **Value Field (Critic)**：作为“直觉”，提供全局的大致引导。
2.  **Policy Network (Actor)**：作为“提议器 (Proposer)”，快速生成一条高质量轨迹初值。
3.  **Refinement**：在 Value Field 上对 Policy 的输出进行几步梯度修整。

这种**"Policy-Initialized Optimization"** 既保证了推理速度（Policy 功劳），又保证了最终轨迹严格遵守安全约束（Field 功劳）。

---

## 5.8 本章小结

1.  **场是连续的**：神经 Cost Map 将离散的障碍栅格转化为连续可微的流形，使得基于梯度的轨迹优化成为可能。
2.  **V 是 C 的积分**：Value Function Field 是 Cost Field 在时空上的累积，它填平了局部极小值，将远处的未来风险映射到当前状态的势能上。
3.  **规划即滑行**：在完美的 Value 场中，规划仅仅是沿着梯度下滑。在现实中，我们结合采样（MPC）和梯度优化来处理非凸性。
4.  **风险即方差**：通过建模 Value 的分布，我们可以量化“恐惧”，实现风险敏感的防御性驾驶。

---

## 5.9 常见陷阱与错误 (Gotchas)

### 1. 归一化与梯度的消失 (Normalization & Vanishing Gradients)
*   **现象**：Cost 值域跨度太大（如 [0, 10000]），导致梯度在低代价区域（自由空间）极小，优化器在空地上“动弹不得”。
*   **技巧**：使用对数空间 $\log(C(s) + 1)$ 进行训练和推理；或者使用 Layer Normalization 确保 Cost 场在整个空间内都有“坡度”。

### 2. 边界效应 (Boundary Effects)
*   **现象**：车辆倾向于跑到地图边缘，因为那是神经场“未定义”的区域，可能 Cost 为 0。
*   **技巧**：在训练数据中对边界外进行 Data Augmentation（设为高代价值）；或者在推理时强制加上几何边界约束（Geo-fencing）。

### 3. 死胡同与局部极小值 (Cul-de-sacs)
*   **现象**：仅依赖 Cost Map 的梯度优化，车辆会冲进死胡同然后停住（因为后退的 Cost 更高）。
*   **技巧**：这是必须引入 Value Function 或 Global Planner 的根本原因。单纯的局部 Cost 场无法解决“陷阱”问题。不要试图通过调节 Cost 权重来解决拓扑问题。

### 4. 相互冲突的目标 (Conflicting Objectives)
*   **现象**：$C_{smooth}$ 和 $C_{track}$ 权重打架。车要么切弯太狠（为了平滑），要么画龙（为了贴线）。
*   **技巧**：使用 **Lagrangian Multipliers** 方法，将硬约束（如车道保持）作为约束项，而不是简单的加权求和。或者使用课程学习（Curriculum Learning），先学走（避障），再学跑（平滑）。
