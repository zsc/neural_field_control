# 第2章 数学基础：连续空间上的概率与场

## 2.0 引言：视角的转换

在阅读本章之前，请先暂时忘掉你脑海中关于“路点（waypoints）”、“样条曲线（splines）”或“边界框（bounding boxes）”的离散概念。

在经典自动驾驶算法栈中，我们习惯于**拉格朗日视角（Lagrangian perspective）**：我们要追踪的是一个个独立的实体（自车、他车、行人）。我们关注它们的位置 $p(t)$ 随时间的变化。这种方法直观，但在处理复杂交互、不确定性以及非结构化环境时，计算复杂度会随着实体数量呈阶乘级增长。

而在本书探讨**神经空间场**方法中，我们采用**欧拉视角（Eulerian perspective）**：我们关注的是空间本身。我们不再问“那辆车要去哪？”，而是问“空间坐标 $(x,y)$ 处的势能是多少？这里的流速矢量指向何方？”。

本章将为这种视角的转换提供数学底座。我们将看到，概率密度、向量场、偏微分方程（PDE）以及强化学习中的值函数，本质上都是描述同一物理实在的不同数学方言。掌握这些，你就能理解为什么一个神经网络可以替代传统的“感知-预测-规划”模块。

---

## 2.1 4D 时空 $(x,y,z,t)$ 与状态空间

### 2.1.1 构型空间与相空间
一切讨论始于定义域。
*   **工作空间 (Workspace, $\mathcal{W}$)**: 机器人或车辆实际操作的物理空间，通常是 $\mathbb{R}^2$ 或 $\mathbb{R}^3$。
*   **构型空间 (Configuration Space, $\mathcal{C}$-space)**: 描述系统几何姿态所需的最小参数集。对于平面上的车辆，通常是 $q = (x, y, \theta) \in SE(2)$。
*   **状态空间 (State Space, $\mathcal{X}$)**: 包含系统动力学演化所需的全部变量。除了位置，还包括速度、角速度等。$s = (x, y, \theta, v, \omega)$。亦称为**相空间 (Phase Space)**。

在神经场方法中，我们通常直接对 $\mathcal{X}$ 或 $\mathcal{W} \times \text{Time}$ 进行建模。

### 2.1.2 时空流形 (Spacetime Manifold)
我们将时间 $t$ 视为与空间坐标同等地位的一个维度，构成 4D 时空流形 $\mathcal{M} = \mathbb{R}^3 \times \mathbb{R}^+$。
在这种表示下，车辆的运动不再是“随时间变化的点”，而是 4D 时空中的一条**世界线 (World Line)** 或一根**管道 (World Tube)**。

$$
\text{Trajectory} \quad \xi : t \to \mathbf{x}(t) \quad \Longrightarrow \quad \text{Manifold} \quad \mathcal{S} = \{ (\mathbf{x}, t) \mid \mathbf{x} = \xi(t) \}
$$

```ascii
      t (Time)
      ^
      |      /  Interaction Point
      |     /  (碰撞意味着两条世界线在4D空间相)
      |    X
      |   / \   Vehicle B (World Line)
      |  /   \
      | /     \ Vehicle A (World Line)
      |/
      +-----------------> Space (x, y)
```

> **Rule of Thumb (时空建模法则)**:
> 在设计网络架构时，你需要做一个关键决定：
> 1.  **Explicit Time**: 将 $t$ 作为一个坐标通道输入 MLP，即 $f(x,y,t)$。这适合生成整个时空的一致性描述（如 NeRF）。
> 2.  **Implicit Time (Sequential)**: 使用 RNN/Transformer 处理序列，即 $h_{t+1} = f(h_t, x)$。这适合在线推断和因果推理。
> 全局规划倾向于前者，实时控制倾向于后者。

---

## 2.2 密度函数、占据概率与测度

如何用场来描述物体？最基础的场是标量场，描述“存在性”。

### 2.2.1 概率密度函数 (PDF) 与 测度
在数学上，一个离散物体的位置可以用狄拉克 $\delta$ 函数表示。如果有 $N$ 辆车，位置为 $\mathbf{x}_i$，则空间的密度场为：
$$ \rho(\mathbf{x}) = \sum_{i=1}^N \delta(\mathbf{x} - \mathbf{x}_i) $$
这被称为**经验测度 (Empirical Measure)**。
然而，$\delta$ 函数对神经网络不友好（梯度处处为0或无穷大）。神经场训练的过程，本质上是学习一个参数化的连续函数 $f_\theta(\mathbf{x})$ 来逼近这个奇异分布的平滑版本（mollification）。

### 2.2.2 占据函数 (Occupancy)
占据栅格地图（Occupancy Grid Map）是概率密度的工程近似。我们将空间离散化，定义函数 $O: \mathbb{R}^3 \to [0, 1]$。
$$ O(\mathbf{x}) = P(\text{location } \mathbf{x} \text{ is occupied}) $$
在神经隐式表示中，我们通常使用 Sigmoid 函数将无界逻辑值映射到概率：
$$ O(\mathbf{x}) = \sigma( \text{MLP}(\mathbf{x}) ) = \frac{1}{1 + e^{-\text{MLP}(\mathbf{x})}} $$

### 2.2.3 距离场 (SDF)
除了占据概率，另一种重要的标量场是符号距离场 (Signed Distance Function, SDF)。
$$ \text{SDF}(\mathbf{x}) = \min_{\mathbf{y} \in \partial \mathcal{O}} \| \mathbf{x} - \mathbf{y} \| \times \text{sign}(\mathbf{x}) $$
其中 $\partial \mathcal{O}$ 是物体边界。
*   $\text{SDF} < 0$: 物体内部
*   $\text{SDF} = 0$: 物体表面
*   $\text{SDF} > 0$: 自由空间

**优势**: SDF 的梯度 $\nabla \text{SDF}(\mathbf{x})$ 直接给出了推离障碍物的方向和距离，这对碰撞避免（Collision Avoidance）至关重要。

---

## 2.3 向量场、势场与梯度流

如果有标量场描述“环境”，那么向量场就描述“行为”。

### 2.3.1 向量场 (Vector Field)
向量场是一个映射 $V: \mathbb{R}^n \to \mathbb{R}^n$，给空间中每一点赋予一个速度或力矢量。
$$ \dot{\mathbf{x}} = V(\mathbf{x}) $$
这定义了一个一阶动力系统。在自动驾驶中，如果我们在地图上学会了一个完美的向量场，车辆只需关闭规划器，令 $u = V(x)$ 即可导航。

### 2.3.2 势场 (Potential Field) 与 梯度流
一类特殊的向量场是由标量势函数 $\phi(\mathbf{x})$ 的梯度生成的：
$$ V(\mathbf{x}) = - \nabla \phi(\mathbf{x}) $$
样的场称为**保守场 (Conservative Field)** 或无旋场。
*   $\phi(\mathbf{x})$: 代表“代价”或“能量”。障碍物是山峰，目标点是山谷。
*   $-\nabla \phi$: 代表最快下降方向。

### 2.3.3 亥姆霍兹分解 (Helmholtz Decomposition)
在复杂的交通流中（如环岛、无保护左转），只有势场是不够的，因为势场无法描述循环运动（Curl）。
数学基础告诉我们，任意足够平滑的向量场 $\mathbf{F}$ 可以分解为：
$$ \mathbf{F} = -\nabla \phi + \nabla \times \mathbf{A} $$
*   **无旋分量** ($-\nabla \phi$): 描述趋向目标的运动（Gradient Flow）。
*   **无散分量** ($\nabla \times \mathbf{A}$): 描述绕行、旋转和维持运动（Solenoidal Flow）。

> **Rule of Thumb**:
> 许多“模仿学习”算法仅仅通过回归 (Regression) 学习 $V(\mathbf{x})$。但这往往导致不稳定的行为。更好的做法是分别学习势能 $\phi$（作为 Cost Map）和 旋度 $\mathbf{A}$（作为交互流）以此保证系统的稳定性。

---

## 2.4 连续性方程与守恒律

当我们从微观粒子（单车）转向宏观场（车流）时，物理一致性至关重要。

### 2.4.1 连续性方程 (Continuity Equation)
如果车辆不会凭空消失或产生，那么某区域内密度的变化率必然等于流入流出的净通量。
$$ \frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{v}) = 0 $$
*   $\nabla \cdot (\rho \mathbf{v})$: 散度，正值表示发散（源），负值表示汇聚（汇）。

### 2.4.2 在预测中的应用
在预测未来交通场景（Occupancy Flow Prediction）时，简单的逐像素预测往往会导致模糊或物体的“瞬移”。
引入连续性方程作为**正则化项 (Regularizer)** 或**归纳偏置 (Inductive Bias)**，可以强制网络学习符合物理的传输模式。这就是 Neural ODE 和 Continuous Normalizing Flows (CNF) 的核心思想。

$$ \mathcal{L}_{total} = \mathcal{L}_{data} + \lambda \| \partial_t \rho + \nabla \cdot (\rho v) \|^2 $$

---

## 2.5 MDP、SDE 与从动力系统到随机控制

现实世界充满噪声。我们需要将上述确定性场扩展到随机场。

### 2.5.1 随机微分方程 (SDE)
车辆运动不仅受控制，还受环境噪声影响：
$$ d\mathbf{x}_t = \underbrace{f(\mathbf{x}_t, \mathbf{u}_t)dt}_{\text{Drift (确定性流)}} + \underbrace{\sigma(\mathbf{x}_t) dW_t}_{\text{Diffusion (扩散/噪声)}} $$
*   $f$: 也就是我们前面说的向量场。
*   $\sigma$: 扩散系数，描述不确定性的大小。

### 2.5.2 Fokker-Planck 方程
对应于 SDE 的微观粒子运动，宏观上的概率密度 $p(\mathbf{x}, t)$ 演化遵循 Fokker-Planck 方程（也称 Kolmogorov Forward Equation）：
$$ \frac{\partial p}{\partial t} = -\nabla \cdot (f p) + \frac{1}{2} \nabla \cdot \nabla (\sigma \sigma^\top p) $$
这实际上是连续性方程加上了一个“扩散项”。
**直观理解**: 随着时间推移，我们对车辆位置的预测会不仅顺着流场移动（对流），还会变得来越模糊（扩散）。

---

## 2.6 值函数、策略与“决策场”的概念

最后，我们将强化学习（RL）中的核心概念——值函数，重新诠释为一种几何场。这是本书“从轨迹到场”的终极连接。

### 2.6.1 值函数作为广义势场
在 RL 中，状态值函数 $V^\pi(s)$ 定义为从 $s$ 出发能获得的期望累积回报。
如果我们把回报（Reward）看作负的能量（Energy），那么：
$$ V(s) \approx - \text{Potential Energy}(s) $$
一个训练好的 Value Function，本质上就是整个状态空间上的**导航势场**。无论你在哪里，只要沿着 Value 增加的方向走，就是最优策略。

### 2.6.2 哈密顿-雅可比-贝尔曼 (HJB) 方程
在连续时间和连续状态下，离散的贝尔曼方程变成了 HJB 偏微分方程：
$$ \min_{\mathbf{u}} \left( \nabla V(\mathbf{x})^\top f(\mathbf{x}, \mathbf{u}) + L(\mathbf{x}, \mathbf{u}) \right) = 0 $$
这个方程建立了局部代价 $L$（Cost Map）、动力学 $f$（物理约束）和全局值场 $V$ 之间的微分联系。

### 2.6.3 决策场 (Decision Fields / Policy Fields)
策略 $\pi(\mathbf{x})$ 可以看作是定义在状态空间上的向量场。
*   **End-to-end Model**: 输入传感器数据，直接输出 $u$。这是在隐式地拟合这个场。
*   **Field-based RL**: 显式地学习 $V(\mathbf{x})$ 或 $Q(\mathbf{x}, \mathbf{u})$ 的场表示，然后通过 $\arg\max Q$ 提取策略场。

```ascii
    Learned Q-Field (可视化)
    -----------------------
    ^
    |  Low Value (Crash)
    |      X (Obstacle)
    |     / \
    |    /   \   High Value (Ridge)
    |   /     \  (Safe Path)
    |  /       \
    +-----------------> x
    
    决策 = 在高维曲面上 "走山脊"
```

---

## 2.7 本章小结

本章构建了全书的数学骨架，核心要点如下：

1.  **空间即状态**：我们将问题域定义在连续的 4D 时空流形上，而非离散的图或网格上。
2.  **场的三位一体**：
    *   **标量场 (Scalar Field)**: 描述环境（Occupancy, Cost, SDF）。
    *   **向量场 (Vector Field)**: 描述动力学和流（Velocity, Traffic Flow）。
    *   **势场 (Potential Field)**: 描述价值和目标（Value Function）。
3.  **PDE 为约束**：连续性方程和 Fokker-Planck 方程保证了场演化的物理合理性。
4.  **HJB 方程**：连接了局部控制代价与全局价值势场，是规划算法的理论基石。

接下来的章节，我们将探讨如何用深度神经网络（MLP, Transformer, CNN）来参数化这些数学对象，将枯燥的公式转化为强大的自动驾驶模型。

---

## 2.8 常见陷阱与错误 (Gotchas)

### 1. 欧氏距离的误用
*   **误区**: 在状态空间计算 SDF 或梯度时，直接使用欧氏距离 $\|\mathbf{x}_1 - \mathbf{x}_2\|$。
*   **问题**: 状态空间的维度单位不同（米 vs 弧度 vs 米/秒）。直接求导会导致梯度方向物理意义不明，车辆可能会为了修正 0.1 弧度的角度偏差而横移 100 米。
*   **对策**: 定义加权度量 (Weighted Metric) 或黎曼度量 (Riemannian Metric)，或者在归一化的特征空间中进行计算。

### 2. 梯度死区 (Vanishing Gradients in Fields)
*   **误区**: 依靠局部梯度 $\nabla \phi$ 进行规划。
*   **问题**: 许多人工势场在远离障碍物和目标的地方是平坦的（梯度为0），或者存在局部极小值（Local Minima），导致车辆停滞不前。
*   **对策**: 使用**谐波势场 (Harmonic Potential)**（满足拉普拉斯方程，无局部极小值），或学习全局 Value Function 而非局部 Cost Map。

### 3. 概率标准化的计算灾难
*   **误区**: 试图在连续空间计算 Softmax: $p(x) = \frac{e^{f(x)}}{\int e^{f(x)} dx}$。
*   **问题**: 分母的积分在二维以上空间通常是不可解的（Intractable）。
*   **对策**: 避免需要归一化的概率建模。使用**基于能量的模型 (Energy-Based Models, EBM)**，或者在训练时使用对比散度 (Contrastive Divergence) 和负采 (Negative Sampling)，只关注相对概率高低。

### 4. 混淆 Eulerian 与 Lagrangian 数据
*   **误区**: 用 Lagrangian 的轨迹数据（GPS点序列）直接训练 Eulerian 的神经场，不加转换。
*   **问题**: 这种训练效率极低。一条轨迹只覆盖了状态空间的极小部分（Sparse supervision）。
*   **对策**: 需要数据增强，或者使用最大熵逆强化学习 (MaxEnt IRL) 的思想，将轨迹解释为在场上的采样，从而推断出全局场结构。
