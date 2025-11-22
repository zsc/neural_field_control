下面是教材《从轨迹到神经空间场方法》的完整大纲（章节 + 小节）

---

## 第 I 篇 理论与表示基础

### 第1章 引言：从轨迹到神经空间场

1.1 从“算一条轨迹”到“建一个时空场”
1.2 势场、占据、流场与“顺势而为”的驾驶直觉
1.3 多智能体与“三体问题”：从确定论到分布视角
1.4 轨迹集、分布、场：三种建模范式的对比
1.5 自动驾驶与通用具身智能的统一视角
1.6 本书结构与推荐阅读路径

### 第2章 数学基础：连续空间上的概率与场

2.1 4D 时空 ((x,y,z,t)) 与状态空间
2.2 密度函数、占据概率与测度
2.3 向量场、势场与梯度流
2.4 连续性方程与守恒律：(\partial_t \rho + \nabla\cdot(\rho v)=0)
2.5 MDP、SDE 与从动力系统到随机控制
2.6 值函数、策略与“决策场”的概念

### 第3章 经典势场与占据栅格方法

3.1 人工势场法：吸引、排斥与局部极小值
3.2 导航函数与解析势场设计
3.3 占据栅格、cost map 与栅格规划
3.4 动态障碍与社交势场模型
3.5 流体力学视角：交通流、密度波与拥堵形成
3.6 从手工势场到数据驱动势场的动机

### 第4章 神经隐式场与空间表示学习

4.1 Neural implicit representations 概览
4.2 Occupancy / SDF / NeRF：几何与外观场
4.3 BEV 表示：多传感器对齐到统一平面
4.4 时空神经场：4D occupancy & flow 的建模方式
4.5 自监督与对比学习：无标注场的学习
4.6 神经场 vs. 栅格 / 向量地图：优劣与折中

### 第5章 神经 cost map 与值函数场

5.1 cost map 的形式化：从标量代价到场
5.2 值函数 (V(s))、动作值 (Q(s,a)) 作为势场
5.3 在 cost / value 场上规划：搜索、MPC 与梯度走坡
5.4 分布式价值：风险敏感、CVaR 与 tail events
5.5 多模态与多任务：一张场里容纳多种驶风格
5.6 神经 cost / value 场与 end‑to‑end policy 的关系

---

## 第 II 篇 神经空间场在自动驾驶中的方法

### 第6章 自动驾驶场景中的场表示

6.1 道路拓扑、地图与连续状态空间
6.2 感知–预测–规划一体化的“场”视角
6.3 车道线、静态结构与静态势场
6.4 其他交通参与者的密度场与流场
6.5 时空 BEV：从序列图像到 4D 场
6.6 数据集、标签类型与监督信号设计

### 第7章 IRL 与从示范中学习 cost map

（对应：**学 cost map 的 IRL / LfD**）
7.1 逆最优控制与 IRL 概述
7.2 从专家轨迹恢复 cost map 的基本公式
7.3 最大熵 IRL、GCL 等经典方法在 BEV cost 上的应用
7.4 LfD 框架：从轨迹回归到 cost 场回归
7.5 稀有场景与长尾风险：如何在 cost map 中体现
7.6 IRL + 规划器：在 learned cost map 上求解轨迹
7.7 规则 + 学习 cost 的混合系统

### 第8章 Affordance Learning 与 CAL 框架

（对应：**CAL 类 affordance learning**）
8.1 自动驾驶中的 affordance：从 raw 场到“可控量”
8.2 CAL 与可控 affordance：中间变量作为场的投影
8.3 基于场的 affordance：可行驶区域、可通过缝隙、可并线机会
8.4 可微规划与控制器为 affordance 提供监督
8.5 多主体交互中的社交 affordance 场
8.6 CAL vs. 直接 policy learning：优缺点与组合方式
8.7 安全关键 affordance：禁入区、强约束与规则注入

### 第9章 BEV Occupancy、Flow 与 World Model

（对应：**BEV occupancy & world model**）
9.1 Occupancy grid 预测：多时间步占据场
9.2 Occupancy flow / velocity field：群体流场建模
9.3 隐式 occupancy flow：用神经隐式场编码 4D 时空
9.4 World model 视角：用神经场预测未来世界演化
9.5 用 world model 做规划：sampling / CEM / value iteration
9.6 occupancy / flow 场与 cost / Q‑field 的联合学习
9.7 大规模城市级 world model：训练、部署与评估

### 第10章 社交势场与多主体驾驶

（对应**社交势场 / social navigation**）
10.1 社交导航问题与人类驾驶直觉
10.2 Social force 模型：吸引、排斥与礼让
10.3 数据驱动社交势场：从多主体轨迹学习交互势
10.4 多模态交互：并线、加塞、礼让与协商
10.5 面向责任与合规的 social field 设计
10.6 社交势场与 policy / game‑theoretic 模型结合
10.7 实验与可视化：解释“为什么车这么开”

---

## 第 III 篇 多智能体、神经场与理论支撑

### 第11章 多智能体轨迹预测与群体动力学

11.1 轨迹预测任务与多模态输出
11.2 图网络、Transformer 与交互建模
11.3 从“轨迹集”到“密度场 / 流场”的转换
11.4 群体视角：交通流、行人流与拥堵波
11.5 不确定性显式表示与安全包络
11.6 轨迹预测模块在神经场系统中的位置

### 第12章 Manipulation 中的 Dense Affordance 与 Q‑map

（对应：**manipulation 里的 dense affordance / Q‑map**）
12.1 操作任务中的空间场：抓取姿、接触区域与力场
12.2 Dense affordance map：像素/点云级可操作性估计
12.3 以空间为索引的 Q‑map：Q(x,y,z, a) 的定义与结构
12.4 从 dense map 到技能：grasp / push / place / assemble
12.5 多模态 dense field：视觉 + 触觉 + 语言条件
12.6 Manipulation 场与导航场的对比与共享
12.7 迁移学习：新物体、新场景下的场泛化

### 第13章 强化学习中的 Q‑map 与 All‑Goals Q

（对应：**RL 里的 Q‑map / all‑goals Q**）
13.1 Goal‑Conditioned RL 与 UVFA 回顾
13.2 all‑goals Q：一张场编码所有目标的值函数
13.3 Q‑map 的网络结构与训练算法
13.4 使用 Q‑field 进行探索、覆盖与多任务学习
13.5 离线 RL 与预训练 Q‑field 的复用
13.6 与 option / skill 与层次 RL 的结合
13.7 Q‑field 与 world model / policy 网络之间的关系

### 第14章 Neural Potential Field + MPC

（对应：**Neural Potential Field + MPC**）
14.1 控制 Lyapunov / barrier 函数与势场的联系
14.2 Neural potential field 的结构设计：物理先验与约束
14.3 在 learned potential 上做 MPC：在线优化与近似推理
14.4 安全约束与 CBF：在神经场上保证不可穿越区域
14.5 多机器人、多车协同：协调势场与去中心化 MPC
14.6 实时实现：模型压缩、蒸馏与硬件加速
14.7 实例：移动机器人、无人机编队、混行交通场景

### 第15章 Neural Fields + Mean‑Field RL 理论

（对应：**Neural fields + mean‑field RL 理论背书**）
15.1 Mean‑Field Game / Mean‑Field RL 基本概念
15.2 从多体系统到平均场极限：分布与 PDE 表达
15.3 用神经场逼近 population policy / value / density
15.4 Mean‑field RL 的收敛、稳定性与平衡分析
15.5 交通、物流、机器人群中的 MFG 应用示例
15.6 如何用 mean‑field 理论解读神经场决策行为
15.7 从理论到工程：为“场方法”提供安全与性能背书

---

## 第 IV 篇 系统实现、评测与展望

### 第16章 工程化：从据到神经空间场系统

16.1 数据获取：传感器、标注与弱监督场信号
16.2 训练流水线：大规模神经场模型训练与监控
16.3 与 SLAM / 预测 / 规划 / 控制模块的系统集成
16.4 在线部署：延迟、带宽与资源约束
16.5 评测指标：安全、舒适、效率与可解释性
16.6 可视化与调试：看懂“场”而不是只看轨迹
16.7 工业落地案例与开源生态概览

### 第17章 前沿方向与开放问题

17.1 神经空间场与大模型 / 世界模型的融合
17.2 多模态场：语言、程序、符号知识与空间统一
17.3 可解释、可验证的神经场：从单点到全局性质
17.4 伦理、安全与责任在势场层面的编码
17.5 从自动驾驶到通用具身智能的统一场范式
17.6 未来十年的关键科学问题与研究路线图

