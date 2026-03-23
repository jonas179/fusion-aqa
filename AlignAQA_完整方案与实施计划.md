# AlignAQA：完整方案与实施计划

> 日期：2026-03-13
> 状态：方案设计阶段，待验证

---

## 一、方案演进：从旧方案到新方案

### 1.1 旧方案回顾与问题诊断

旧方案经历了多轮迭代（方案A/B/C/D → 方案I/II/III），核心思路是：

| 旧方案 | 核心思路 | 问题 |
|---|---|---|
| 方案A (对比排序) | 成对对比学习放大训练信号 | Karlov (2024) 已在同数据集做过，创新空间小 |
| 方案B (KinMAE预训练) | 运动学感知自监督预训练 | 工程量大，且与计数工作的多几何特征编码思想重叠 |
| 方案C/III (DTW对齐) | Soft-DTW对齐+偏差分析 | Soft-DTW是现成工具，偏差分解是工程，MLP分类是标配——组合不算创新 |
| 方案D (Mamba+MoE) | SSM替代GCN | 与计数工作的GraphMamba直接撞车 |
| 方案I (KinCL) | 运动学感知对比学习 | 运动学特征+对比学习与计数工作重叠 |

**根本问题**：每个组件都是已有方法的直接应用或简单组合，缺乏**方法层面的原创贡献**。

### 1.2 新方案的核心转变

| 维度 | 旧方案 | 新方案 |
|---|---|---|
| 对齐方式 | 固定算法(Soft-DTW) | **可学习的偏差感知交叉注意力(DACA)** |
| 偏差分析 | 单粒度工程计算 | **三层次可学习偏差建模** |
| 参考模板 | 从数据中人工选取 | **端到端可学习原型** |
| 创新性质 | 已有方法的组合应用 | **新的注意力机制设计 + 新的建模范式** |

### 1.3 新方案保留了旧方案的哪些有效思路

- 来自方案C/III：模板-测试对齐的基本框架思想
- 来自方案I：跨数据集target_mask统一训练机制
- 来自方案A：排序一致性作为辅助约束
- 来自困境澄清文档：先稳底座再加模块的版本化推进策略
- 来自数据分析：Fitness-AQA骨架质量97%可用的结论

---

## 二、理论基础与文献支撑

### 2.1 创新点1：偏差感知交叉注意力（DACA）的理论基础

#### 2.1.1 问题定义：注意力的目标错位

标准交叉注意力（Cross-Attention）的数学形式：

```
A = softmax(QK^T / √d_k)
output = A · V
```

其中 Q 来自测试序列，K/V 来自参考序列。softmax(QK^T) 本质上计算的是
**余弦相似度**的归一化版本——注意力权重高的位置是两个序列**最相似**的地方。

这在机器翻译、图像描述等任务中是正确的（需要找到对应关系），但在AQA中
存在**目标错位**：

- AQA需要的信息：测试序列与参考序列**不同**的地方（偏差/错误）
- 标准注意力提供的信息：两者**相同**的地方（对齐/匹配）

#### 2.1.2 现有方法如何处理这个问题

| 方法 | 会议/期刊 | 如何比较测试与参考 | 局限 |
|---|---|---|---|
| CoRe (Yu et al.) | ICCV 2021 | 对比回归：学习测试-参考的相对分数差 | 只学分数差，不知道"哪里不同" |
| MUSDL (Tang et al.) | ACM MM 2020 | 不确定性感知分数分布学习 | 无参考对比机制 |
| TPT (Bai et al.) | ECCV 2022 | 可学习查询解析时序阶段，隐式对齐 | 注意力仍然学相似性，偏差是间接推断 |
| CoFInAl (Zhou et al.) | IJCAI 2024 | 可学习分数原型 + ETF矩阵 | 原型在分数空间，不在骨架空间 |
| MED-ACDTW (Chen et al.) | arXiv 2024 | 自适应约束DTW + 多维距离 | 固定算法，不可学习，无关节级归因 |
| mnmDTW (Dill et al.) | arXiv 2023 | 按肢体分组DTW偏差 | 18条数据，无可学习模块，无错误分类 |
| Karlov et al. | MBEC 2024 | 对比学习 + hard/soft negatives | 学习表征相似性，不做对齐偏差分析 |
| SSL-Rehab | CVIU 2024 | 自监督预训练 + LoRA微调 | 纯黑盒评分，无可解释性 |

**关键观察**：没有方法在注意力机制内部同时建模"对齐"和"偏差发现"。

#### 2.1.3 DACA的设计动机

我们的核心观察：**质量评估 = 对齐（找到对应帧）+ 偏差发现（分析差异）**。
这两个子任务需要相反方向的注意力：

- 对齐需要"相似度注意力"：找到测试帧t对应的参考帧π(t)
- 偏差发现需要"偏差度注意力"：在对齐后放大差异区域

DACA通过一个自适应门控机制，让模型在每一帧上动态决定"更需要对齐信息
还是偏差信息"。这个门控本身是可学习的，由输入特征驱动。

#### 2.1.4 DACA的理论参考

DACA的设计融合了以下已验证有效的技术思想：

| 技术来源 | 借鉴了什么 | 我们的不同 |
|---|---|---|
| 标准Cross-Attention (Vaswani 2017) | Q/K/V的基本框架 | 增加了偏差度分支和门控 |
| Gated Attention (Ilse et al., ICML 2018) | 门控机制选择性聚焦 | 门控在相似度和偏差度之间切换 |
| DA-Flow (AAAI 2024) | 双注意力流用于骨架异常检测 | 我们用于质量评估的对齐-偏差双流 |
| Contrastive Attention (ECCV 2022) | 对比学习中的注意力增强 | 我们在交叉注意力内部做对比 |

**与DA-Flow的关键区别**：DA-Flow (Dual Attention Normalizing Flow) 用双注意力
做骨架视频异常检测，但它的两个注意力流分别处理空间和时间维度。我们的DACA
是在**同一个交叉注意力操作内部**分离相似度和偏差度，这是不同的设计。

### 2.2 创新点2：层次化身体部位偏差建模的理论基础

#### 2.2.1 运动学层次结构

人体运动的错误天然存在于不同的解剖学粒度上：

| 粒度 | 错误示例 | 涉及关节数 | 检测难度 |
|---|---|---|---|
| **关节级** | 膝盖内扣(valgus)、手肘过伸 | 1-2个 | 低（局部偏差明显） |
| **身体部位级** | 下肢不对称、上肢代偿、躯干前倾 | 3-8个 | 中（需要组内协调分析） |
| **全局级** | 节奏不稳、整体运动范围不足、左右不对称 | 全部 | 高（需要全序列统计） |

Fitness-AQA的9种错误标签也分布在不同粒度上：
- 深蹲(BackSquat): 膝内扣(关节级)、深度不足(部位级)、前倾(全局级)
- 推举(OHP): 手肘位置(关节级)、背部过伸(部位级)、不对称(全局级)
- 划船(BarbellRow): 手肘角度(关节级)、背部弯曲(部位级)、节奏(全局级)

#### 2.2.2 现有方法的粒度局限

| 方法 | 偏差分析粒度 | 局限 |
|---|---|---|
| MED-ACDTW (2024) | 全局（单一距离值） | 无法区分"哪个部位出了问题" |
| mnmDTW (2023) | 5个肢体组（固定分组） | 分组固定，无法自适应；无关节级和全局级 |
| AIFit (CVPR 2021) | 关节角度（关节级） | 纯规则，无法捕获部位级协调错误 |
| KERAAL Transformer (2025) | 关节重要性（关节级） | 无层次化建模 |
| Dual-Stream STGCN (2026) | 运动感知分组（部位级） | 用于特征提取，不是偏差分析 |

**空位**：没有方法在偏差分析中做过三层次（关节/部位/全局）的并行建模与融合。

#### 2.2.3 层次化偏差建模的设计参考

| 技术来源 | 借鉴了什么 | 我们的不同 |
|---|---|---|
| Hi-MPC (2023) | 层次化骨架元原型对比学习 | 他们做动作识别的特征学习，我们做偏差分析 |
| HD-GCN (AAAI 2024) | 层次化分解图卷积 | 他们分解图结构做特征提取，我们分解偏差做错误归因 |
| Dual-Stream STGCN (2026) | 运动感知的关节分组 | 他们的分组用于编码，我们的分组用于偏差分解 |
| 解剖学先验 | 人体6大运动链分组 | 直接编码到模型结构中 |

#### 2.2.4 身体部位分组定义

基于运动学和解剖学先验，定义6个功能性身体部位组：

```
Part 1 - 左下肢: [左髋(23), 左膝(25), 左踝(27), 左脚(29,31)]
Part 2 - 右下肢: [右髋(24), 右膝(26), 右踝(28), 右脚(30,32)]
Part 3 - 左上肢: [左肩(11), 左肘(13), 左腕(15), 左手(17,19,21)]
Part 4 - 右上肢: [右肩(12), 右肘(14), 右腕(16), 右手(18,20,22)]
Part 5 - 躯干:   [鼻(0), 左肩(11), 右肩(12), 左髋(23), 右髋(24)]
Part 6 - 头部:   [鼻(0), 左眼(1-3), 右眼(4-6), 左耳(7), 右耳(8), 嘴(9,10)]
```
注：关节编号基于MediaPipe BlazePose 33关节定义。
对于UI-PRMD(Vicon/Kinect)和KiMoRe(Kinect v2)需要做关节映射。

### 2.3 创新点3：可学习参考原型的理论基础

#### 2.3.1 固定模板的根本缺陷

所有现有模板匹配方法（MED-ACDTW, AIFit, S-WFDTW, mnmDTW）都使用**固定参考模板**：
- 选某个"标准执行"样本作为模板
- 或对所有正确样本取平均

固定模板的三个问题：
1. **个体差异**：不同人的"正确执行"因身高、柔韧性、力量差异而不同，
   固定模板对某些人群系统性偏高/偏低
2. **模板选择敏感**：选不同样本作模板，评估结果可能差异很大
   （我们的消融实验A6专门验证这一点）
3. **平均模板失真**：直接平均骨架序列会模糊关键细节
   （不同人的动作节奏不同，平均后时序结构被破坏）

#### 2.3.2 可学习原型的思想来源

| 技术来源 | 核心思想 | 与我们的关系 |
|---|---|---|
| Prototypical Networks (Snell, NeurIPS 2017) | 类别原型 = 支持集样本的嵌入均值 | 我们的原型在骨架序列空间，且是可学习参数而非均值 |
| CoFInAl (IJCAI 2024) | 可学习分数等级原型(grade prototypes) | 他们的原型在分数空间，我们在骨架序列空间 |
| TPT (ECCV 2022) | 可学习查询(learnable queries)解析时序 | 他们的查询用于时序分段，我们的原型用于参考对齐 |
| VQ-VAE (van den Oord, NeurIPS 2017) | 可学习码本(codebook)离散化表征 | 我们的原型类似码本条目，但用于对齐而非重建 |
| RICA² (ECCV 2024) | 评分标准图(rubric graph)的随机嵌入 | 他们建模评分标准的不确定性，我们建模参考动作的变异性 |

#### 2.3.3 可学习原型的数学定义

对每种动作类型 k ∈ {1, ..., K}，定义可学习参考原型：

```
proto_ref[k] ∈ R^{T_proto × J × 3}    # 可学习参数，随机初始化

其中:
  T_proto = 固定长度（如64帧，通过重采样统一）
  J = 关节数
  3 = xyz坐标
```

训练目标：通过对比损失，让原型自适应地收敛到"最具代表性的正确执行模式"：

```
L_proto = Σ_{i∈correct} Σ_{j∈incorrect} max(0,
    d(f_encoder(x_i), f_encoder(proto_ref[k]))
  - d(f_encoder(x_j), f_encoder(proto_ref[k]))
  + margin
)
```

即：正确样本的编码应该距离原型编码更近，错误样本应该更远。
原型通过反向传播自动更新，不需要人工选择。

#### 2.3.4 可学习原型 vs 固定模板的理论优势

| 维度 | 固定模板 | 可学习原型 |
|---|---|---|
| 优化目标 | 无（人工选取） | 端到端优化，与下游任务对齐 |
| 个体差异处理 | 无法处理 | 原型学到的是"共性标准"，自动忽略个体差异 |
| 模板数量 | 需要多模板+最近邻选择 | 每动作1个原型即可（已编码变异性） |
| 与编码器的协同 | 编码器和模板独立 | 原型和编码器联合优化，特征空间一致 |

---

## 三、完整架构设计

### 3.1 总体流程图

```
输入: 测试骨架序列 x_test [B, T, J, 3]  +  动作类型 k
                                          │
                    ┌─────────────────────┘
                    ▼
        ┌──────────────────────┐
        │ 可学习参考原型        │  ← 创新点3
        │ proto_ref[k]         │
        │ [T_proto, J, 3]     │
        └──────────┬───────────┘
                   │
    ┌──────────────┼──────────────┐
    ▼              ▼              │
┌────────┐   ┌────────┐          │
│ST-GCN  │   │ST-GCN  │ (共享权重)│
│Encoder │   │Encoder │          │
└───┬────┘   └───┬────┘          │
    │            │               │
    ▼            ▼               │
 f_test      f_ref              │
 [B,T,D]    [B,T_p,D]          │
    │            │               │
    └─────┬──────┘               │
          ▼                      │
┌─────────────────────┐          │
│ DACA Module         │ ← 创新点1│
│ (Deviation-Aware    │          │
│  Cross-Attention)   │          │
├─────────────────────┤          │
│ aligned_feat [B,T,D]│          │
│ dev_feat [B,T,D]    │          │
│ A_sim, A_dev [B,T,Tp]│         │
└─────────┬───────────┘          │
          │                      │
          ▼                      │
┌─────────────────────┐          │
│ 层次化偏差分解       │ ← 创新点2│
│ (Hierarchical       │          │
│  Body-Part Deviation)│         │
├─────────────────────┤          │
│ δ_joint  [B,T,J]    │          │
│ δ_part   [B,T,P=6]  │          │
│ δ_global [B,T,G]    │          │
│ → v_dev  [B, D_dev] │          │
└─────────┬───────────┘          │
          │                      │
    ┌─────┴─────┐                │
    ▼           ▼                │
┌────────┐ ┌──────────┐         │
│质量评分 │ │错误检测   │         │
│Score   │ │Error Det │         │
│Head    │ │Head      │         │
└───┬────┘ └────┬─────┘         │
    │           │                │
    ▼           ▼                │
 score∈[0,1]  [p1..p9]          │
                                 │
    ┌────────────────────────────┘
    ▼
  L_proto (原型对比损失)
```

### 3.2 模块A：ST-GCN Encoder（底座，非创新点）

选择最简单的已验证backbone，**不在backbone上追求创新**（与计数工作区分）。

```python
# 配置
class STGCNEncoder:
    num_layers = 3
    channels = [3, 64, 128, 128]   # 输入3维坐标 → 128维特征
    temporal_kernel = 9
    graph = "medipose_33j"          # 或统一映射后的17j子集
    dropout = 0.1

# 输入: [B, T, J, 3]  →  输出: [B, T, D=128]
# 参数量: ~0.3M（非常轻量）
```

为什么选ST-GCN而不是更强的backbone：
- InfoGCN/CTR-GCN等更强但参数多，在361样本上容易过拟合
- ST-GCN在康复AQA上已被多篇论文验证有效（Sequential GCN, CBM 2025）
- 我们的创新在对齐和偏差分析模块，不在backbone
- 消融实验中可以替换backbone验证模块的通用性

### 3.3 模块B：DACA — 偏差感知交叉注意力（创新点1）

#### 3.3.1 详细计算流程

```python
class DACA(nn.Module):
    """Deviation-Aware Cross-Attention"""

    def __init__(self, d_model=128, n_heads=4, tau=1.0):
        # 标准QKV投影
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        # 偏差度温度参数（可学习）
        self.tau = nn.Parameter(torch.tensor(tau))

        # 门控网络
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )

        # 输出投影
        self.out_proj = nn.Linear(d_model * 3, d_model)

    def forward(self, f_test, f_ref):
        """
        f_test: [B, T, D]   测试序列特征
        f_ref:  [B, Tp, D]  参考原型特征
        """
        B, T, D = f_test.shape
        Tp = f_ref.shape[1]

        Q = self.W_Q(f_test)    # [B, T, D]
        K = self.W_K(f_ref)     # [B, Tp, D]
        V = self.W_V(f_ref)     # [B, Tp, D]

        # ---- 相似度注意力（标准） ----
        sim_scores = torch.bmm(Q, K.transpose(1,2)) / (D**0.5)
        A_sim = F.softmax(sim_scores, dim=-1)  # [B, T, Tp]

        # ---- 偏差度注意力（新） ----
        # 计算逐帧对距离
        dist = torch.cdist(f_test, f_ref, p=2)  # [B, T, Tp]
        A_dev = F.softmax(dist / self.tau, dim=-1)  # [B, T, Tp]

        # ---- 自适应门控 ----
        # 每帧的偏差汇聚特征
        pooled_dev = torch.bmm(A_dev, V)  # [B, T, D]
        gate_input = torch.cat([f_test, pooled_dev], dim=-1)
        gate = self.gate_net(gate_input)  # [B, T, 1]

        # 融合注意力
        A_final = gate * A_dev + (1 - gate) * A_sim  # [B, T, Tp]

        # ---- 双流输出 ----
        aligned_feat = torch.bmm(A_sim, V)    # 对齐特征
        dev_feat = torch.bmm(A_final, V)      # 偏差感知特征

        output = self.out_proj(
            torch.cat([f_test, aligned_feat, dev_feat], dim=-1)
        )

        return output, aligned_feat, dev_feat, A_sim, A_dev, gate
```

#### 3.3.2 DACA的关键设计决策

| 决策 | 选择 | 理由 |
|---|---|---|
| 偏差度计算 | L2距离 | 比余弦距离更能反映绝对偏差大小 |
| 温度τ | 可学习参数 | 不同动作的偏差尺度不同，需要自适应 |
| 门控粒度 | 逐帧(per-frame) | 同一序列中有些帧需要对齐（正确部分），有些需要偏差（错误部分） |
| 输出拼接 | f_test + aligned + dev | 保留原始信息、对齐信息、偏差信息三路 |
| 多头注意力 | 4头 | 不同头可以关注不同关节子集的偏差 |

### 3.4 模块C：层次化身体部位偏差分解（创新点2）

#### 3.4.1 详细计算流程

```python
class HierarchicalDeviation(nn.Module):
    """三层次偏差分解：关节级 / 身体部位级 / 全局级"""

    # 6个身体部位的关节索引（基于17关节统一子集）
    BODY_PARTS = {
        'left_leg':  [11, 13, 15],      # 左髋、左膝、左踝
        'right_leg': [12, 14, 16],      # 右髋、右膝、右踝
        'left_arm':  [5, 7, 9],         # 左肩、左肘、左腕
        'right_arm': [6, 8, 10],        # 右肩、右肘、右腕
        'torso':     [0, 5, 6, 11, 12], # 鼻、双肩、双髋
        'head':      [0, 1, 2, 3, 4],   # 鼻、双眼、双耳
    }

    def __init__(self, d_model=128, n_joints=17, n_parts=6):
        # 关节级：逐关节MLP
        self.joint_mlp = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

        # 部位级：每个部位一个小GCN
        self.part_gcns = nn.ModuleList([
            PartGCN(d_model, 32) for _ in range(n_parts)
        ])

        # 全局级：统计特征提取
        self.global_mlp = nn.Sequential(
            nn.Linear(n_joints + n_parts + 4, 64),
            nn.ReLU(), nn.Linear(64, 32)
        )

        # 自适应融合
        self.fusion_attn = nn.MultiheadAttention(
            embed_dim=32, num_heads=2, batch_first=True
        )

    def forward(self, f_test, aligned_feat, dev_feat,
                x_test_raw, x_ref_aligned):
        """
        f_test, aligned_feat, dev_feat: [B, T, D] 来自DACA
        x_test_raw: [B, T, J, 3] 原始测试骨架
        x_ref_aligned: [B, T, J, 3] 对齐后的参考骨架
        """
        B, T, J = x_test_raw.shape[:3]

        # ---- 关节级偏差 ----
        # 特征空间偏差
        feat_diff = dev_feat - aligned_feat  # [B, T, D]
        delta_joint_feat = self.joint_mlp(feat_diff)  # [B,T,1]

        # 坐标空间偏差（物理可解释）
        delta_joint_pos = torch.norm(
            x_test_raw - x_ref_aligned, dim=-1
        )  # [B, T, J]

        # ---- 身体部位级偏差 ----
        delta_parts = []
        for i, (name, indices) in enumerate(
            self.BODY_PARTS.items()
        ):
            part_feat = feat_diff[:, :, :]  # 取该部位关节
            part_dev = self.part_gcns[i](
                part_feat, delta_joint_pos[:, :, indices]
            )  # [B, T, 1]
            delta_parts.append(part_dev)
        delta_part = torch.cat(delta_parts, dim=-1)  # [B,T,P]

        # ---- 全局级偏差 ----
        # ROM偏差、对称性偏差、平滑度偏差
        rom_dev = self._compute_rom_deviation(
            x_test_raw, x_ref_aligned
        )
        sym_dev = self._compute_symmetry_deviation(
            delta_joint_pos
        )
        smooth_dev = self._compute_smoothness_deviation(
            x_test_raw, x_ref_aligned
        )
        global_input = torch.cat([
            delta_joint_pos.mean(dim=1),  # [B, J]
            delta_part.mean(dim=1),       # [B, P]
            rom_dev, sym_dev, smooth_dev  # [B, 4]
        ], dim=-1)
        delta_global = self.global_mlp(global_input)  # [B, 32]

        # ---- 自适应融合 ----
        # 将三个粒度投影到同一维度后做注意力融合
        hierarchy = torch.stack([
            proj_joint(delta_joint_pos.mean(1)),  # [B,32]
            proj_part(delta_part.mean(1)),         # [B,32]
            delta_global                           # [B,32]
        ], dim=1)  # [B, 3, 32]

        v_dev, attn_weights = self.fusion_attn(
            hierarchy, hierarchy, hierarchy
        )  # [B, 3, 32]
        v_dev = v_dev.reshape(B, -1)  # [B, 96]

        return v_dev, delta_joint_pos, delta_part, delta_global
```

### 3.5 模块D：可学习参考原型（创新点3）

```python
class LearnablePrototype(nn.Module):
    """每种动作类型一个可学习的参考原型序列"""

    def __init__(self, n_actions, T_proto=64, n_joints=17):
        self.prototypes = nn.ParameterDict({
            f"action_{k}": nn.Parameter(
                torch.randn(T_proto, n_joints, 3) * 0.01
            ) for k in range(n_actions)
        })

    def get_prototype(self, action_ids):
        """
        action_ids: [B] 每个样本的动作类型
        返回: [B, T_proto, J, 3]
        """
        return torch.stack([
            self.prototypes[f"action_{k}"]
            for k in action_ids
        ])

    def prototype_loss(self, encoder, x_correct, x_incorrect,
                       action_ids, margin=1.0):
        """
        对比损失：正确样本距原型近，错误样本距原型远
        """
        proto = self.get_prototype(action_ids)
        f_proto = encoder(proto)        # [B, T, D]
        f_correct = encoder(x_correct)  # [B, T, D]
        f_incorrect = encoder(x_incorrect)

        # 全局池化后计算距离
        d_correct = F.pairwise_distance(
            f_proto.mean(1), f_correct.mean(1)
        )
        d_incorrect = F.pairwise_distance(
            f_proto.mean(1), f_incorrect.mean(1)
        )

        loss = F.relu(d_correct - d_incorrect + margin).mean()
        return loss
```

#### 3.5.1 原型初始化策略

不完全随机初始化——用正确样本的均值做warm-start：

```python
# 训练前：用正确样本初始化原型
with torch.no_grad():
    for action_k in range(n_actions):
        correct_samples = get_correct_samples(action_k)
        # 重采样到统一长度T_proto
        resampled = resample_temporal(correct_samples, T_proto)
        # 取均值作为初始值
        proto_init = resampled.mean(dim=0)  # [T_proto, J, 3]
        model.prototypes[f"action_{k}"].data.copy_(proto_init)
```

这样原型从一个合理的起点开始优化，收敛更快。

### 3.6 模块E：双任务输出头

```python
class DualTaskHead(nn.Module):
    """质量评分 + 错误检测 双任务输出"""

    def __init__(self, d_dev=96, d_feat=128, n_error_types=9):
        # 质量评分头
        self.score_head = nn.Sequential(
            nn.Linear(d_dev + d_feat, 128),
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # 错误检测头
        self.error_head = nn.Sequential(
            nn.Linear(d_dev, 128),
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_error_types)
            # 不加sigmoid，用BCEWithLogitsLoss
        )

    def forward(self, v_dev, global_feat):
        """
        v_dev: [B, 96] 层次化偏差特征
        global_feat: [B, 128] DACA输出的全局池化特征
        """
        score = self.score_head(
            torch.cat([v_dev, global_feat], dim=-1)
        )  # [B, 1]

        error_logits = self.error_head(v_dev)  # [B, 9]

        return score.squeeze(-1), error_logits
```

### 3.7 总损失函数

```python
def compute_total_loss(score_pred, score_gt, score_mask,
                       error_pred, error_gt, error_mask,
                       proto_loss,
                       delta_joint, score_pred_for_consist):
    """
    score_mask: [B] 哪些样本有质量分数标签
    error_mask: [B] 哪些样本有错误类型标签
    """

    # L1: 质量评分损失（KiMoRe + UI-PRMD + Fitness-AQA）
    L_score = F.l1_loss(
        score_pred[score_mask], score_gt[score_mask]
    )

    # L2: 错误检测损失（仅Fitness-AQA + UI-PRMD二分类）
    L_error = F.binary_cross_entropy_with_logits(
        error_pred[error_mask], error_gt[error_mask]
    )

    # L3: 原型对比损失
    L_proto = proto_loss  # 来自LearnablePrototype.prototype_loss

    # L4: 偏差-分数一致性损失（新）
    # 偏差大的样本分数应该低（正则化约束）
    dev_magnitude = delta_joint.mean(dim=(1,2))  # [B]
    L_consist = F.relu(
        # 偏差大但分数高的样本被惩罚
        torch.corrcoef(torch.stack([
            dev_magnitude, score_pred_for_consist
        ]))[0, 1] + 0.5  # 鼓励负相关
    )

    # 总损失
    L_total = (
        1.0 * L_score
      + 0.5 * L_error
      + 0.3 * L_proto
      + 0.1 * L_consist
    )
    return L_total
```

#### 3.7.1 损失权重说明

| 损失 | 权重 | 理由 |
|---|---|---|
| L_score | 1.0 | 主任务，三个数据集都参与 |
| L_error | 0.5 | 辅助任务，仅Fitness-AQA+UI-PRMD |
| L_proto | 0.3 | 正则化，防止原型退化 |
| L_consist | 0.1 | 弱约束，保证偏差和分数的物理一致性 |

权重通过验证集上的网格搜索确定，上述为推荐初始值。

---

## 四、实验设计

### 4.1 数据集与评估协议

#### 4.1.1 三个数据集的使用方式

| 数据集 | 样本量 | 训练角色 | 评估指标 | 划分方式 |
|---|---|---|---|---|
| **Fitness-AQA** | ~4000 clip (A+B级) | 主训练集：错误检测 + 排序 | F1-score (9类多标签), mAP | 按受试者划分 7:1:2 |
| **UI-PRMD** | 200 | 辅助训练 + 迁移验证 | Spearman ρ, 正确/错误 Acc | LOOCV (留一交叉验证) |
| **KiMoRe** | 161 | 辅助训练 + 评分验证 | Spearman ρ, MAE | 5-fold CV |

#### 4.1.2 数据预处理统一

```
所有数据集 → 统一17关节子集 → [T, 17, 3]
├─ Fitness-AQA: MediaPose 33j → 17j映射 + A/B级分类处理
├─ UI-PRMD: Vicon 22j / Kinect 20j → 17j映射
└─ KiMoRe: Kinect v2 25j → 17j映射

时序处理:
├─ 训练: 随机裁剪到固定长度 T=64 帧
├─ 测试: 均匀重采样到 T=64 帧
└─ 数据增强: 随机旋转(±15°), 随机缩放(0.9-1.1), 时序抖动
```

### 4.2 对比方法（Baselines）

#### 4.2.1 主要对比方法

| 方法 | 来源 | 类型 | 数据集 | 备注 |
|---|---|---|---|---|
| SSL-Rehab | CVIU 2024 | 自监督预训练+微调 | UI-PRMD, KiMoRe | 当前SOTA |
| Karlov et al. | MBEC 2024 | 对比学习+排序 | UI-PRMD, KiMoRe | 对比学习SOTA |
| Sequential GCN | CBM 2025 | 轻量GCN直接回归 | UI-PRMD, KiMoRe | 轻量级SOTA |
| MED-ACDTW | arXiv 2024 | 无标签DTW | UI-PRMD | DTW方法代表 |
| Fitness-AQA原文 | ECCV 2022 | 自监督姿态对比 | Fitness-AQA | 该数据集baseline |
| CoRe | ICCV 2021 | 对比回归 | 通用AQA | exemplar方法代表 |
| TPT | ECCV 2022 | 时序解析Transformer | 通用AQA | Transformer方法代表 |

#### 4.2.2 消融基线

| 编号 | 配置 | 验证什么 |
|---|---|---|
| A0 | ST-GCN → 直接回归（无对齐、无偏差） | 纯backbone基线 |
| A1 | + 固定模板 + Soft-DTW全局距离 | 传统DTW方法的上限 |
| A2 | + DACA替代Soft-DTW（无层次偏差） | DACA的独立贡献 |
| A3 | + 层次偏差（无DACA，用Soft-DTW对齐） | 层次偏差的独立贡献 |
| **A4** | **+ DACA + 层次偏差（固定模板）** | **两个创新的联合效果** |
| **A5** | **+ 可学习原型（完整模型）** | **完整模型 vs A4** |
| A6 | A5 但原型随机初始化（不用均值warm-start） | 初始化策略的影响 |
| A7 | A5 但单数据集训练 | 跨数据集联合训练的增益 |
| A8 | A5 但去掉门控（gate固定=0.5） | 自适应门控的价值 |
| A9 | A5 但只用关节级偏差（去掉部位级和全局级） | 层次化的增量价值 |

### 4.3 评估指标

| 任务 | 指标 | 说明 |
|---|---|---|
| 质量评分 | **Spearman ρ** | 排序相关性，主指标 |
| 质量评分 | MAE | 绝对误差，辅助指标 |
| 错误检测 | **F1-score (macro)** | 9类多标签的宏平均F1 |
| 错误检测 | mAP | 多标签平均精度 |
| 错误检测 | per-class F1 | 每种错误类型的F1（分析用） |
| 迁移验证 | Accuracy | Fitness-AQA训练→UI-PRMD正确/错误分类 |
| 可解释性 | 定性分析 | 偏差热图 + 关节雷达图 + 案例分析 |

---

## 五、实施路线图

### 5.1 版本化推进策略

遵循困境澄清文档中确立的原则：**先稳底座，再加模块，逐步验证**。

```
V0 (1周)     数据准备 + 底座验证
  │
V1 (1.5周)   DACA模块 + 固定模板对齐
  │
V2 (1.5周)   层次化偏差分解 + 错误检测
  │
V3 (1周)     可学习原型 + 跨数据集联合训练
  │
V4 (2周)     完整消融实验 + 可视化
  │
V5 (2-3周)   论文撰写
```

### 5.2 各版本详细内容

#### V0：数据准备 + 底座验证（1周）

目标：确认骨架数据可用，ST-GCN底座能学到信号。

```
任务清单:
□ Fitness-AQA骨架提取（A/B/C级分类处理）
  - A级(~85%): 直接提取，轻度平滑
  - B级(~12%): 插值补全 + 置信度加权平滑
  - C级(~3%): 记录日志，不纳入
□ 三个数据集统一为 [T, 17, 3] 格式
  - 关节映射表编写与验证
  - 时序重采样到 T=64
□ 模板库构建（固定模板，V3再换可学习原型）
  - 每种动作从正确样本中选3-5个代表性模板
□ ST-GCN在Fitness-AQA上跑9类错误分类
  - 目标: F1 > 0.3 即说明骨架信号可学
  - 如果F1 < 0.2 → 需要重新评估数据质量

通过标准: ST-GCN单独在Fitness-AQA上的错误分类F1 > 0.3
```

#### V1：DACA模块 + 固定模板对齐（1.5周）

目标：验证DACA相比Soft-DTW的优势。

```
任务清单:
□ 实现Soft-DTW对齐基线（A1消融）
  - 使用soft-dtw-cuda库
  - 在UI-PRMD上验证: 对齐距离与正确/错误的相关性
□ 实现DACA模块
  - 相似度注意力 + 偏差度注意力 + 门控融合
  - 单元测试: 输入输出维度正确，梯度可回传
□ A0 vs A1 vs A2 消融对比
  - 在UI-PRMD上: Spearman ρ
  - 在Fitness-AQA上: 排序准确率

通过标准: A2(DACA) > A1(Soft-DTW) > A0(无对齐) 在Spearman上
```

#### V2：层次化偏差分解 + 错误检测（1.5周）

目标：验证层次偏差对错误检测的价值。

```
任务清单:
□ 实现关节级偏差计算
□ 实现身体部位级偏差（6组PartGCN）
□ 实现全局级偏差（ROM/对称性/平滑度）
□ 实现自适应融合注意力
□ 实现错误检测头 + target_mask机制
□ A3 vs A4 vs A9 消融对比
  - Fitness-AQA: 错误检测F1
  - 关键验证: 层次化(A4) > 仅关节级(A9)

通过标准: 完整层次偏差的错误检测F1 > 仅关节级偏差
```

#### V3：可学习原型 + 跨数据集联合训练（1周）

目标：验证可学习原型和联合训练的增益。

```
任务清单:
□ 实现LearnablePrototype模块
  - 均值warm-start初始化
  - 原型对比损失
□ 替换固定模板 → 可学习原型
□ 实现跨数据集联合训练pipeline
  - 混合采样器（按数据集大小加权）
  - target_mask机制
□ A4 vs A5 vs A6 vs A7 消融对比
□ 跨数据集迁移实验
  - Fitness-AQA训练 → UI-PRMD零标签错误检测

通过标准: A5(完整) > A4(固定模板) 且 联合训练 > 单数据集
```

#### V4：完整消融 + 可视化（2周）

```
任务清单:
□ 完整消融矩阵 A0-A9 全部跑完
□ 与所有baseline对比实验
□ 可视化:
  - DACA注意力图（A_sim vs A_dev vs gate）
  - 时序偏差热图（哪些帧偏差大）
  - 关节偏差雷达图（哪些关节偏差大）
  - 原型可视化（学到的原型 vs 固定模板）
□ 案例分析: 3-5个典型错误case的完整归因链
□ 统计显著性检验（paired t-test / Wilcoxon）
```

#### V5：论文撰写（2-3周）

```
论文结构:
1. Introduction: AQA的三个挑战 → AlignAQA的三个贡献
2. Related Work: DTW-based AQA / Attention-based AQA / 错误检测
3. Method: DACA + 层次偏差 + 可学习原型
4. Experiments: 三数据集 + 消融 + 可视化 + 迁移
5. Conclusion
```

---

## 六、风险评估与应对

### 6.1 技术风险

| 风险 | 可能性 | 影响 | 应对策略 |
|---|---|---|---|
| DACA门控坍缩（gate全趋向0或1） | 中 | 退化为纯相似度或纯偏差注意力 | 加gate正则化: L_gate = -H(gate)鼓励gate分布均匀；监控gate分布 |
| 可学习原型退化（收敛到无意义模式） | 中低 | 对齐失效 | 均值warm-start + 原型正则化(约束原型在合理骨架空间内) |
| 层次偏差融合中某一层主导 | 中 | 其他层次的偏差信息被忽略 | 监控融合注意力权重；必要时加均匀性正则 |
| Fitness-AQA短clip(4.1s)对齐区分度不够 | 中低 | 不同质量的clip对齐距离差异小 | 在特征空间(而非坐标空间)对齐，增加区分度 |
| 跨数据集迁移效果差 | 中 | 论文故事弱化 | 降级为分析实验而非主贡献；单数据集结果仍有价值 |
| 9类错误标签不平衡 | 高 | 少数类F1极低 | Focal Loss替代BCE；按类别加权；报告per-class F1 |

### 6.2 工程风险

| 风险 | 应对 |
|---|---|
| 三个数据集关节映射出错 | V0阶段做可视化验证，逐关节检查映射正确性 |
| 训练不稳定（多损失冲突） | 渐进式加损失：先只训L_score → 加L_error → 加L_proto |
| GPU显存不足 | ST-GCN很轻量(~0.3M参数)，DACA也不大；总模型<5M参数 |
| 实验周期超预期 | 每个版本有明确的通过标准，不通过则及时调整方向 |

### 6.3 学术风险

| 风险 | 应对 |
|---|---|
| 审稿人认为DACA只是简单修改 | 强调"目标错位"的insight + 完整消融证明每个组件的贡献 |
| 审稿人质疑可学习原型的必要性 | A4 vs A5消融 + 原型可视化展示学到了有意义的模式 |
| 审稿人要求更多数据集 | 三个数据集已经覆盖康复+健身，标签类型各异，足够 |

---

## 七、与计数工作的完整差异化分析

### 7.1 方法论零重叠

| 维度 | 工作一：重复动作计数 (GraphMamba) | 工作二：AlignAQA |
|---|---|---|
| **核心问题** | 时序周期检测 | 质量偏差归因 |
| **核心机制** | State Space Model (Mamba扫描) | Cross-Attention (DACA对齐) |
| **序列建模** | 单序列 → 密度图 | **双序列对比** (测试 vs 参考) |
| **注意力** | 无（Mamba无注意力机制） | 有（DACA双流注意力） |
| **图建模** | GraphMamba（空间Mamba扫描图） | ST-GCN（标准图卷积，非创新） |
| **特征设计** | 多几何编码（输入端手工特征） | 层次偏差分解（对齐后端可学习） |
| **可学习组件** | Mamba参数 | 参考原型 + 门控网络 |
| **输出** | 密度图 → 计数值 | 质量分数 + 错误类型 + 偏差热图 |
| **可解释性** | 无 | 天然可解释（对齐偏差可视化） |
| **训练范式** | 端到端密度回归 | 多任务(评分+检测) + 原型对比 |
| **数据集** | FitnessRep / RepCount | Fitness-AQA / UI-PRMD / KiMoRe |

### 7.2 毕业论文整体故事

```
毕业论文主题: 基于骨架序列的智能健身/康复辅助系统

工作一（计数）: "做了几个？"
  → GraphMamba高效建模长序列周期性
  → 创新: 架构层面（Mamba首次用于骨架计数）

工作二（质量评估）: "做得怎么样？哪里有问题？"
  → AlignAQA通过对齐偏差归因实现可解释评估
  → 创新: 任务建模层面（DACA + 层次偏差 + 可学习原型）

两个工作的关系:
  → 应用场景互补: 计数 + 评估 = 完整健身辅助
  → 方法论独立: Mamba vs Cross-Attention，完全不同的技术路线
  → 创新性质互补: 架构创新 vs 任务建模创新
```

---

## 八、参考文献汇总

### 8.1 直接相关（AQA + DTW + 骨架）

| # | 论文 | 会议/期刊 | 年份 | 与本工作的关系 |
|---|---|---|---|---|
| [1] | MED-ACDTW (Chen et al.) | arXiv | 2024 | DTW用于AQA的直接前驱 |
| [2] | mnmDTW (Dill et al.) | arXiv | 2023 | 肢体分组DTW偏差 |
| [3] | S-WFDTW (Yadav et al.) | arXiv | 2025 | 实时DTW评估 |
| [4] | SSL-Rehab | CVIU | 2024 | UI-PRMD/KiMoRe当前SOTA |
| [5] | Karlov et al. | MBEC | 2024 | 对比学习SOTA |
| [6] | Sequential GCN | CBM | 2025 | 轻量GCN SOTA |
| [7] | Fitness-AQA (Parmar et al.) | ECCV | 2022 | 数据集来源论文 |
| [8] | KERAAL Transformer | Sensors | 2025 | 错误分类+关节重要性 |

### 8.2 方法基础

| # | 论文 | 会议/期刊 | 年份 | 借鉴了什么 |
|---|---|---|---|---|
| [9] | Soft-DTW (Cuturi & Blondel) | ICML | 2017 | 可微DTW的数学基础 |
| [10] | CoRe (Yu et al.) | ICCV | 2021 | exemplar-based AQA框架 |
| [11] | TPT (Bai et al.) | ECCV | 2022 | 可学习查询的时序解析 |
| [12] | CoFInAl (Zhou et al.) | IJCAI | 2024 | 可学习分数原型 |
| [13] | RICA² | ECCV | 2024 | 评分标准建模 |
| [14] | Prototypical Networks (Snell) | NeurIPS | 2017 | 原型学习理论基础 |
| [15] | Gated Attention (Ilse et al.) | ICML | 2018 | 门控注意力机制 |
| [16] | ST-GCN (Yan et al.) | AAAI | 2018 | backbone |
| [17] | HD-GCN | AAAI | 2024 | 层次化图卷积参考 |

### 8.3 数据集

| # | 数据集 | 来源论文 | 年份 |
|---|---|---|---|
| [18] | UI-PRMD | Vakanski et al. | 2018 |
| [19] | KiMoRe | Capecci et al. | 2019 |
| [20] | Fitness-AQA | Parmar et al. (ECCV) | 2022 |

---

## 九、总结

AlignAQA的核心立论：**动作质量评估的本质是对齐+偏差归因，而现有方法
在这两步上都有根本性局限**。

三个方法贡献：
1. **DACA**：解决注意力的"目标错位"问题——在交叉注意力内部同时建模
   相似度和偏差度，通过自适应门控动态平衡
2. **层次化身体部位偏差**：在三个解剖学粒度上并行分析偏差，匹配不同
   粒度的错误类型
3. **可学习参考原型**：端到端优化的动作参考，消除固定模板的个体差异
   敏感性

与计数工作形成"计数+评估"的完整健身辅助系统，方法论完全独立，
创新性质互补。