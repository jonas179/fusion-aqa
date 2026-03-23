# AlignAQA 落地实施方案

> 日期：2026-03-13
> 前置文档：AlignAQA_完整方案与实施计划.md
> 原则：每个阶段有明确的输入/输出/验收条件，不通过则不进入下一阶段。

---

## 总览

```
P0 数据落地        ──→  P1 底座验证        ──→  P2 DACA模块
(1周)                   (1周)                   (1.5周)
                                                    │
P5 论文撰写        ←──  P4 完整实验        ←──  P3 层次偏差+原型
(2-3周)                 (2周)                   (2周)
```

每个阶段结束时有一个 **Gate Review**（自检清单），全部通过才进入下一阶段。
任何阶段的 Gate 不通过，文档末尾有对应的 **降级/回退策略**。

---

## P0：数据落地（1周）

### P0.1 边界定义

| 项 | 说明 |
|---|---|
| **输入** | Fitness-AQA 原始视频/标注、UI-PRMD .npy 文件、KiMoRe .npy 文件 |
| **输出** | 三个数据集的统一格式骨架文件 + manifest + 质量报告 |
| **不做** | 任何模型训练、任何创新模块实现 |

### P0.2 任务分解

#### T0.1 Fitness-AQA 骨架提取

```
输入: Fitness-AQA 视频 (~4107 clips)
工具: ViTPose-H (或 MediaPipe BlazePose)
处理:
  1. 逐视频提取 33 关节坐标 + 置信度
  2. 按 A/B/C 分级:
     A级 (detect_rate≥0.9, mean_conf≥0.7): 直接保存
     B级 (detect_rate 0.6-0.9 或 mean_conf 0.5-0.7): 线性插值补全 + 高斯平滑(σ=1)
     C级 (detect_rate<0.6): 记录到 rejected_log.csv，不纳入
  3. 输出: {video_id}.npy, shape=[T, 33, 3]
```

**验收条件**:
- [ ] A+B 级样本数 ≥ 3800（即可用率 ≥ 92%）
- [ ] 随机抽 20 个样本做骨架可视化叠加到原始视频帧上，人工确认关节位置合理
- [ ] rejected_log.csv 存在且记录了所有 C 级样本的 video_id 和拒绝原因

#### T0.2 关节映射与格式统一

三个数据集映射到 **COCO 17 关节子集**：

```
17关节定义:
  0-鼻  1-左眼  2-右眼  3-左耳  4-右耳
  5-左肩  6-右肩  7-左肘  8-右肘  9-左腕  10-右腕
  11-左髋  12-右髋  13-左膝  14-右膝  15-左踝  16-右踝

映射表:
  Fitness-AQA (BlazePose 33j → COCO 17j):
    0→0, 2→1, 5→2, 7→3, 8→4, 11→5, 12→6, 13→7, 14→8,
    15→9, 16→10, 23→11, 24→12, 25→13, 26→14, 27→15, 28→16

  UI-PRMD (Vicon 22j / Kinect 20j → COCO 17j):
    需要根据实际关节定义编写，优先使用 Kinect 数据的映射

  KiMoRe (Kinect v2 25j → COCO 17j):
    需要根据实际关节定义编写
```

统一输出格式:
```python
# 每个样本保存为一个 dict:
{
    "skeleton": np.ndarray,       # [T, 17, 3] float32
    "action_id": int,             # 动作类型编号
    "action_name": str,           # 动作名称
    "dataset": str,               # "fitness_aqa" | "uiprmd" | "kimore"
    "subject_id": str,            # 受试者ID（用于划分train/val/test）
    "labels": {
        "score": float or None,   # 质量分数 (KiMoRe: 0-50归一化到0-1; UI-PRMD: 1.0/0.0)
        "errors": list or None,   # 错误类型 (Fitness-AQA: 9维0/1向量; 其他: None)
        "correct": bool or None,  # 正确/错误 (UI-PRMD + Fitness-AQA全0→True)
    },
    "metadata": {
        "original_joints": int,   # 原始关节数
        "original_frames": int,   # 原始帧数
        "quality_grade": str,     # "A" | "B" (Fitness-AQA only)
    }
}
```

**验收条件**:
- [ ] 三个数据集各随机取 5 个样本，可视化 17 关节骨架连线，确认关节位置和连接关系正确
- [ ] 关节映射无越界（所有索引在 0-16 范围内）
- [ ] UI-PRMD 的正确/错误配对关系保留（同一 subject_id 下有 correct=True 和 correct=False 的样本）

#### T0.3 数据划分与 Manifest 生成

```
Fitness-AQA: 按 subject_id 划分 70%/10%/20% (train/val/test)
  - 确保同一受试者的所有 clip 在同一个 split 中
  - 确保每个 split 中三种动作的比例大致相同

UI-PRMD: 留一交叉验证 (LOOCV)
  - 每次留出一个 subject，其余训练
  - 生成 N 个 fold 的 manifest（N = subject 数）

KiMoRe: 5-fold CV
  - 按 subject_id 分层（保证每个 fold 有各种动作和评分段）
  - 生成 5 个 fold 的 manifest
```

Manifest 文件格式（JSON Lines）:
```jsonl
{"path": "data/fitness_aqa/12345_2.npy", "split": "train", "fold": 0, "action_id": 0, ...}
```

**验收条件**:
- [ ] Manifest 中所有 path 指向的文件都存在且可加载
- [ ] 无数据泄露: train/val/test 的 subject_id 集合无交集
- [ ] Fitness-AQA 各 split 的动作类型分布偏差 < 5%
- [ ] 打印数据统计表:

```
预期输出:
┌─────────────┬───────┬──────┬──────┬───────┐
│ Dataset     │ Train │ Val  │ Test │ Total │
├─────────────┼───────┼──────┼──────┼───────┤
│ Fitness-AQA │ ~2800 │ ~400 │ ~800 │ ~4000 │
│ UI-PRMD     │  LOOCV across subjects      │
│ KiMoRe      │  5-fold CV                  │
└─────────────┴───────┴──────┴──────┴───────┘
```

### P0.3 Gate Review (P0)

全部通过才能进入 P1:

- [ ] **G0.1**: Fitness-AQA 可用样本 ≥ 3800
- [ ] **G0.2**: 三个数据集的关节可视化验证通过（截图存档到 `docs/p0_joint_viz/`）
- [ ] **G0.3**: Manifest 完整性检查通过（脚本自动验证）
- [ ] **G0.4**: 数据统计表生成且数量在预期范围内
- [ ] **G0.5**: 无数据泄露验证通过

---

## P1：底座验证（1周）

### P1.1 边界定义

| 项 | 说明 |
|---|---|
| **输入** | P0 输出的统一格式数据 + manifest |
| **输出** | ST-GCN 在各数据集上的基线指标 + DataLoader 验证通过 |
| **不做** | DACA、层次偏差、可学习原型——任何创新模块 |
| **关键目的** | 确认"底座能学到信号"，否则后续创新模块全是空中楼阁 |

### P1.2 任务分解

#### T1.1 DataLoader 实现与验证

```python
# 核心类
class UnifiedAQADataset(Dataset):
    """统一的三数据集加载器"""
    def __init__(self, manifest_path, T=64, augment=False):
        ...
    def __getitem__(self, idx):
        # 返回:
        #   skeleton: [T, 17, 3]
        #   action_id: int
        #   labels: dict (score, errors, correct)
        #   masks: dict (has_score, has_errors, has_correct)
        ...
```

**验收条件**:
- [ ] 加载 100 个样本，检查 skeleton shape 全部是 [64, 17, 3]
- [ ] labels 中的 mask 正确: Fitness-AQA 有 errors，KiMoRe 有 score，UI-PRMD 有 correct+score
- [ ] 数据增强开启时，同一样本两次加载结果不同
- [ ] 数据增强关闭时，同一样本两次加载结果相同
- [ ] batch collate 正确: DataLoader(batch_size=16) 输出维度 [16, 64, 17, 3]

#### T1.2 ST-GCN Baseline: Fitness-AQA 9类错误分类

```
模型: ST-GCN (3层, channels=[3,64,128,128]) → GlobalAvgPool → MLP → 9类sigmoid
损失: BCEWithLogitsLoss
优化器: AdamW, lr=1e-3, weight_decay=1e-4
训练: 50 epochs, batch_size=32, early_stop patience=10
评估: macro F1-score on test set
```

**验收条件**:
- [ ] **macro F1 ≥ 0.30** → 底座信号存在，可以继续
- [ ] 如果 F1 ∈ [0.20, 0.30) → 警告，检查数据质量后决定是否继续
- [ ] 如果 F1 < 0.20 → **停止**，回退到 P0 检查数据

记录:
- [ ] 训练loss曲线（确认收敛，不是NaN/震荡）
- [ ] per-class F1（确认不是只有少数类被学到）
- [ ] 混淆矩阵

#### T1.3 ST-GCN Baseline: UI-PRMD 正确/错误分类

```
模型: 同上 ST-GCN → GlobalAvgPool → MLP → 1类sigmoid
损失: BCEWithLogitsLoss
训练: LOOCV, 50 epochs per fold
评估: 平均 Accuracy 和 Spearman ρ (将 sigmoid 输出视为分数)
```

**验收条件**:
- [ ] 正确/错误分类 Accuracy ≥ 0.60（随机基线是 0.50）
- [ ] Spearman ρ > 0（正相关即说明有信号）

#### T1.4 ST-GCN Baseline: KiMoRe 评分回归

```
模型: ST-GCN → GlobalAvgPool → MLP → 1 (sigmoid, 输出0-1)
损失: L1Loss (对归一化后的分数)
训练: 5-fold CV, 50 epochs per fold
评估: Spearman ρ, MAE
```

**验收条件**:
- [ ] 5-fold 平均 Spearman ρ > 0（正相关即可）
- [ ] MAE < 0.40（归一化分数，随机基线约 0.33）

### P1.3 Gate Review (P1)

- [ ] **G1.1**: Fitness-AQA 错误分类 macro F1 ≥ 0.30
- [ ] **G1.2**: UI-PRMD 分类 Accuracy ≥ 0.60
- [ ] **G1.3**: KiMoRe Spearman ρ > 0
- [ ] **G1.4**: 训练loss曲线正常收敛（截图存档到 `docs/p1_training_curves/`）
- [ ] **G1.5**: 所有实验结果记录到 `results/p1_baselines.json`

**G1.1 不通过的降级策略**:
1. 检查数据: 可视化 Fitness-AQA 的骨架，确认是否有系统性错误
2. 检查标签: 统计 9 类错误的分布，是否严重不平衡（最少类 < 5%）
3. 如果数据没问题: 换 Focal Loss、加数据增强、增大模型
4. 如果反复尝试仍不过: Fitness-AQA 骨架质量不足以支撑错误分类，
   降级为二分类（有错/无错），重新评估 F1 ≥ 0.50

---

## P2：DACA 模块实现与验证（1.5周）

### P2.1 边界定义

| 项 | 说明 |
|---|---|
| **输入** | P1 验证通过的 ST-GCN + DataLoader |
| **输出** | DACA 模块代码 + A0/A1/A2 三组消融对比结果 |
| **不做** | 层次偏差、可学习原型、错误检测头 |
| **关键目的** | 验证 DACA 比 Soft-DTW 和无对齐都好 |

### P2.2 任务分解

#### T2.1 固定模板构建

```
对每种动作类型:
  1. 收集该动作的所有"正确"样本
     - Fitness-AQA: errors 全0 的 clip
     - UI-PRMD: correct=True 的样本
  2. 重采样到 T=64 帧
  3. 取坐标均值作为固定模板: template[k] = mean(correct_samples[k])
  4. 保存到 data/templates/action_{k}_template.npy
```

**验收条件**:
- [ ] 每种动作类型都有模板文件
- [ ] 模板可视化合理（骨架形状正常，不是噪声）

#### T2.2 Soft-DTW 对齐基线 (A1)

```
架构: ST-GCN → 逐帧特征 [B,T,D] → Soft-DTW(test, template) → 全局距离 → MLP → 分数
依赖: pip install soft-dtw-cuda 或 tslearn
```

在 Fitness-AQA 上训练，评估:
- Soft-DTW 距离与质量的 Spearman 相关性
- 加 MLP 回归后的 Spearman ρ

**验收条件**:
- [ ] Soft-DTW 计算无报错，梯度可回传
- [ ] A1 的 Spearman ρ > A0（加模板对齐有增益）
- [ ] 如果 A1 ≤ A0 → 检查模板质量，或考虑多模板取最近邻

#### T2.3 DACA 模块实现 (A2)

实现 `src/fusionaqa/modeling/daca.py`:

```python
class DACA(nn.Module):
    # 详细代码见 AlignAQA_完整方案与实施计划.md 3.3节
    ...
```

**单元测试**（必须在训练前通过）:
```python
def test_daca():
    daca = DACA(d_model=128, n_heads=4)
    f_test = torch.randn(4, 64, 128)   # [B, T, D]
    f_ref = torch.randn(4, 64, 128)    # [B, Tp, D]
    output, aligned, dev, A_sim, A_dev, gate = daca(f_test, f_ref)

    assert output.shape == (4, 64, 128)
    assert A_sim.shape == (4, 64, 64)
    assert gate.shape == (4, 64, 1)
    assert 0 <= gate.min() and gate.max() <= 1
    assert A_sim.sum(dim=-1).allclose(torch.ones(4, 64), atol=1e-5)

    # 梯度检查
    loss = output.sum()
    loss.backward()
    assert daca.tau.grad is not None
    assert daca.gate_net[0].weight.grad is not None
```

**验收条件**:
- [ ] 单元测试全部通过
- [ ] 参数量: DACA 模块 < 0.5M 参数

#### T2.4 A0 vs A1 vs A2 消融对比

统一实验设置:
```
数据集: Fitness-AQA (主) + UI-PRMD (辅)
指标: Spearman ρ (排序能力)
训练: 50 epochs, 3 seeds (42, 123, 456), 取均值±标准差
```

| 编号 | 配置 | 预期 Spearman ρ 方向 |
|---|---|---|
| A0 | ST-GCN → GlobalPool → MLP → 分数 | 最低（P1已有数据） |
| A1 | ST-GCN → Soft-DTW(test, template) → MLP → 分数 | 中间 |
| A2 | ST-GCN → DACA(test, template_encoded) → Pool → MLP → 分数 | **最高** |

**验收条件**:
- [ ] **A2 > A1 > A0**（Spearman ρ 均值排序）
- [ ] A2 相对 A0 的提升 ≥ 0.05 Spearman ρ
- [ ] 结果记录到 `results/p2_daca_ablation.json`
- [ ] gate 值分布可视化: 确认 gate 不是全0或全1（无坍缩）

**A2 ≤ A1 的降级策略**:
1. 检查 DACA 的 gate 分布 — 如果全趋向 0 → 加 gate 熵正则 L_gate = -λ·H(gate)
2. 检查学习率 — DACA 可能需要比 backbone 更低的 lr
3. 调整温度 τ 的初始值（尝试 0.1, 0.5, 1.0, 2.0）
4. 如果反复调优仍不过 → 用 Soft-DTW 作为对齐模块继续推进，DACA 从主创新降级为实验对比

### P2.3 Gate Review (P2)

- [ ] **G2.1**: DACA 单元测试通过
- [ ] **G2.2**: A2 > A1 > A0（Spearman ρ）
- [ ] **G2.3**: gate 分布非退化（均值在 0.2-0.8 之间）
- [ ] **G2.4**: 实验结果存档 `results/p2_daca_ablation.json`

---

## P3：层次偏差 + 可学习原型 + 双任务训练（2周）

### P3.1 边界定义

| 项 | 说明 |
|---|---|
| **输入** | P2 验证通过的 ST-GCN + DACA |
| **输出** | 完整模型代码 + A3-A9 消融结果 + 跨数据集联合训练 pipeline |
| **关键目的** | 验证层次偏差和可学习原型各自的增量贡献 |

### P3.2 任务分解

#### T3.1 层次偏差模块实现

实现 `src/fusionaqa/modeling/hierarchical_deviation.py`:

身体部位分组（COCO 17关节）:
```python
BODY_PARTS = {
    'left_leg':  [11, 13, 15],      # 左髋、左膝、左踝
    'right_leg': [12, 14, 16],      # 右髋、右膝、右踝
    'left_arm':  [5, 7, 9],         # 左肩、左肘、左腕
    'right_arm': [6, 8, 10],        # 右肩、右肘、右腕
    'torso':     [0, 5, 6, 11, 12], # 鼻、双肩、双髋
    'head':      [0, 1, 2, 3, 4],   # 鼻、双眼、双耳
}
```

**单元测试**:
```python
def test_hierarchical_deviation():
    hd = HierarchicalDeviation(d_model=128, n_joints=17, n_parts=6)
    # ... 构造输入
    v_dev, delta_joint, delta_part, delta_global = hd(...)
    assert v_dev.shape == (B, 96)
    assert delta_joint.shape == (B, T, 17)
    assert delta_part.shape == (B, T, 6)
```

**验收条件**:
- [ ] 单元测试通过
- [ ] 参数量 < 0.3M

#### T3.2 可学习原型模块实现

实现 `src/fusionaqa/modeling/learnable_prototype.py`:

**验收条件**:
- [ ] 原型初始化: 用正确样本均值 warm-start 后，可视化原型骨架形状合理
- [ ] 原型对比损失: 正确样本距原型的距离 < 错误样本距原型的距离（训练 5 epochs 后检查）
- [ ] 单元测试通过

#### T3.3 双任务输出头 + target_mask

实现 `src/fusionaqa/modeling/dual_head.py`:

target_mask 逻辑:
```python
# 每个 batch 中:
# - Fitness-AQA 样本: has_score=True, has_errors=True
# - UI-PRMD 样本:     has_score=True, has_errors=False (但 has_correct=True)
# - KiMoRe 样本:      has_score=True, has_errors=False

# 计算损失时:
L_score = compute_on(samples where has_score)
L_error = compute_on(samples where has_errors)
```

**验收条件**:
- [ ] 混合 batch 中三个数据集的样本各自只参与对应的损失
- [ ] 无梯度泄露: KiMoRe 样本不影响 error_head 的梯度

#### T3.4 分步消融实验

**第一轮消融: 层次偏差的价值**

| 编号 | 配置 | 评估 |
|---|---|---|
| A2 | ST-GCN + DACA（已有，P2结果） | Spearman ρ |
| A3 | ST-GCN + Soft-DTW + 层次偏差（无DACA） | Spearman ρ, 错误F1 |
| A4 | ST-GCN + DACA + 层次偏差（固定模板） | Spearman ρ, 错误F1 |
| A9 | A4 但只用关节级偏差 | 错误F1 |

验收:
- [ ] A4 > A2（加层次偏差有增益）
- [ ] A4 > A9（层次化 > 仅关节级）
- [ ] 错误检测 macro F1: A4 > P1 的 ST-GCN baseline

**第二轮消融: 可学习原型的价值**

| 编号 | 配置 | 评估 |
|---|---|---|
| A4 | DACA + 层次偏差 + **固定模板** | Spearman ρ, 错误F1 |
| A5 | DACA + 层次偏差 + **可学习原型** (完整模型) | Spearman ρ, 错误F1 |
| A6 | A5 但原型**随机初始化** | Spearman ρ |
| A7 | A5 但**单数据集**训练 (仅Fitness-AQA) | Spearman ρ |
| A8 | A5 但 gate **固定=0.5** | Spearman ρ |

验收:
- [ ] A5 > A4（可学习原型有增益）
- [ ] A5 > A6（warm-start 有价值）
- [ ] A5 > A7（联合训练有增益）
- [ ] A5 > A8（自适应门控有价值）

### P3.3 Gate Review (P3)

- [ ] **G3.1**: 完整模型 (A5) 在 Fitness-AQA 上 macro F1 > P1 baseline 至少 0.05
- [ ] **G3.2**: 完整模型 (A5) 在 UI-PRMD 上 Spearman ρ > A0 至少 0.10
- [ ] **G3.3**: 消融排序: A5 > A4 > A2 > A0（不要求每一步都大，但整体趋势对）
- [ ] **G3.4**: gate 分布、原型可视化、融合注意力权重 均无退化
- [ ] **G3.5**: 所有消融结果记录到 `results/p3_full_ablation.json`

**G3.1 不通过的降级策略**:
1. 如果 A4 > A5（可学习原型反而降了）→ 移除原型，用固定模板作为最终模型
2. 如果 A4 ≤ A2（层次偏差没用）→ 简化为单层偏差，检查数据维度匹配
3. 如果整体不如 P1 baseline → 检查多损失冲突，尝试渐进式加损失策略

---

## P4：完整实验 + 可视化（2周）

### P4.1 边界定义

| 项 | 说明 |
|---|---|
| **输入** | P3 通过的完整模型 + 所有消融配置 |
| **输出** | 论文所需的全部表格 + 图片 |
| **不做** | 新模块开发——只跑实验和做分析 |

### P4.2 任务分解

#### T4.1 与 Baseline 对比实验

**Fitness-AQA 上的错误检测**:

| 方法 | macro F1 | mAP | 来源 |
|---|---|---|---|
| Fitness-AQA 原文 (ECCV 2022) | 复现或引用 | 复现或引用 | [7] |
| ST-GCN baseline (ours, A0) | 自己跑 | 自己跑 | P1 |
| **AlignAQA (ours, A5)** | 自己跑 | 自己跑 | P3 |

**UI-PRMD 上的质量评估**:

| 方法 | Spearman ρ | Accuracy | 来源 |
|---|---|---|---|
| SSL-Rehab (CVIU 2024) | 引用论文数据 | - | [4] |
| Karlov et al. (MBEC 2024) | 引用论文数据 | - | [5] |
| Sequential GCN (CBM 2025) | 引用论文数据 | - | [6] |
| MED-ACDTW (2024) | 引用论文数据 | - | [1] |
| ST-GCN baseline (ours, A0) | 自己跑 | 自己跑 | P1 |
| **AlignAQA (ours, A5)** | 自己跑 | 自己跑 | P3 |

**KiMoRe 上的评分回归**:

| 方法 | Spearman ρ | MAE | 来源 |
|---|---|---|---|
| SSL-Rehab (CVIU 2024) | 引用论文数据 | - | [4] |
| Karlov et al. (MBEC 2024) | 引用论文数据 | - | [5] |
| ST-GCN baseline (ours, A0) | 自己跑 | 自己跑 | P1 |
| **AlignAQA (ours, A5)** | 自己跑 | 自己跑 | P3 |

注意: 与已发表方法对比时，使用**相同的数据划分协议**。如果对方的协议
和我们不同，在论文中注明。

**验收条件**:
- [ ] AlignAQA 在至少 2/3 个数据集上优于我们自己的 A0 baseline
- [ ] 所有实验 3 seeds 均值±标准差记录完整
- [ ] 结果表格整理为 LaTeX 格式保存到 `docs/tables/`

#### T4.2 可视化

必须生成的可视化:

**V1. DACA 注意力图** (论文 Figure 用)
```
输入: 一个"膝盖内扣"的深蹲样本
输出: 3张热图并排:
  (a) A_sim: 相似度注意力 [T x Tp] — 应该在对角线附近
  (b) A_dev: 偏差度注意力 [T x Tp] — 应该在偏差帧处有亮点
  (c) gate: 门控值 [T] — 应该在偏差帧处接近1
```

**V2. 时序偏差热图** (论文 Figure 用)
```
输入: 一个有错误的样本 + 对齐结果
输出: [T x 17] 热图, x轴=时间, y轴=关节, 颜色=偏差大小
  → 应该能看到"第20-30帧的膝关节偏差大"之类的模式
```

**V3. 关节偏差雷达图** (论文 Figure 用)
```
输入: 按错误类型分组的平均关节偏差
输出: 6边形雷达图 (6个身体部位), 每种错误类型一条线
  → "膝内扣"的下肢偏差应该最大
  → "背部前倾"的躯干偏差应该最大
```

**V4. 原型可视化** (论文 Figure 用)
```
输入: 学习到的原型 vs 固定模板(均值)
输出: 骨架序列动画或关键帧对比
  → 展示可学习原型确实学到了有意义的模式
```

**V5. 案例分析** (论文定性分析用)
```
选择 3-5 个典型 case:
  Case 1: 正确检测到膝内扣 — 展示完整归因链
  Case 2: 正确检测到背部前倾 — 展示不同错误的偏差模式不同
  Case 3: 模型失败案例 — 分析为什么错了
```

**验收条件**:
- [ ] V1-V4 各生成至少 2 个样本的可视化
- [ ] V5 写出 3 个 case 的完整分析文字
- [ ] 所有可视化保存到 `docs/figures/`，分辨率 ≥ 300dpi

#### T4.3 统计显著性

对所有关键对比（A5 vs A0, A5 vs A4, etc.）:
- Paired t-test 或 Wilcoxon signed-rank test
- 报告 p-value
- p < 0.05 标记为显著

**验收条件**:
- [ ] A5 vs A0 的提升在至少一个数据集上 p < 0.05

#### T4.4 跨数据集迁移实验（加分项，非必须）

```
实验: 在 Fitness-AQA 上训练完整模型 → 直接在 UI-PRMD 上测试
      不微调，看零标签迁移的正确/错误分类 Accuracy

目的: 验证 AlignAQA 学到的偏差模式可迁移
```

如果 Accuracy > 0.60 → 论文中报告
如果 Accuracy ≤ 0.60 → 不报告，改为分析"为什么不迁移"

### P4.3 Gate Review (P4)

- [ ] **G4.1**: Baseline 对比表格完整（3个数据集 × 所有方法）
- [ ] **G4.2**: 消融表格完整（A0-A9 全部有结果）
- [ ] **G4.3**: 可视化 V1-V4 生成且质量可用于论文
- [ ] **G4.4**: 案例分析完成 3 个 case
- [ ] **G4.5**: 统计显著性检验完成

---

## P5：论文撰写（2-3周）

### P5.1 边界定义

| 项 | 说明 |
|---|---|
| **输入** | P4 的全部实验结果 + 可视化 |
| **输出** | 完整论文草稿 |
| **不做** | 新实验（除非审稿/导师要求补充） |

### P5.2 论文结构

```
1. Introduction (1.5页)
   - P1: AQA的重要性 + 骨架AQA的挑战
   - P2: 现有方法的三个局限 (无对齐偏差感知 / 无层次分析 / 固定模板)
   - P3: 我们的方法和贡献
   - 贡献列表 (3点)

2. Related Work (1.5页)
   - 2.1 Skeleton-based AQA (GCN方法, 对比学习方法)
   - 2.2 Template Matching for AQA (DTW方法)
   - 2.3 Error Detection in Exercise (分类方法)

3. Method (3页)
   - 3.1 Problem Formulation & Overview
   - 3.2 DACA: Deviation-Aware Cross-Attention (创新1)
   - 3.3 Hierarchical Body-Part Deviation (创新2)
   - 3.4 Learnable Reference Prototype (创新3)
   - 3.5 Training Objective

4. Experiments (3页)
   - 4.1 Datasets and Setup
   - 4.2 Comparison with State-of-the-Art
   - 4.3 Ablation Study
   - 4.4 Qualitative Analysis (可视化 + 案例)

5. Conclusion (0.5页)
```

### P5.3 验收条件

- [ ] 论文总页数在目标会议/期刊的限制内
- [ ] 所有表格和图片与 P4 的实验结果一致（交叉核对）
- [ ] 三个贡献点在 Introduction 和 Method 中清晰对应
- [ ] Related Work 覆盖了参考文献汇总中的所有关键论文
- [ ] 导师审阅通过

---

## 附录 A：关键文件路径约定

```
fusion-aqa/
├── configs/
│   ├── alignaqa_p1_baseline.yaml     # P1 底座实验配置
│   ├── alignaqa_p2_daca.yaml         # P2 DACA实验配置
│   └── alignaqa_p3_full.yaml         # P3 完整模型配置
├── data/
│   ├── fitness_aqa/                  # Fitness-AQA 骨架 .npy 文件
│   ├── uiprmd/                       # UI-PRMD 骨架 .npy 文件
│   ├── kimore/                       # KiMoRe 骨架 .npy 文件
│   └── templates/                    # 固定模板文件
├── manifests/
│   ├── fitness_aqa_train.jsonl
│   ├── fitness_aqa_val.jsonl
│   ├── fitness_aqa_test.jsonl
│   ├── uiprmd_fold_{i}.jsonl
│   └── kimore_fold_{i}.jsonl
├── src/fusionaqa/
│   ├── modeling/
│   │   ├── backbone.py               # ST-GCN (已有)
│   │   ├── daca.py                   # DACA 模块 (P2 新建)
│   │   ├── hierarchical_deviation.py # 层次偏差 (P3 新建)
│   │   ├── learnable_prototype.py    # 可学习原型 (P3 新建)
│   │   ├── dual_head.py              # 双任务输出头 (P3 新建)
│   │   └── alignaqa.py               # 完整模型组装 (P3 新建)
│   ├── data/
│   │   └── datasets.py               # UnifiedAQADataset (P1 修改)
│   └── engine/
│       └── trainer_aqa.py            # 训练器 (P1 修改)
├── results/
│   ├── p1_baselines.json
│   ├── p2_daca_ablation.json
│   ├── p3_full_ablation.json
│   └── p4_final_results.json
├── docs/
│   ├── p0_joint_viz/                 # P0 关节可视化截图
│   ├── p1_training_curves/           # P1 训练曲线
│   ├── figures/                      # P4 论文用可视化
│   └── tables/                       # P4 LaTeX 表格
└── tests/
    ├── test_daca.py                  # DACA 单元测试
    ├── test_hierarchical.py          # 层次偏差单元测试
    └── test_prototype.py             # 原型单元测试
```

## 附录 B：降级策略汇总

| 阶段 | 触发条件 | 降级动作 |
|---|---|---|
| P0 | Fitness-AQA 可用率 < 90% | 换 pose estimator (ViTPose→MediaPipe) 或放宽B级标准 |
| P1 | Fitness-AQA F1 < 0.20 | 降级为二分类(有错/无错)，如果仍不过则放弃Fitness-AQA |
| P1 | UI-PRMD Acc < 0.55 | 检查关节映射，尝试用原始关节数而非17j子集 |
| P2 | A2 ≤ A1 | 调 τ 和 lr；如果仍不过则用 Soft-DTW 替代 DACA |
| P2 | gate 坍缩 | 加熵正则 L_gate；尝试不同门控架构 |
| P3 | A5 ≤ A4 | 移除可学习原型，用固定模板 |
| P3 | 层次偏差无增益 | 简化为单层关节偏差 |
| P3 | 联合训练反而降 | 改为单数据集训练，跨数据集只做迁移评估 |
| P4 | 被 SOTA 全面碾压 | 分析差距来源，在论文中聚焦可解释性贡献而非 SOTA 指标 |

## 附录 C：每阶段时间与产出汇总

| 阶段 | 时间 | 核心产出 | Gate 数量 |
|---|---|---|---|
| P0 | 1周 | 统一数据 + manifest | 5 |
| P1 | 1周 | 底座指标 + DataLoader | 5 |
| P2 | 1.5周 | DACA 代码 + A0/A1/A2 结果 | 4 |
| P3 | 2周 | 完整模型 + A0-A9 消融 | 5 |
| P4 | 2周 | 全部表格 + 图片 | 5 |
| P5 | 2-3周 | 论文草稿 | 导师审阅 |
| **总计** | **~10周** | | **24 gates** |

---

## 附录 D：代码参考仓库（按阶段标注）

### D.1 P0 阶段需要的代码

#### 1. ViTPose — 骨架提取

```
仓库: https://github.com/ViTAE-Transformer/ViTPose
轻量封装: https://github.com/JunkyByte/easy_ViTPose
```

- **用途**: 从 Fitness-AQA 视频中提取 2D/3D 骨架
- **参考什么**: ViTPose-H 预训练权重 + 推理代码
- **建议**: 用 easy_ViTPose 封装，不需要装完整的 mmpose 框架
- **安装**: `pip install easy-vitpose` 或直接 clone 轻量版

#### 2. Fitness-AQA 数据集

```
仓库: https://github.com/ParitoshParmar/Fitness-AQA
```

- **用途**: 获取数据集标注格式、动作类型定义、9种错误标签的具体含义
- **参考什么**: `dataset/` 下的标注文件格式、数据划分方式、评估协议
- **注意**: 原始视频需要从论文指定的链接单独下载

### D.2 P1 阶段需要的代码

#### 3. ST-GCN — Backbone

```
仓库: https://github.com/yysijie/st-gcn
```

- **用途**: 作为我们的骨架编码器 backbone
- **参考什么**:
  - `net/st_gcn.py` — ST-GCN 层的实现（空间图卷积 + 时序卷积）
  - `net/utils/graph.py` — 邻接矩阵构建（分区策略）
  - 不需要用它的动作识别 pipeline，只需要 encoder 部分
- **需要修改**:
  - 把最后的分类头去掉，只保留特征输出 [B, T, D]
  - 修改图结构适配 COCO 17 关节（原版是 OpenPose 18 关节）

### D.3 P2 阶段需要的代码

#### 4. Soft-DTW CUDA — 对齐基线 (A1 消融)

```
仓库: https://github.com/Maghoumi/pytorch-softdtw-cuda
备选: https://github.com/BGU-CS-VIL/sdtw-cuda-torch (无长度限制)
Python库: pip install tslearn (CPU版，用于调试)
```

- **用途**: P2 的 A1 消融基线（Soft-DTW 对齐 + 全局距离）
- **参考什么**: `soft_dtw_cuda.py` 单文件，直接复制到项目中
- **注意**: pytorch-softdtw-cuda 有 1024 序列长度限制，但我们 T=64 够用
- **tslearn 备选**: `tslearn.metrics.soft_dtw()` 可用于 CPU 调试和原型验证

#### 5. CoRe — exemplar-based AQA 参考

```
仓库: https://github.com/yuxumin/CoRe
```

- **用途**: 参考其 exemplar（参考样本）对比回归的训练框架
- **参考什么**:
  - 成对样本的 DataLoader 设计（怎么组织 test-reference pair）
  - 对比回归损失的实现
  - AQA 评估指标的计算方式（Spearman ρ）
- **不用**: 它的 I3D backbone（我们用 ST-GCN）

#### 6. TPT — 可学习查询参考

```
仓库: https://github.com/baiyang4/aqa_tpt
```

- **用途**: 参考其 Transformer Decoder 中 learnable query 的设计思路
- **参考什么**:
  - `models/tpt.py` — learnable part queries 的初始化和使用方式
  - temporal ranking loss + sparsity loss 的实现
  - 这些思路启发了我们的可学习原型设计（P3）
- **不用**: 它的视频 backbone 和跳水数据集 pipeline

### D.4 P3 阶段需要的代码

#### 7. CoFInAl — 可学习分数原型参考

```
仓库: https://github.com/ZhouKanglei/CoFInAl_AQA
```

- **用途**: 参考其 grade prototype 的设计思路
- **参考什么**:
  - 粗粒度可学习原型(grade prototypes)的初始化和训练方式
  - ETF 矩阵用于细粒度原型的固定结构设计
  - 我们的可学习参考原型受此启发，但在**骨架序列空间**而非分数空间
- **区别**: CoFInAl 的原型代表"分数等级"，我们的原型代表"标准动作模式"

#### 8. RICA² — 评分标准建模参考

```
仓库: https://github.com/abrarmajeedi/rica2_aqa
```

- **用途**: 参考其 rubric graph 和 stochastic embedding 的设计
- **参考什么**:
  - DAG 结构的评分标准建模思路
  - 随机嵌入(stochastic embedding)处理评分不确定性的方法
  - 这些可以作为论文 Related Work 的对比分析素材
- **优先级**: 低。主要用于论文写作参考，不直接用于代码实现

### D.5 Baseline 复现需要的代码

#### 9. SSL-Rehab — 当前 SOTA baseline

```
仓库: https://gitlab.imt-atlantique.fr/i22kourb/ssl-rehab
注意: 这个在 GitLab 上，不在 GitHub
```

- **用途**: 当前 UI-PRMD/KiMoRe 上的 SOTA，是我们最主要的 baseline
- **参考什么**:
  - 自监督预训练的具体实现（渐进掩码 + LoRA 微调）
  - UI-PRMD 和 KiMoRe 的数据预处理方式和评估协议
  - **关键**: 确保我们的评估协议与它一致，否则对比不公平
- **复现优先级**: 高。如果无法复现，则引用论文中的数字

### D.6 汇总表：每个阶段需要下载什么

| 阶段 | 仓库 | 优先级 | 用途 |
|---|---|---|---|
| **P0** | ViTPose / easy_ViTPose | **必须** | 提取 Fitness-AQA 骨架 |
| **P0** | Fitness-AQA | **必须** | 数据集标注和评估协议 |
| **P1** | ST-GCN | **必须** | Backbone 代码 |
| **P2** | pytorch-softdtw-cuda | **必须** | A1 消融基线 |
| **P2** | CoRe | 推荐 | 成对训练框架参考 |
| **P2** | TPT | 推荐 | learnable query 设计参考 |
| **P3** | CoFInAl | 推荐 | 可学习原型设计参考 |
| **P3** | RICA² | 可选 | 评分建模参考 |
| **P4** | SSL-Rehab (GitLab) | **必须** | SOTA baseline 对比 |
| 工具 | tslearn | 推荐 | CPU 调试 Soft-DTW |

### D.7 建议的下载顺序

```
第一批（立刻下载，P0/P1 需要）:
  git clone https://github.com/JunkyByte/easy_ViTPose.git
  git clone https://github.com/ParitoshParmar/Fitness-AQA.git
  git clone https://github.com/yysijie/st-gcn.git

第二批（P2 开始前下载）:
  git clone https://github.com/Maghoumi/pytorch-softdtw-cuda.git
  git clone https://github.com/yuxumin/CoRe.git
  git clone https://github.com/baiyang4/aqa_tpt.git

第三批（P3 开始前下载）:
  git clone https://github.com/ZhouKanglei/CoFInAl_AQA.git
  git clone https://github.com/abrarmajeedi/rica2_aqa.git

第四批（P4 对比实验时下载）:
  git clone https://gitlab.imt-atlantique.fr/i22kourb/ssl-rehab.git

工具安装:
  pip install tslearn
  pip install easy-vitpose  # 或从源码安装
```
