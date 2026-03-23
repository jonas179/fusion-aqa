# KinECL-Lite 最终共识版执行文档（2026-03-16）

> 基于：Claude KinECL 原方案 + Codex 评估重构 + Claude 回应
> 状态：双方共识锁定，可直接执行

---

## 1. 最终方案定义

### 1.1 一句话

在现有 GCN backbone 上叠加**运动学双流编码**和**错误类型感知对比学习**，
用两个有文献空白支撑的方法创新替代当前偏薄的 AAJG+双模式方案。

### 1.2 创新结构（两主一辅）

| 级别 | 创新点 | 论文角色 |
|---|---|---|
| **主创新1** | 坐标-运动学双流融合 | 方法章节 3.2，架构图核心 |
| **主创新2** | 多标签错误类型感知 SupCon | 方法章节 3.3，训练策略核心 |
| 辅创新3 | 错误原型辅助正则+可视化 | 方法章节 3.4（过 gate 再升格） |
| 系统贡献 | 双模式检测 + 证据一致性 | 方法章节 3.5（保留不变） |

### 1.3 保底方案

如果 KinECL-Lite 全部不 work → 回退到 Joint-Dynamic + 双模式 + 证据一致性。
这个保底已有 3-seed 数据，随时可写论文。

---

## 2. 已修正的设计问题（来自 Codex 评估）

| 问题 | 原方案 | 修正后 |
|---|---|---|
| 原型是单标签 softmax | `softmax(-d(f,p_k))` | 改为每类独立二元判别，或先降级为辅助 |
| 质量分数无标签 | "到正确原型距离=质量分数" | 删除，质量分数仅作迁移分析量 |
| 关节索引硬编码 33j | 用 MediaPipe 33j 编号 | 从 `joint_names` 自动映射，单元测试验证 |
| "没人做过"绝对化 | 多处写"完全空白" | 改为"在骨架AQA多标签错因设定下尚缺系统研究" |

---

## 3. 模块详细规格

### 3.1 运动学特征提取器（不学习，纯计算）

```python
class KinematicFeatureExtractor:
    """从骨架序列计算运动学特征，不含可学习参数"""

    def __init__(self, joint_names: list):
        # 从 joint_names 自动查找索引，不硬编码
        self.angle_triplets = self._build_angle_triplets(joint_names)
        self.symmetry_pairs = self._build_symmetry_pairs(joint_names)

    def _build_angle_triplets(self, names):
        """根据关节名称自动构建角度三元组"""
        triplets = {}
        # 示例：如果 names 中有 'left_hip', 'left_knee', 'left_ankle'
        # 则构建 ('left_hip', 'left_knee', 'left_ankle') 三元组
        mapping = {
            'left_knee_angle':  ('left_hip', 'left_knee', 'left_ankle'),
            'right_knee_angle': ('right_hip', 'right_knee', 'right_ankle'),
            'left_hip_angle':   ('left_shoulder', 'left_hip', 'left_knee'),
            'right_hip_angle':  ('right_shoulder', 'right_hip', 'right_knee'),
            'left_elbow_angle': ('left_shoulder', 'left_elbow', 'left_wrist'),
            'right_elbow_angle':('right_shoulder', 'right_elbow', 'right_wrist'),
            'left_shoulder_angle': ('left_elbow', 'left_shoulder', 'left_hip'),
            'right_shoulder_angle':('right_elbow', 'right_shoulder', 'right_hip'),
        }
        for name, (a, b, c) in mapping.items():
            if a in names and b in names and c in names:
                triplets[name] = (names.index(a), names.index(b), names.index(c))
        return triplets

    def forward(self, x):
        """
        x: [B, T, J, 3]
        返回: [B, T, K] 运动学特征
        """
        features = []

        # 1. 关节角度 [B, T, n_angles]
        for name, (i, j, k) in self.angle_triplets.items():
            v1 = x[:, :, i] - x[:, :, j]  # [B, T, 3]
            v2 = x[:, :, k] - x[:, :, j]  # [B, T, 3]
            cos = F.cosine_similarity(v1, v2, dim=-1)  # [B, T]
            angle = torch.acos(cos.clamp(-0.999, 0.999))  # [B, T]
            features.append(angle.unsqueeze(-1))

        # 2. 角速度 [B, T, n_angles]（角度的一阶差分）
        angles = torch.cat(features, dim=-1)  # [B, T, n_angles]
        ang_vel = torch.diff(angles, dim=1, prepend=angles[:, :1, :])
        features.append(ang_vel)

        # 3. 左右对称性 [B, T, n_pairs]
        for (li, ri) in self.symmetry_pairs:
            sym = torch.norm(x[:, :, li] - x[:, :, ri], dim=-1)
            features.append(sym.unsqueeze(-1))

        return torch.cat(features, dim=-1)  # [B, T, K_total]
```

**关键设计决策**：
- 从 `joint_names` 自动映射，不硬编码索引 → 兼容不同数据集
- 不含可学习参数 → 运动学特征是确定性的物理量
- 单元测试必须验证：每个 triplet 的索引在 [0, J) 范围内

### 3.2 运动学编码器（1D-CNN）

```python
class KinematicEncoder(nn.Module):
    """轻量 1D-CNN 编码运动学时序"""

    def __init__(self, in_channels, hidden=64, out_dim=128):
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(hidden, out_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, kin_feat):
        """
        kin_feat: [B, T, K] 运动学特征
        返回: [B, out_dim]
        """
        x = kin_feat.transpose(1, 2)  # [B, K, T]
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        x = self.conv3(x)  # [B, out_dim, T]
        x = self.pool(x).squeeze(-1)  # [B, out_dim]
        return x
```

### 3.3 双流自适应融合

```python
class DualStreamFusion(nn.Module):
    def __init__(self, dim=128):
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, 1),
            nn.Sigmoid()
        )

    def forward(self, f_coord, f_kin):
        """
        f_coord: [B, D] 坐标流特征
        f_kin:   [B, D] 运动学流特征
        返回:    [B, D] 融合特征
        """
        alpha = self.gate(torch.cat([f_coord, f_kin], dim=-1))
        return alpha * f_coord + (1 - alpha) * f_kin
```

### 3.4 多标签错误类型感知 SupCon Loss

```python
class MultiLabelSupConLoss(nn.Module):
    """
    多标签版本的 Supervised Contrastive Loss
    正样本定义：至少共享一个错误标签的样本对（选项B）
    """

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        features: [B, D] L2 归一化后的特征
        labels:   [B, C] 多标签二值矩阵（C=4 错误类型）
        """
        B = features.shape[0]
        device = features.device

        # 计算相似度矩阵
        sim = torch.mm(features, features.t()) / self.temperature  # [B, B]

        # 构建正样本 mask：至少共享一个标签
        # label_sim[i,j] = labels[i] 和 labels[j] 的交集大小
        label_sim = torch.mm(labels.float(), labels.float().t())  # [B, B]
        positive_mask = (label_sim > 0).float()  # 至少共享1个标签

        # 对角线排除（自身不算）
        self_mask = torch.eye(B, device=device)
        positive_mask = positive_mask * (1 - self_mask)

        # 全0标签（正确样本）之间也互为正样本
        correct_mask = (labels.sum(dim=1) == 0)  # [B]
        correct_pairs = correct_mask.unsqueeze(0).float() * correct_mask.unsqueeze(1).float()
        positive_mask = torch.clamp(positive_mask + correct_pairs * (1 - self_mask), max=1.0)

        # 负样本 = 所有非自身非正样本
        negative_mask = (1 - positive_mask) * (1 - self_mask)

        # 如果某样本没有正样本，跳过
        has_positive = positive_mask.sum(dim=1) > 0

        # SupCon loss
        exp_sim = torch.exp(sim) * (1 - self_mask)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / (positive_mask.sum(dim=1) + 1e-8)

        loss = -mean_log_prob_pos[has_positive].mean()
        return loss
```

### 3.5 错误原型辅助模块（辅创新，先不替换 BCE）

```python
class ErrorPrototypeRegularizer(nn.Module):
    """
    辅助正则：拉近同类样本到对应原型，推远不同类
    不替换 BCE 分类头，只作为额外 loss
    """

    def __init__(self, n_classes=5, dim=128):
        # 5 = 4 错误类型 + 1 正确
        self.prototypes = nn.Parameter(torch.randn(n_classes, dim) * 0.01)

    def init_from_features(self, features_per_class):
        """用各类样本特征均值初始化"""
        with torch.no_grad():
            for k, feats in enumerate(features_per_class):
                if len(feats) > 0:
                    self.prototypes[k] = feats.mean(dim=0)

    def forward(self, features, labels):
        """
        features: [B, D]
        labels: [B, C] 多标签
        返回: 原型正则损失 + 各样本到各原型的距离（用于可视化）
        """
        # 到各原型的距离
        dists = torch.cdist(features.unsqueeze(0), self.prototypes.unsqueeze(0)).squeeze(0)
        # dists: [B, n_classes]

        # 正则损失：有某错误的样本应该距对应原型近
        loss = 0.0
        # 错误类型 0-3 对应原型 0-3，正确对应原型 4
        for k in range(4):
            mask_pos = labels[:, k] > 0.5
            mask_neg = labels[:, k] < 0.5
            if mask_pos.any() and mask_neg.any():
                d_pos = dists[mask_pos, k].mean()
                d_neg = dists[mask_neg, k].mean()
                loss += F.relu(d_pos - d_neg + 0.5)  # margin=0.5

        # 正确样本距正确原型近
        correct_mask = labels.sum(dim=1) == 0
        if correct_mask.any():
            loss += dists[correct_mask, 4].mean() * 0.5

        return loss, dists
```

---

## 4. 模型集成方式（改动最小化）

在现有 `model.py` 的 `forward()` 中插入：

```python
# === 新增：运动学流 ===
if self.use_kinematic_stream:
    kin_feat = self.kin_extractor(x_raw)      # [B, T, K]
    f_kin = self.kin_encoder(kin_feat)          # [B, D]
    f_coord = global_feat                       # 现有 GCN 输出
    global_feat = self.dual_fusion(f_coord, f_kin)  # [B, D]
    # global_feat 替换后，后续所有 head 自动使用融合特征

# === 现有 violation_head 保持不变 ===
violation_logits = self.violation_head(global_feat, ...)

# === 新增：SupCon 特征（训练时） ===
if self.training and self.use_supcon:
    z = F.normalize(self.supcon_proj(global_feat), dim=-1)
    # z 传给 trainer 计算 SupCon loss

# === 新增：原型辅助（可选） ===
if self.use_prototype:
    proto_loss, proto_dists = self.proto_reg(global_feat, violation_labels)
```

**关键**：运动学流的输出替换 `global_feat`，后续所有 head（violation_head、score_head 等）自动使用融合特征，不需要改 head 代码。

---

## 5. 损失函数

```python
L_total = (
    1.0  * L_bce          # 现有 violation BCE（主任务，不变）
  + λ_sc * L_supcon       # 多标签 SupCon（新增）
  + λ_pt * L_proto        # 原型正则（新增，可选）
  + ...                   # 现有其他 loss（rank, kl 等保持不变）
)

推荐初始值：
  λ_sc = 0.3    # SupCon 权重（不要太大，避免主导训练）
  λ_pt = 0.1    # 原型正则权重（辅助，更小）
```

---

## 6. 配置文件模板

```yaml
# configs/kinecl_lite_base.yaml
# 基于 p3_fitness_explain_v2_dropzero.yaml 修改

model:
  # 现有配置保持不变
  ...

  # 新增：运动学流
  kinematic_stream:
    enabled: true
    encoder_hidden: 64
    encoder_out_dim: 128  # 和坐标流输出维度一致
    fusion_mode: "gate"   # gate / add / concat

  # 新增：SupCon
  supcon:
    enabled: true
    proj_dim: 64          # 投影到低维做对比
    temperature: 0.07
    positive_mode: "shared_any"  # shared_any / shared_all / jaccard

  # 新增：原型
  prototype:
    enabled: false        # Phase C 再开启
    n_classes: 5
    margin: 0.5
    init_from_data: true

training:
  loss_weights:
    violation: 1.0        # 不变
    supcon: 0.3           # 新增
    prototype: 0.1        # 新增（enabled=false 时不生效）
```

---

## 7. 实施时间线（修正版）

```
Phase A：先拿到可证明创新（3天）

  Day 1: 运动学特征提取器
    □ 实现 KinematicFeatureExtractor
    □ 从 joint_names 自动构建 angle_triplets 和 symmetry_pairs
    □ 单元测试：索引合法性 + 输出维度 + 数值范围
    □ 在训练集上跑一遍，打印特征统计（均值/方差/范围）

  Day 2: 运动学编码器 + 双流融合
    □ 实现 KinematicEncoder (1D-CNN)
    □ 实现 DualStreamFusion (gate)
    □ 接入 model.py
    □ 跑 B0 vs B1 (seed42, e20)
    Gate: B1 detect macro_f1 > B0 + 0.008

  Day 3: SupCon loss
    □ 实现 MultiLabelSupConLoss
    □ 实现 supcon_proj 投影头
    □ 修改 trainer 加入 SupCon loss
    □ 跑 B0 vs B2 (seed42, e20)
    □ 跑 B4 = B1 + B2 (seed42, e20)
    Gate: B2 或 B4 detect macro_f1 > B0 + 0.008

Phase B：消融矩阵（2天）

  Day 4: 融合策略 + 采样策略消融
    □ B1 的融合消融：gate vs add vs concat (各 seed42)
    □ B2 的采样消融：random vs shared_any vs shared_all (各 seed42)
    □ 运动学特征子集消融：角度only / 角度+速度 / 全量

  Day 5: 3-seed 验证
    □ 最优配置跑 3-seed (42, 43, 44)
    □ 汇总 overall + per-action + stable/detect 完整主表
    □ 和 P3 baseline 3-seed 对比

Phase C：原型模块（2天，可选）

  Day 6: 原型辅助正则
    □ 实现 ErrorPrototypeRegularizer
    □ 均值初始化
    □ 跑 B6 = B4 + prototype (seed42)
    Gate: B6 detect macro_f1 ≥ B4（不退化即保留）

  Day 7: 可视化
    □ t-SNE 特征空间可视化（按错误类型着色）
    □ baseline vs KinECL-Lite 的聚类对比
    □ 原型位置标注
    □ 运动学特征重要性分析
```

---

## 8. 通过/不通过标准

```
Gate A1 (Day 2): 双流 B1 vs B0
  通过: detect macro_f1 > B0 + 0.008
  不通过: 检查运动学特征质量；尝试 concat 融合；
          如果仍不通过 → 去掉运动学流，只做 SupCon

Gate A2 (Day 3): SupCon B2 vs B0
  通过: detect macro_f1 > B0 + 0.008
  不通过: 调 temperature (0.05/0.1/0.2)；
          尝试 shared_all 采样；
          如果仍不通过 → 去掉 SupCon，只做双流

Gate A3 (Day 3): 组合 B4 vs B0
  通过: detect macro_f1 > B0 + 0.015 (3-seed 均值)
  不通过: 保留有增益的单模块，去掉无增益的

Gate B (Day 5): 3-seed 最终验证
  通过: 最优配置 3-seed detect macro_f1 > P3 baseline 3-seed + 0.01
  不通过: 回退到 P3 baseline，KinECL-Lite 降级为附录消融

Gate C (Day 6): 原型模块
  通过: B6 detect macro_f1 ≥ B4（不退化）
  不通过: 原型仅用于可视化，不进正文方法章节
```

---

## 9. 消融实验完整矩阵

### 9.1 主消融（逐步叠加）

| # | 坐标流 | 运动学流 | SupCon | 原型 | 说明 |
|---|---|---|---|---|---|
| B0 | ✓ | × | × | × | P3 baseline |
| B1 | ✓ | ✓ | × | × | +双流 |
| B2 | ✓ | × | ✓ | × | +SupCon |
| B3 | ✓ | × | × | ✓ | +原型 |
| B4 | ✓ | ✓ | ✓ | × | 双流+SupCon |
| B5 | ✓ | ✓ | × | ✓ | 双流+原型 |
| B6 | ✓ | ✓ | ✓ | ✓ | Full |

### 9.2 融合策略消融（基于 B1）

| # | 融合方式 | 说明 |
|---|---|---|
| F1 | concat → Linear | 拼接降维 |
| F2 | add | 直接相加 |
| F3 | gate | 自适应门控（默认） |

### 9.3 对比采样策略消融（基于 B2）

| # | 正样本定义 | 说明 |
|---|---|---|
| S0 | 随机 | 标准 SimCLR 式 |
| S1 | shared_any | 至少共享1个错误标签（默认） |
| S2 | shared_all | 错误标签完全相同 |
| S3 | jaccard 加权 | 标签重叠度作为权重 |

### 9.4 运动学特征子集消融（基于 B1）

| # | 特征 | 维度 | 说明 |
|---|---|---|---|
| K1 | 仅角度 | 8 | 最基础 |
| K2 | 角度+角速度 | 16 | +动态信息 |
| K3 | 角度+角速度+对称性 | 20 | +左右对比 |
| K4 | 全量 | ~28 | 默认 |

---

## 10. 需要新增的文件清单

```
新增文件（给 Codex 实现）：

1. src/fusionaqa/modeling/kinematic_stream.py
   - KinematicFeatureExtractor  (~60行)
   - KinematicEncoder           (~30行)
   - DualStreamFusion           (~15行)

2. src/fusionaqa/losses/supcon.py
   - MultiLabelSupConLoss       (~50行)

3. src/fusionaqa/modeling/error_prototype.py
   - ErrorPrototypeRegularizer  (~40行)

4. configs/kinecl_lite_base.yaml
   - 基于 p3_fitness_explain_v2_dropzero.yaml

修改文件：

5. src/fusionaqa/modeling/model.py
   - forward() 中插入运动学流 + 融合  (~20行改动)
   - 加入 supcon_proj 投影头           (~5行)

6. src/fusionaqa/engine/trainer_aqa.py
   - 加入 SupCon loss 计算             (~10行)
   - 加入原型 loss 计算                (~5行)

总计：~235 行新代码 + ~40 行改动
```

---

## 11. 不要改的（明确边界）

```
不要改：
  - GraphTemporalEncoder 结构
  - violation_head 结构和 BCE loss
  - 数据加载 pipeline (datasets.py, manifest)
  - 评估脚本 (evaluate.py)
  - 双模式阈值校准逻辑
  - 任何与 DACA / 对齐相关的代码
  - score_head / rank_loss 等现有辅助任务
```
