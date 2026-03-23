# AdaptNet 改进实施方案：多几何特征 + Graph-Mamba 路线

> 2026-03-12

---

## 总体架构目标

用一条清晰的流水线替代当前 6 个注意力/门控模块的堆叠：

```
原始骨架 (B, 33, T, 2)
  │
  ▼ ① MultiGeometricEncoder（预处理层，无/极少可学习参数）
enriched (B, 33, T, ~12)
  │
  ▼ ② GraphMamba Spatial Block × N（替代 ST-GCN + JointAttention + JointSelection）
spatial_features (B, 33, T, D)
  │
  ▼ ③ 全局池化
global_features (B, T, D)
  │
  ▼ ④ Bidirectional Temporal Mamba × M（替代 Transformer + TSM + FFT + PATM）
temporal_features (B, T, D)
  │
  ├──→ ⑤ CycleContrastiveHead（仅训练时，辅助损失）
  │
  ▼ ⑥ DensityHead + [可选] BoundaryHead
density_map (B, T) → count = sum(density * valid_mask)
```

**被替代/移除的模块**：TimeAwareJointAttention, JointSelectionModule, 多尺度TSM,
MultiScaleFFTPeriodExtractor, TransformerEncoder, PeriodAdaptiveTemporalBlock,
SlidingWindowProcessor（Mamba 线性复杂度不再需要滑窗）

**保留的模块**：ComprehensiveSpatialAugmentation（训练增强）, DensityMapGenerator（回归头）,
BoundaryHead（可选辅助）, 全部损失函数和评估指标, 数据加载器, 训练框架

---

## 阶段 0：清理与基线建立（~1 周）

### 目标
- 移除 InfoGCN 双骨干的混乱状态
- 用干净的 ST-GCN + 当前模块跑出可复现的基线指标
- 这组数字将作为消融表中的第一行对照

### 具体任务

```
□ 0.1  config.yaml 中锁定 backbone.type='stgcn'
       移除所有 infogcn 相关的配置项和条件分支

□ 0.2  在 models/ 中标记或移除 infogcn_backbone.py
       确保 adaptnet_realistic_v2.py 中所有 InfoGCN 分支代码不会被触发

□ 0.3  实现两步骨架归一化（替代当前固定除以1280）
       - 平移归一化：减去根关节 (joint 0, pelvis)
       - 尺度归一化：除以躯干长度（肩中点到髋中点距离）
       放在 fitnessrep_loader.py 的数据加载阶段

□ 0.4  [可选] 实现不确定性加权多任务损失
       替代手动 loss weight 调参

□ 0.5  准备 RepCount 数据集的骨架提取
       - 下载 RepCount 原始视频
       - 参考 PoseRAC (github.com/MiracleDance/PoseRAC) 的提取脚本
       - 用 MediaPipe BlazePose 提取全帧 33 关节骨架 → .npy 文件
       - 适配 fitnessrep_loader.py 使其也能加载 RepCount 格式

□ 0.6  在 FitnessRep 上完整训练一轮（100 epochs）
       记录 MAE / OBO / RMSE 作为基线

□ 0.7  保存基线 checkpoint 和指标到 results/baseline/
```

### 验收标准（逐条检查，全部通过才可进入阶段 1）

```
[必须] ✅ config.yaml 中只有 stgcn 一个骨干选项
         验证方法：grep -r "infogcn" config.yaml → 无结果

[必须] ✅ 模型前向传播不触发任何 InfoGCN 代码路径
         验证方法：在 infogcn_backbone.py 的 forward() 开头加 raise，
                   训练不报错则通过

[必须] ✅ 骨架归一化后，所有样本的关节坐标均值在 0 附近、方差在 1 附近
         验证方法：遍历数据集打印统计量，确认无异常值（NaN、Inf）

[必须] ✅ 基线训练完整跑通 100 epochs，loss 收敛（最后 10 epochs loss 不再显著下降）
         验证方法：TensorBoard loss 曲线平稳

[必须] ✅ 记录以下基线数字并保存到 results/baseline/metrics.json：
         - MAE (越低越好)
         - OBO (越高越好，Off-by-One 准确率)
         - RMSE
         这些数字后续所有消融都以此为对照

[可选] ✅ RepCount 骨架提取完成，至少测试集 151 个视频的骨架 .npy 可用
         验证方法：ls RepCount_skeleton/test/ | wc -l >= 151
```

### 阶段 0 产出物
- `results/baseline/metrics.json` — 基线指标
- `results/baseline/best_model.pth` — 基线 checkpoint
- 清理后的 `config.yaml`
- [可选] RepCount 骨架数据目录

---

## 阶段 0.5：基线稳固与协议收敛（~3-5 天）

### 目标
- 在进入 GraphMamba 开发前，先固化一个可复现、可验收、可回滚的 ST-GCN 基线。
- 统一所有文档与脚本到“当前可运行主链路”，避免旧开关/旧术语造成误实验。

### 具体任务

```
□ 0.5.1 锁定运行环境
       - 固定 conda 环境：jtsps-net
       - 记录 Python / Torch / CUDA 版本到 results/baseline/env.txt

□ 0.5.2 固化两套对照配置（仅 ST-GCN 路线）
       - B0：joint_attention=false, scales=[1,2,4], mode=external_tsm
       - B1：joint_attention=true,  scales=[1,4,8], mode=external_tsm（对齐历史 33 轮好结果）

□ 0.5.3 对 B0/B1 各跑 3 个随机种子（建议 100 epochs）
       - 固定 batch/lr/weight_decay
       - 保存每次 run 的 config_yaml、metrics csv、best checkpoint

□ 0.5.4 生成 Stage0.5 基线汇总
       - 保存到 results/baseline/stage05_summary.json
       - 字段至少包含：配置名、seed、MAE、Rel-MAE、OBO3、RMSE、best_epoch
       - 明确“后续阶段唯一 baseline 配置”

□ 0.5.5 收敛实验协议文档
       - 所有协议文档仅保留当前主链路可用模块（joint_attention / external_tsm / boundary）
       - 删除或标记旧 InfoGCN/PATM/JointSelection 消融脚本为历史路径

□ 0.5.6 冒烟验收
       - train_v2.py / test_v2.py 各跑通一次
       - test_v2.py 产出 aux_diagnostics.csv（用于后续解释性与鲁棒性分析）
```

### 验收标准（逐条检查，全部通过才可进入阶段 1）

```
[必须] ✅ 运行环境固定且已记录（jtsps-net）

[必须] ✅ B0/B1 的 3-seed 结果齐全（共 6 次完整训练）

[必须] ✅ 形成 stage05_summary.json，且“后续唯一 baseline”已写明

[必须] ✅ results/baseline/ 下存在：
         - metrics.json（或 stage05_summary.json）
         - best_model*.pth
         - normalization_stats.json

[必须] ✅ 主链路文档与脚本不再指导用户开启不可用模块
         （InfoGCN/JointSelection/PATM 不应出现在“当前实验步骤”里）
```

### 阶段 0.5 产出物
- `results/baseline/stage05_summary.json` — 基线多种子汇总
- `results/baseline/env.txt` — 环境版本快照
- 更新后的协议文档（模块消融 / 多尺度证据 / 鲁棒性）
- 统一后的配置生成脚本（仅当前主链路）

---

## 阶段 1：多几何特征编码（~1 周）

### 目标
- 将输入从原始坐标 (x,y) 扩展为多几何特征 (~12维)
- 验证特征工程带来的性能提升
- 这一步不改模型架构，只改输入

### 1.1 MultiGeometricEncoder 设计

```python
class MultiGeometricEncoder(nn.Module):
    """
    位置：数据进入模型的第一层
    输入：skeleton (B, J, T, 2)    -- 原始 x,y 坐标
    输出：features (B, J, T, D_in) -- D_in ≈ 12

    注意：大部分计算是确定性的（无可学习参数），
    只有角度编码部分可能需要少量线性层
    """
```

**特征通道明细**：

| 通道 | 维度 | 计算方式 | 物理意义 |
|------|------|---------|---------|
| 相对坐标 | 2 | `x - x_pelvis` | 消除全局位移 |
| 速度 | 2 | `x[t] - x[t-1]` | 运动方向和速率 |
| 加速度 | 2 | `v[t] - v[t-1]` | 运动变化率，周期峰谷敏感 |
| 骨向量 | 2 | `x_child - x_parent` | 肢体朝向，视角部分不变 |
| 骨长度 | 1 | `‖bone‖` | 尺度信息 |
| 关节角余弦 | 1 | `cos(∠ABC)` | 视角旋转不变量 |
| 运动幅度 | 1 | `‖velocity‖` | 标量速率 |
| 合计 | ~11 | | |

**MediaPipe 33 关节的骨连接和角度定义**：

```python
# 骨连接（parent → child），参考 MediaPipe Pose Landmark
BONE_PAIRS = [
    (0, 1), (1, 2), (2, 3), (3, 7),     # 头部
    (0, 4), (4, 5), (5, 6), (6, 8),     # 头部
    (11, 13), (13, 15),                   # 左臂
    (12, 14), (14, 16),                   # 右臂
    (11, 23), (12, 24),                   # 躯干
    (23, 25), (25, 27), (27, 29),        # 左腿
    (24, 26), (26, 28), (28, 30),        # 右腿
    (11, 12), (23, 24),                   # 肩连线、髋连线
    # ... 可根据需要补全
]

# 关键角度三元组 (A, B, C) → 计算 ∠ABC
ANGLE_TRIPLETS = [
    (11, 13, 15),  # 左肘角
    (12, 14, 16),  # 右肘角
    (23, 25, 27),  # 左膝角
    (24, 26, 28),  # 右膝角
    (13, 11, 23),  # 左肩-躯干角
    (14, 12, 24),  # 右肩-躯干角
    (25, 23, 24),  # 左髋角
    (26, 24, 23),  # 右髋角
]
```

### 1.2 接入方式

```python
# adaptnet_realistic_v2.py 中 CoreNetwork.__init__
self.geo_encoder = MultiGeometricEncoder(num_joints=33)

# CoreNetwork.forward 开头
# skeleton: (B, 33, T, 2)
features = self.geo_encoder(skeleton)  # (B, 33, T, ~12)
gcn_out = self.stgcn(features)         # ST-GCN 输入通道从 2 改为 ~12
```

### 1.3 ST-GCN 适配

只需修改 `graph_conv.py` 中 SpatioTemporalGCN 的输入通道：

```python
# 原来
self.spatial_conv = nn.Conv2d(2, hidden_dim, kernel_size=(1,1))
# 改为
self.spatial_conv = nn.Conv2d(D_in, hidden_dim, kernel_size=(1,1))  # D_in=12
```

### 1.4 消融实验

| 配置 | 输入 | MAE | OBO |
|------|------|-----|-----|
| 基线 | (x, y) 2维 | 阶段0结果 | |
| +相对坐标+速度 | 6维 | | |
| +加速度+骨向量 | 10维 | | |
| 完整多几何 | ~12维 | | |

### 验收标准（逐条检查，全部通过才可进入阶段 2）

```
[必须] ✅ MultiGeometricEncoder 输出形状正确
         验证方法：单元测试 — 输入 (2, 33, 100, 2)，输出 (2, 33, 100, D_in)
         D_in 在 10-14 范围内

[必须] ✅ 特征计算无 NaN/Inf
         验证方法：对整个训练集跑一遍 encoder，断言无异常值
         特别注意：骨长度为 0 时的除零保护、角度计算的数值稳定性

[必须] ✅ 速度和加速度在序列边界正确处理
         验证方法：检查 t=0 时速度/加速度的填充策略（建议零填充或复制第一帧）

[必须] ✅ ST-GCN 输入通道从 2 改为 D_in 后训练正常收敛
         验证方法：训练 100 epochs，loss 收敛曲线与基线形状类似

[必须] ✅ 完整多几何特征版本的 MAE 低于阶段 0 基线
         验证方法：对比 results/baseline/metrics.json 和新结果
         如果 MAE 反而上升 → 排查特征归一化问题后重训，
         仍无改善则只保留有效特征子集继续

[建议] ✅ 完成特征通道消融（至少 3 组：坐标、+运动、+几何）
         记录到 results/geo_features/ablation.json
```

### 阶段 1 产出物
- `models/geo_encoder.py` — MultiGeometricEncoder 模块
- `results/geo_features/metrics.json` — 各配置指标
- `results/geo_features/ablation.json` — 特征通道消融结果
- 确定最终采用的特征通道组合

---

## 阶段 2：Graph-Mamba 核心实现（~2-3 周）

### 目标
- 用 GraphMamba + TemporalMamba 替代当前全部中间模块
- 这是论文的核心创新

### 2.1 新建文件结构

```
models/
├── graph_mamba.py          # 新增：GraphMamba Spatial Block
├── temporal_mamba.py       # 新增：Bidirectional Temporal Mamba
├── adaptnet_mamba.py       # 新增：新的主模型（替代 adaptnet_realistic_v2.py）
├── geo_encoder.py          # 新增：MultiGeometricEncoder（阶段1已实现）
├── graph_conv.py           # 保留：用于基线对比
├── period_attention_modules.py  # 保留 DensityMapGenerator 和 Augmentation
└── ...
```

### 2.2 GraphMamba Spatial Block

**核心思想**：对每个时间步，按骨架拓扑顺序扫描 33 个关节，用 Mamba 的选择性状态空间实现关节间的信息传播。

```python
class GraphMambaSpatialBlock(nn.Module):
    """
    用 Mamba SSM 沿骨架图拓扑扫描关节。

    与 GCN 的区别：
    - GCN: 每个关节只聚合直接邻居 → 需要多层才能获得全局感受野
    - GraphMamba: 一次扫描即可建立全局关节依赖 + 选择性遗忘无关关节

    与 JointAttention 的区别：
    - Attention: O(J²) 全连接 → 所有关节对等参与
    - Mamba: O(J) 选择性扫描 → 自动学习保留/遗忘

    参考实现：Graph-Mamba (bowang-lab) + ActionMamba
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,    # SSM 状态维度
            d_conv=d_conv,      # 局部卷积宽度
            expand=expand,      # 内部扩展因子
        )
        # 骨架拓扑扫描顺序（BFS/DFS从pelvis出发）
        self.register_buffer('scan_order', self._build_scan_order())
        self.register_buffer('reverse_order', self._build_reverse_order())

    def _build_scan_order(self):
        """
        按骨架拓扑的 BFS 顺序生成关节扫描序列。
        这确保相邻关节在序列中也相邻，让 Mamba 的局部卷积有效。

        MediaPipe 33 关节从 pelvis(0) 出发的 BFS 顺序示例：
        [0, 11, 12, 23, 24, 13, 14, 25, 26, 15, 16, 27, 28, ...]
        """
        # 需要根据 MediaPipe 邻接关系实现 BFS
        ...

    def forward(self, x):
        """
        x: (B, J, T, D) — 关节特征
        输出: (B, J, T, D)
        """
        B, J, T, D = x.shape

        # 重排为 (B*T, J, D) — 每个时间步独立处理关节
        x = x.permute(0, 2, 1, 3).reshape(B * T, J, D)

        # 按拓扑顺序重排关节
        x = x[:, self.scan_order, :]

        # Mamba 扫描（输入需要 (B, L, D) 格式）
        x = self.norm(x)
        x = self.mamba(x)

        # 恢复原始关节顺序
        x = x[:, self.reverse_order, :]

        # 恢复形状 (B, J, T, D)
        x = x.reshape(B, T, J, D).permute(0, 2, 1, 3)

        return x
```

**双向扫描增强**（可选但推荐）：

```python
class BidirectionalGraphMamba(nn.Module):
    """
    正向扫描：从躯干→四肢（中心→末端）
    反向扫描：从四肢→躯干（末端→中心）
    融合两个方向的信息
    """
    def __init__(self, d_model, **kwargs):
        self.forward_mamba = GraphMambaSpatialBlock(d_model, **kwargs)
        self.backward_mamba = GraphMambaSpatialBlock(d_model, **kwargs)
        self.fusion = nn.Linear(d_model * 2, d_model)

    def forward(self, x):
        fwd = self.forward_mamba(x)
        bwd = self.backward_mamba(x.flip(dims=[1]))  # 反转关节顺序
        bwd = bwd.flip(dims=[1])  # 翻转回来
        return self.fusion(torch.cat([fwd, bwd], dim=-1))
```

### 2.3 Bidirectional Temporal Mamba

**核心思想**：沿时间轴双向扫描，捕捉长程周期依赖。

```python
class BidirectionalTemporalMamba(nn.Module):
    """
    替代 TransformerEncoder + PATM。

    为什么双向：
    - 前向 SSM：捕捉因果依赖（"前面做了几个"）
    - 后向 SSM：补充未来上下文（"后面还有几个"）
    - 重复计数是离线任务（拿到完整视频再计），双向合理

    周期自适应如何实现：
    - Mamba 的 Δ (step size) 由输入决定
    - 快速动作 → 输入变化快 → Δ 自适应调整
    - 慢速动作 → 输入变化慢 → Δ 自适应调整
    - 无需显式的 PATM 膨胀率门控

    参考实现：VideoMamba 的双向扫描策略
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                'norm': nn.LayerNorm(d_model),
                'fwd_mamba': Mamba(d_model, d_state, d_conv, expand),
                'bwd_mamba': Mamba(d_model, d_state, d_conv, expand),
                'fusion': nn.Linear(d_model * 2, d_model),
                'ffn': nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(d_model * 4, d_model),
                    nn.Dropout(0.1),
                ),
                'ffn_norm': nn.LayerNorm(d_model),
            }))

    def forward(self, x):
        """
        x: (B, T, D)
        输出: (B, T, D)
        """
        for layer in self.layers:
            # 双向 Mamba
            normed = layer['norm'](x)
            fwd_out = layer['fwd_mamba'](normed)
            bwd_out = layer['bwd_mamba'](normed.flip(dims=[1])).flip(dims=[1])
            mamba_out = layer['fusion'](torch.cat([fwd_out, bwd_out], dim=-1))
            x = x + mamba_out  # 残差

            # FFN
            x = x + layer['ffn'](layer['ffn_norm'](x))

        return x
```

### 2.4 主模型整合

```python
class AdaptNetMamba(nn.Module):
    """
    完整模型，替代 AdaptNetRealistic。

    对比：
    - AdaptNetRealistic: 6个注意力/门控 + 滑窗 ≈ 1100行
    - AdaptNetMamba: 2个Mamba块 + 解码头 ≈ 200-300行
    """
    def __init__(self, config):
        super().__init__()
        d_model = config.get('d_model', 64)

        # ① 多几何特征编码
        self.geo_encoder = MultiGeometricEncoder(num_joints=33)
        d_input = self.geo_encoder.output_dim  # ~12

        # ② 输入投影
        self.input_proj = nn.Linear(d_input, d_model)

        # ③ 空间建模：GraphMamba
        self.spatial_blocks = nn.ModuleList([
            BidirectionalGraphMamba(d_model, d_state=16, d_conv=4, expand=2)
            for _ in range(config.get('num_spatial_layers', 2))
        ])

        # ④ 全局池化（关节维度）
        # 无参数，forward 中 mean(dim=1)

        # ⑤ 时序建模：Bidirectional Temporal Mamba
        self.temporal_mamba = BidirectionalTemporalMamba(
            d_model=d_model,
            d_state=16,
            d_conv=4,
            expand=2,
            num_layers=config.get('num_temporal_layers', 4)
        )

        # ⑥ 输出头
        self.density_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.ReLU(),  # 密度非负
        )

        # [可选] 边界辅助头
        if config.get('enable_boundary', False):
            self.boundary_head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 2),  # start, end
            )

        # [可选] 数据增强
        if config.get('enable_augmentation', True):
            self.augmentation = ComprehensiveSpatialAugmentation(...)

    def forward(self, skeleton, density_gt=None, training=False):
        """
        skeleton: (B, 33, T, 2)

        直接处理完整序列，无需滑窗！
        """
        B, J, T, C = skeleton.shape

        # 增强（训练时）
        if training and hasattr(self, 'augmentation'):
            skeleton, density_gt = self.augmentation(skeleton, density_gt)

        # ① 多几何特征
        features = self.geo_encoder(skeleton)  # (B, 33, T, ~12)

        # ② 投影到模型维度
        features = self.input_proj(features)  # (B, 33, T, D)

        # ③ 空间建模
        for block in self.spatial_blocks:
            features = block(features)  # (B, 33, T, D)

        # ④ 全局池化
        global_feat = features.mean(dim=1)  # (B, T, D)

        # ⑤ 时序建模
        temporal_feat = self.temporal_mamba(global_feat)  # (B, T, D)

        # ⑥ 密度回归
        density = self.density_head(temporal_feat).squeeze(-1)  # (B, T)

        outputs = {'density': density}

        if hasattr(self, 'boundary_head'):
            outputs['boundary'] = self.boundary_head(temporal_feat)  # (B, T, 2)

        # 用于周期对比学习的中间特征
        outputs['temporal_features'] = temporal_feat  # (B, T, D)

        return outputs
```

### 2.5 训练适配

`train_v2.py` 中需要修改的部分：

```python
# 模型创建
if config['model']['type'] == 'mamba':
    model = AdaptNetMamba(config['model'])
else:
    model = AdaptNetRealistic(config['model'])  # 旧模型，保留做对比

# 前向传播：不再需要 _forward_with_lengths 中的滑窗逻辑
# AdaptNetMamba 直接处理变长序列
# 但仍需逐样本裁到真实长度再前向
```

### 2.6 消融实验矩阵

| 配置 | 空间建模 | 时序建模 | 输入 | 参数量 | MAE | OBO |
|------|---------|---------|------|--------|-----|-----|
| 基线 | ST-GCN + Attn×2 | Transformer + PATM | (x,y) | ? | | |
| A | ST-GCN | Transformer | 多几何 | ? | | |
| B | GraphMamba | Transformer | 多几何 | ? | | |
| C | ST-GCN | TemporalMamba | 多几何 | ? | | |
| **D (完整)** | **GraphMamba** | **TemporalMamba** | **多几何** | ? | | |

### 验收标准（逐条检查，全部通过才可进入阶段 3）

```
=== 环境与编译 ===

[必须] ✅ mamba-ssm 安装成功，可正常 import
         验证方法：python -c "from mamba_ssm import Mamba; m = Mamba(d_model=64, d_state=16, d_conv=4, expand=2); print(m)"
         失败应对：使用纯 PyTorch 的 Mamba minimal 实现替代

=== 模块正确性 ===

[必须] ✅ GraphMambaSpatialBlock 输入输出形状正确
         验证方法：x = torch.randn(2, 33, 100, 64)
                   out = block(x)
                   assert out.shape == (2, 33, 100, 64)

[必须] ✅ BidirectionalTemporalMamba 输入输出形状正确
         验证方法：x = torch.randn(2, 200, 64)
                   out = temporal_mamba(x)
                   assert out.shape == (2, 200, 64)

[必须] ✅ 骨架拓扑扫描顺序正确（BFS 从 pelvis 出发）
         验证方法：打印 scan_order，人工确认相邻关节在序列中相邻
                   例如：pelvis → 左髋 → 右髋 → 左肩 → 右肩 → ...

[必须] ✅ AdaptNetMamba 端到端前向传播无报错
         验证方法：skeleton = torch.randn(2, 33, 150, 2)
                   outputs = model(skeleton)
                   assert 'density' in outputs
                   assert outputs['density'].shape == (2, 150)

[必须] ✅ 变长序列处理正确（不同样本长度不同）
         验证方法：用 valid_mask 截断后的 density 积分与 GT count 在同一量级

=== 训练稳定性 ===

[必须] ✅ 完整训练 100 epochs 无梯度爆炸/消失
         验证方法：TensorBoard 监控梯度范数，应在 0.01-10 范围内
         失败应对：调低 learning_rate 或增大 grad_clip

[必须] ✅ 训练 loss 收敛
         验证方法：最后 20 epochs 的 loss 标准差 < 前 20 epochs 的 1/3

=== 性能指标 ===

[必须] ✅ 配置 D（完整 GraphMamba）的 MAE 低于阶段 0 基线
         验证方法：对比 results/baseline/metrics.json
         如果 MAE 更高 → 检查以下项后重训：
           1. 学习率是否需要调整（Mamba 可能需要更低的 lr）
           2. num_temporal_layers 是否过多（尝试 2 层）
           3. 是否需要更强的正则化

[建议] ✅ 完整消融矩阵 5 组实验（基线 + A/B/C/D）全部跑完
         配置 B vs A → 验证 GraphMamba 空间建模的贡献
         配置 C vs A → 验证 TemporalMamba 时序建模的贡献
         配置 D vs B/C → 验证两者组合的效果

[建议] ✅ 推理速度测量
         验证方法：对 100 个样本计时取平均
         预期：GraphMamba 比 ST-GCN+Attention 更快（无 O(J²) 和 O(T²)）

[建议] ✅ 参数量统计
         验证方法：sum(p.numel() for p in model.parameters())
         预期：与基线在同一量级（不应超过 2 倍）
```

### 阶段 2 产出物
- `models/graph_mamba.py` — GraphMamba Spatial Block
- `models/temporal_mamba.py` — Bidirectional Temporal Mamba
- `models/adaptnet_mamba.py` — 新主模型
- `results/graph_mamba/metrics.json` — 配置 D 指标
- `results/graph_mamba/ablation.json` — 消融矩阵 A/B/C/D 全部指标
- `results/graph_mamba/speed_comparison.json` — 推理速度对比

---

## 阶段 3：周期对比学习（~1 周）

### 目标
- 添加周期级对比学习作为辅助训练信号
- 增强特征空间的周期结构性

### 3.1 CycleContrastiveHead

```python
class CycleContrastiveHead(nn.Module):
    """
    位置：接在 temporal_features 之后
    训练时使用，推理时丢弃（零额外开销）

    输入：
      - temporal_features: (B, T, D) 来自 TemporalMamba 的输出
      - boundary_map: (B, T, 2) 来自数据加载器的边界标注
      - valid_mask: (B, T)

    输出：
      - L_CCL: 标量对比损失
    """
    def __init__(self, d_model, proj_dim=64, temperature=0.1):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, proj_dim),
        )
        self.temperature = temperature

    def forward(self, temporal_features, cycle_pairs, valid_mask):
        """
        cycle_pairs: list[list[tuple]] — 每个样本的周期起止对
                     e.g., [[(10,30), (35,55), (60,78)], ...]
        """
        # 1. 投影到对比空间
        z = self.projector(temporal_features)  # (B, T, proj_dim)
        z = F.normalize(z, dim=-1)  # L2 归一化

        # 2. 对每个样本，提取周期级表示
        all_cycle_reprs = []
        all_bg_reprs = []
        cycle_sample_ids = []

        for b in range(B):
            pairs = cycle_pairs[b]
            mask = valid_mask[b]  # (T,)

            for (s, e) in pairs:
                cycle_repr = z[b, s:e+1].mean(dim=0)  # (proj_dim,)
                all_cycle_reprs.append(cycle_repr)
                cycle_sample_ids.append(b)

            # 背景帧：不在任何周期内的有效帧
            bg_mask = mask.clone()
            for (s, e) in pairs:
                bg_mask[s:e+1] = 0
            if bg_mask.sum() > 0:
                bg_repr = z[b, bg_mask.bool()].mean(dim=0)
                all_bg_reprs.append(bg_repr)

        if len(all_cycle_reprs) < 2:
            return torch.tensor(0.0, device=z.device)

        cycle_reprs = torch.stack(all_cycle_reprs)  # (N_cycles, proj_dim)

        # 3. InfoNCE 损失
        #    正样本：同一视频的不同周期
        #    负样本：不同视频的周期 + 背景帧
        loss = self._info_nce(cycle_reprs, cycle_sample_ids, all_bg_reprs)

        return loss

    def _info_nce(self, cycle_reprs, sample_ids, bg_reprs):
        """标准 InfoNCE 实现"""
        N = len(cycle_reprs)
        sim_matrix = torch.matmul(cycle_reprs, cycle_reprs.T) / self.temperature

        # 正样本掩码：同一视频的周期对
        sample_ids = torch.tensor(sample_ids, device=cycle_reprs.device)
        pos_mask = (sample_ids.unsqueeze(0) == sample_ids.unsqueeze(1))
        pos_mask.fill_diagonal_(False)  # 排除自身

        # 如果有背景负样本，加入相似度矩阵
        if bg_reprs:
            bg_tensor = torch.stack(bg_reprs)  # (N_bg, proj_dim)
            bg_sim = torch.matmul(cycle_reprs, bg_tensor.T) / self.temperature
            sim_matrix = torch.cat([sim_matrix, bg_sim], dim=1)

        # 对每个锚点，取正样本对中的一个
        loss = 0
        count = 0
        for i in range(N):
            pos_indices = pos_mask[i].nonzero(as_tuple=True)[0]
            if len(pos_indices) == 0:
                continue
            for j in pos_indices:
                numerator = sim_matrix[i, j]
                # 分母：所有非自身的样本
                denominator = sim_matrix[i].clone()
                denominator[i] = float('-inf')  # 排除自身
                loss -= numerator - torch.logsumexp(denominator, dim=0)
                count += 1

        return loss / max(count, 1)
```

### 3.2 接入训练循环

```python
# train_v2.py 中

# 初始化
ccl_head = CycleContrastiveHead(d_model=64, proj_dim=64, temperature=0.1)
ccl_weight = 0.1  # 可调

# 训练循环中
outputs = model(skeleton, training=True)
density_pred = outputs['density']
temporal_feat = outputs['temporal_features']

# 主损失
loss_density = criterion_density(density_pred, density_gt, valid_mask)
loss_count = criterion_count(pred_count, gt_count)

# 周期对比损失（需要从 boundary_map 中提取 cycle_pairs）
cycle_pairs = extract_cycle_pairs_from_boundary(boundary_map)  # 工具函数
loss_ccl = ccl_head(temporal_feat, cycle_pairs, valid_mask)

# 总损失
total_loss = loss_density + loss_count + ccl_weight * loss_ccl
```

### 3.3 cycle_pairs 的提取

```python
def extract_cycle_pairs_from_boundary(boundary_map, threshold=0.3):
    """
    从 boundary_map (B, T, 2) 提取周期起止对。

    boundary_map[:,:,0] 是 start 峰值
    boundary_map[:,:,1] 是 end 峰值

    这个函数已经在 train_v2.py 中有类似逻辑（提取 period_target），
    可以复用。
    """
    B, T, _ = boundary_map.shape
    all_pairs = []
    for b in range(B):
        starts = find_peaks(boundary_map[b, :, 0], threshold)
        ends = find_peaks(boundary_map[b, :, 1], threshold)
        pairs = match_starts_ends(starts, ends)
        all_pairs.append(pairs)
    return all_pairs
```

### 3.4 消融

| 配置 | L_CCL | MAE | OBO | 备注 |
|------|-------|-----|-----|------|
| GraphMamba (阶段2) | 无 | | | |
| + CCL (τ=0.1) | 有 | | | |
| + CCL (τ=0.07) | 有 | | | 调温度 |
| + CCL (λ=0.05) | 有 | | | 调权重 |
| + CCL (λ=0.2) | 有 | | | 调权重 |

### 验收标准（逐条检查，全部通过才可进入论文撰写/阶段 4）

```
=== 模块正确性 ===

[必须] ✅ CycleContrastiveHead 输出有效损失值
         验证方法：loss_ccl = ccl_head(temporal_feat, cycle_pairs, valid_mask)
                   assert not torch.isnan(loss_ccl)
                   assert loss_ccl > 0  (InfoNCE 损失应为正值)

[必须] ✅ cycle_pairs 从 boundary_map 提取正确
         验证方法：对 5 个样本人工检查提取的 (start, end) 对
                   与 boundary_map 可视化峰值位置一致

[必须] ✅ 每个 batch 中至少有 2 个周期用于对比（否则返回 0 损失）
         验证方法：打印训练过程中有效 CCL 计算的 batch 比例，应 > 90%

=== 训练稳定性 ===

[必须] ✅ 加入 CCL 后训练仍然稳定收敛
         验证方法：总 loss 和 density loss 不因 CCL 引入而发散
         失败应对：降低 ccl_weight（从 0.1 降到 0.01）

[必须] ✅ CCL 损失本身在训练过程中下降
         验证方法：TensorBoard 中 loss_ccl 曲线整体呈下降趋势
         如果 CCL 损失不下降 → 检查正负样本采样是否正确

=== 性能指标 ===

[必须] ✅ 最佳 CCL 配置的 MAE ≤ 阶段 2 无 CCL 版本
         验证方法：对比 results/graph_mamba/metrics.json 和 results/ccl/metrics.json
         如果所有 CCL 配置都未改善 → CCL 作为"可选增强"在论文中弱化处理，
         不作为核心贡献，主要贡献仍是 GraphMamba

[建议] ✅ t-SNE 可视化特征空间
         验证方法：用测试集的 temporal_features，
                   按 "周期帧" vs "背景帧" 着色做 t-SNE
                   有 CCL 的版本应显示更清晰的聚类分离
         输出：results/ccl/tsne_with_ccl.png, tsne_without_ccl.png

[建议] ✅ 分桶分析（如果 RepCount 数据可用）
         快/慢周期、连续/中断视频上分别报告 MAE
         检查 CCL 是否在特定场景（如连续动作）上改善更大
```

### 阶段 3 产出物
- `models/cycle_contrastive.py` — CycleContrastiveHead 模块
- `utils/losses.py` 中新增 CCL 损失接入
- `results/ccl/metrics.json` — 各 CCL 配置指标
- `results/ccl/tsne_*.png` — 特征空间可视化
- 确定最佳 CCL 超参数组合（τ, λ）

---

## 阶段 4（可选）：论文实验补全与 AQA 扩展

### 4a. 论文实验补全

```
□ 4a.1  在 RepCount 上跑完整实验（与 SSTRAC、PoseRAC、TransRAC 对比）
□ 4a.2  [可选] 在 Fit3D 上跑实验（3D 骨架场景，验证方法上限）
□ 4a.3  完整消融总表（基线 → +多几何 → +GraphMamba → +CCL）
□ 4a.4  可视化分析：
        - 密度图预测 vs GT 对比
        - GraphMamba 的关节信息流分析（哪些关节的状态被保留/遗忘）
        - 长视频 vs 短视频性能对比（验证无滑窗的优势）
□ 4a.5  计算效率对比表（FLOPs、参数量、推理时间）
```

### 4b. AQA 扩展（后续论文）

此阶段在计数论文主体完成后进行，详见改进方案文档中的方案五。

核心接口：从 `temporal_features` 中按周期边界池化出逐周期表示，
接 CycleQualityHead 进行质量评分。

### 阶段 4 验收标准

```
[必须] ✅ RepCount 测试集上报告 MAE / OBO，且与 SSTRAC 等方法可比较
         （使用相同的数据划分和评估协议）

[必须] ✅ 完整消融表至少包含 5 行：
         基线 | +多几何 | +GraphMamba | +TemporalMamba | +CCL

[建议] ✅ 至少 3 组可视化案例（简单/中等/困难视频）
```

---

## 数据集方案

### 推荐数据组合

| 用途 | 数据集 | 规模 | 骨架来源 | 获取方式 |
|------|--------|------|---------|---------|
| **主评测** | RepCount | 638视频 | 自己用 MediaPipe 提取 | 视频: [svip-lab](https://svip-lab.github.io/dataset/RepCount_dataset.html)；提取脚本参考 PoseRAC |
| **辅助评测** | Fit3D | 631序列, 72.8万帧 | 原生 MoCap 3D 骨架 | [fit3d.imar.ro](https://fit3d.imar.ro/) |
| **可选预训练** | InfiniteRep | 1000合成视频 | 原生 17 关节 COCO | [Infinity AI](https://marketplace.infinity.ai/products/fitness-basic-dataset) |
| **开发调试** | FitnessRep (当前) | ~300样本 | 已有 | 当前项目目录 |

### 为什么用 RepCount 而不是 FitnessRep 作为主评测？

- SSTRAC、PoseRAC、GMFL-Net 都在 RepCount 上报告结果，**有直接可比的数字**
- FitnessRep 不公开，审稿人无法验证

### RepCount 骨架提取方案

```bash
# 1. 下载 RepCount 视频（从 svip-lab 获取）

# 2. 用 PoseRAC 的脚本提取（推荐，已验证可用）
git clone https://github.com/MiracleDance/PoseRAC.git
# 参考其 pose extraction 脚本，输出 BlazePose 33 关节

# 3. 或者用 Joint-Based PoseRAC 的脚本（额外输出关节角度）
git clone https://github.com/DanielC-MST/RepCount-Using-Skeleton-Information.git
# 运行 pre_test_angles.py 提取坐标 + 5 个关节角度

# 4. 将提取结果保存为 .npy 格式：(T, 33, 2) 或 (T, 33, 3)
#    适配 fitnessrep_loader.py 使其也能加载 RepCount 格式
```

### SSTRAC 的做法（参考）

SSTRAC 从 RepCount 视频中用抗遮挡姿态估计器提取 2D 骨架，
然后加了一步**缺损骨架重建**预处理来处理遮挡问题。
这说明 RepCount 虽然有遮挡视频，但通过重建可以使用。

### Fit3D 的优势

- 原生 3D Motion Capture 骨架，**无遮挡、无估计误差**
- 47 种健身动作，有重复计数标注
- 可以验证方法在"完美骨架"条件下的性能上限
- 与 RepCount 的对比可以分析"骨架估计噪声"对方法的影响

---

## 需要下载的参考代码

### 必须下载（直接参考实现）

| 仓库 | 地址 | 参考内容 |
|------|------|---------|
| **Mamba** | `git clone https://github.com/state-spaces/mamba.git` | Mamba 模块的核心实现。重点看 `mamba_ssm/modules/mamba_simple.py` 中的 `Mamba` 类，这是你要直接 import 使用的 |
| **causal-conv1d** | `pip install causal-conv1d>=1.4.0` | Mamba 的依赖，安装即可，不需要读源码 |
| **VideoMamba** | `git clone https://github.com/OpenGVLab/VideoMamba.git` | 重点看双向 Mamba 的实现方式。在 `videomamba/video_sm/` 下，关注它如何做 bidirectional scan 和 temporal modeling |
| **Graph-Mamba** | `git clone https://github.com/bowang-lab/Graph-Mamba.git` | 理解图结构数据如何输入 Mamba。关注节点排序策略（如何把图序列化给 SSM 处理） |

### 建议下载（竞品对标和灵感）

| 仓库 | 地址 | 参考内容 |
|------|------|---------|
| **SSTRAC** | `git clone https://github.com/imjjun/SSTRAC_public.git` | 直接竞品——骨架重复计数。看它的双流 Transformer 架构、密度图生成方式、数据处理流程。你需要在论文中和它做对比 |
| **DeTRC** | `git clone https://github.com/lizishi/DeTRC.git` | 看它的 Inter-query Contrastive Learning 实现（参考你的 CCL 设计）。在 `DeTRC/model/` 下 |
| **TransRAC** | `git clone https://github.com/SvipRepetitionCounting/TransRAC.git` | 经典基线方法。看 TSM 的计算方式和多尺度融合，论文中需要和它对比 |

### 安装 Mamba 的注意事项

```bash
# 1. 确认 CUDA 版本匹配
nvidia-smi  # 查看 CUDA 版本
python -c "import torch; print(torch.version.cuda)"

# 2. 安装 causal-conv1d（Mamba 依赖）
pip install causal-conv1d>=1.4.0

# 3. 安装 mamba-ssm
pip install mamba-ssm

# 如果 pip 安装失败（CUDA 编译问题），从源码编译：
git clone https://github.com/state-spaces/mamba.git
cd mamba
pip install .

# 4. 验证安装
python -c "from mamba_ssm import Mamba; print('Mamba OK')"
```

### 下载后的建议阅读顺序

```
第 1 天：
  Mamba/mamba_ssm/modules/mamba_simple.py
    → 理解 Mamba 类的接口：输入 (B, L, D)，输出 (B, L, D)
    → 理解 d_model, d_state, d_conv, expand 这几个超参的含义

第 2 天：
  VideoMamba/videomamba/video_sm/ 下的模型文件
    → 理解双向 Mamba 怎么实现
    → 理解 Mamba 怎么处理视频时序

第 3 天：
  Graph-Mamba/ 下的模型文件
    → 理解图节点怎么排序输入 Mamba
    → 理解选择性扫描在图上的行为

第 4 天：
  SSTRAC/SSTRAC/ 下的模型文件
    → 理解竞品的骨架处理方式
    → 找到可比较的实验设置

第 5 天：
  DeTRC/DeTRC/model/ 下
    → 理解对比学习的具体实现
    → 参考正负样本采样策略
```

---

## 超参数参考

基于参考代码中的经验值：

| 超参数 | 建议值 | 来源/理由 |
|--------|--------|----------|
| d_model | 64 | 与当前项目一致，骨架数据维度不高 |
| d_state (SSM) | 16 | Mamba 默认值，对短序列足够 |
| d_conv (局部卷积) | 4 | Mamba 默认值 |
| expand (内部扩展) | 2 | Mamba 默认值 |
| num_spatial_layers | 2 | 骨架只有 33 个节点，2 层足够 |
| num_temporal_layers | 4 | 需要足够的时序建模能力 |
| CCL temperature | 0.07-0.1 | SimCLR/MoCo 经验值 |
| CCL weight | 0.05-0.2 | 需要调参，辅助损失不宜过大 |
| learning_rate | 1e-4 | 与当前一致 |
| batch_size | 8 | 与当前一致，受限于显存 |

---

## 风险与应对

| 风险 | 可能性 | 应对 |
|------|--------|------|
| Mamba 在 ~300 样本小数据集上过拟合 | 中 | 减小 expand/d_state；增加 dropout；用阶段1的多几何特征作为隐式正则 |
| Mamba CUDA 编译失败 | 中 | 用纯 PyTorch 实现的 Mamba（参考 mamba_ssm/modules/mamba2_simple.py 中的 minimal 版本），速度慢但功能等价 |
| GraphMamba 的关节扫描顺序影响大 | 低 | 消融不同扫描策略（BFS/DFS/随机），或用双向扫描对冲 |
| 对比学习采样噪声大 | 低 | 先仅在同视频内采样正负对，效果稳定后再加跨视频对比 |
| 性能不如预期 | 低 | 可回退到"多几何特征 + 改进的 ST-GCN"作为保底方案 |
