# KinECL-Lite DTW证据层整合与InfoGCN定位（2026-03-16）

## 1. 结论先行

1. 采纳你给的 DTW 证据层定义，作为 **推理时解释模块**，不进入训练主损失。
2. 采纳多模板策略，但建议把“k-medoids 的距离”明确为 **DTW 距离**（不是展平欧氏距离）。
3. `InfoGCN` 不作为本章“创新点”主体，只作为 **判别骨干对照/增强选项**；创新主体仍是 `KinECL-Lite + DTW Evidence Audit`。

---

## 2. DTW证据层的最终输出协议（落地版）

对每个预测为“有错误”的样本，输出：

1. 时序偏差曲线 `dtw_distance[t]`（`t=1..T`）
2. 关节偏差分布 `joint_dev[j]`
3. 证据-预测一致性 `evidence_consistency`

### 2.1 时序偏差曲线

- 定义：按 DTW 路径将测试帧 `t` 对齐到模板帧 `pi(t)`，计算局部偏差
  `d_t = mean_j ||x[t,j]-x_ref[pi(t),j]||_1`
- 输出：
  - 全曲线 `dtw_distance[t]`
  - 高偏差片段 `top_segments`（如 15-25 帧）

### 2.2 关节偏差分布

- 定义：
  `joint_dev[j] = mean_t ||x[t,j]-x_ref[pi(t),j]||_1`
- 输出：
  - `top_joints`（top-k）
  - `joint_dev_full`（完整分布，可用于可视化）

### 2.3 证据-预测一致性

- 对每个预测错误类型 `error_k`，维护关节先验集合 `G_k`
- 计算：
  `consistency_k = overlap(top_joints, G_k)`
- 汇总：
  - `consistent`：至少一个 `k` 的重叠达阈值
  - `confidence_flag`：
    - `high`：模型概率高且一致
    - `medium`：模型概率高但一致性弱
    - `low`：模型概率低且一致性弱

---

## 3. 模板选择策略（修正版）

每个动作从“正确样本”选择 `K=3` 模板：

1. 用 DTW 距离构建样本间距离矩阵
2. 对该距离矩阵做 k-medoids（固定随机种子）
3. 取每簇 medoid 作为模板
4. 推理时对 `K` 个模板全量对齐，取最小 DTW 距离模板作为解释基准

说明：
- 不使用“全体正确样本平均模板”，避免时序被抹平。
- 该策略与当前模板脚本兼容，可在现有 `num_templates` 机制上扩展。

---

## 4. 和当前代码的兼容关系

当前主干支持点：

1. 主模型与多头输出：[`model.py`](/mnt/disk1/ljp/fusion-aqa/src/fusionaqa/modeling/model.py:20)
2. 推理入口：[`pipeline.py`](/mnt/disk1/ljp/fusion-aqa/src/fusionaqa/serving/pipeline.py:12)
3. 模板构建脚本：[`build_action_templates.py`](/mnt/disk1/ljp/fusion-aqa/scripts/build_action_templates.py:100)

关键事实：

1. `InfoGCN` 路径当前会关闭 prompt fusion 与 alignment：
   [`model.py`](/mnt/disk1/ljp/fusion-aqa/src/fusionaqa/modeling/model.py:96)
2. `InfoGCN` 路径不提供真实时序 token，只是将 pooled 特征扩展到 `T`：
   [`model.py`](/mnt/disk1/ljp/fusion-aqa/src/fusionaqa/modeling/model.py:350)
3. `GraphTemporalEncoder` 明确包含时序卷积并输出时序 token：
   [`backbone.py`](/mnt/disk1/ljp/fusion-aqa/src/fusionaqa/modeling/backbone.py:24)

---

## 5. InfoGCN 在本章中的正确定位

## 5.1 能做什么

1. 做“判别骨干对照”或“检测分支高精度替代项”
2. 在小样本二分类/粗分类任务中可能更稳（已有本地 CVRD 结果支持）

## 5.2 不能作为什么

1. 不能作为本章主要“创新点”叙事（方法新颖性不足）
2. 不能天然承载“时序证据解释”主线（当前实现无原生时序 token）

## 5.3 最终建议

1. 论文主线：
   `KinECL-Lite(训练判别) + DTW Evidence Audit(推理解耦解释)`
2. `InfoGCN` 放到实验章节：
   - backbone ablation
   - 说明判别精度与解释能力的 trade-off

---

## 6. 最小落地步骤（按优先级）

1. 在现有推理链路增加 `DTW Evidence Audit`（不改训练）
2. 将模板构建改为 `K=3 + DTW-kmedoids`
3. 增加一致性审计字段并输出 `confidence_flag`
4. 保留当前 `GraphTemporal` 为解释主线骨干；`InfoGCN` 做对照组

---

## 7. 通过标准（本补充对应）

1. 功能通过：
   - 每个“预测有错”样本都能输出 `dtw_distance`、`joint_dev`、`evidence_consistency`
2. 叙事通过：
   - 论文中能清晰表达“判别-解释解耦”
3. 工程通过：
   - 不影响现有训练流程与已有 checkpoint 复用
