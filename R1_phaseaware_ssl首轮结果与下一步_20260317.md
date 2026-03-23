# R1 phase-aware SSL 首轮结果与下一步（2026-03-17）

## 1. 本轮完成内容

本轮已落地并验证“phase-aware SSL 预训练 -> AQA 微调”闭环。

代码改动：

1. `src/fusionaqa/losses/ssl.py`
   - 新增 `estimate_phase_scalar_from_skeleton`
   - 新增 `phase_aware_supcon_loss`
2. `src/fusionaqa/engine/trainer_ssl.py`
   - SSL 增广升级（噪声 + 时间遮挡）
   - 总损失改为 `InfoNCE + phase-aware loss`
   - 增加 phase 相关日志（valid anchors / positive pairs）
3. `scripts/train_aqa.py`
   - 新增可选预训练权重加载逻辑（按前缀过滤 + shape 对齐）

新增配置：

- `configs/p1_ssl_phaseaware_pretrain.yaml`
- `configs/p1_ssl_phaseaware_pretrain_smoke.yaml`
- `configs/p1_kinecl_b9_from_ssl_phaseaware.yaml`
- `configs/p1_kinecl_b9_from_ssl_phaseaware_smoke.yaml`

---

## 2. 运行记录

1. SSL smoke（1 epoch）
   - `runs/p1_ssl_phaseaware_smoke_seed42_20260317_gpu1`
   - 结论：训练链路正常，phase 分支有效（`phase_valid` 非零）。

2. 微调 smoke（1 epoch, from ssl）
   - `runs/p1_b9_from_ssl_phaseaware_smoke_seed42_20260317_gpu1`
   - 结论：权重成功加载（`loaded 82 tensors`）。

3. 完整 SSL 预训练（20 epochs）
   - `runs/p1_ssl_phaseaware_seed42_20260317_gpu1`
   - 末轮：`loss=1.2277, nce=0.0674, phase=2.3207`

4. 完整微调（12 epochs, from ssl）
   - `runs/p1_b9_from_ssl_phaseaware_seed42_20260317_gpu1`
   - 最佳 checkpoint：`best.pt`

5. 评估与调阈值
   - `eval_test.json`
   - `threshold_tune_val2test.json`
   - `eval_test_per_action_masked_tuned.json`

---

## 3. 与 B9 主线对比（test tuned）

## 3.1 总体指标

- B9：`acc=0.6367, f1=0.7721, macro=0.5284, micro=0.5647, subset=0.2452`
- B9_fromSSL：`acc=0.6173, f1=0.7559, macro=0.5172, micro=0.5578, subset=0.2469`

结论：首轮 from-SSL **整体未超过 B9**。

## 3.2 按类 F1（detect）

- KIE：`0.2500 -> 0.2691`（↑）
- KFE：`0.8144 -> 0.8209`（↑）
- ELS：`0.4359 -> 0.4172`（↓）
- KEN：`0.6131 -> 0.5616`（↓）

结论：

- Squat 相关类（KIE/KFE）小幅提升；
- OHP 相关类（ELS/KEN）明显退化。

## 3.3 分动作表现（detect）

- Squat（fitness_aqa:0）
  - macro：`0.5322 -> 0.5450`（↑）
  - micro：`0.6032 -> 0.6240`（↑）
  - f1：`0.8283 -> 0.8296`（≈）
- OHP（fitness_aqa:1）
  - macro：`0.5245 -> 0.4894`（↓）
  - micro：`0.5278 -> 0.4882`（↓）
  - f1：`0.7283 -> 0.6942`（↓）

结论：退化主要来自 OHP，不是全局随机波动。

---

## 4. 诊断（首轮）

可能原因：

1. 当前相位代理偏“下蹲/起身”信号，对 Squat 更友好；
2. OHP 的关键错误更依赖上肢与膝代偿细节，单一相位代理不够；
3. phase loss 权重（0.5）对 OHP 可能偏强，导致表示偏移。

---

## 5. 下一步（已确定）

按“先修复 OHP，再追总体提升”的顺序执行：

1. **R1-fixA：降低 phase loss 权重**
   - 试 `phase_weight: 0.5 -> 0.2/0.3`（其余不变）
2. **R1-fixB：动作分治微调（R2并入）**
   - 使用现有 action-split（Squat/OHP）从同一 SSL 权重分别微调
   - 看是否能保留 Squat 增益同时拉回 OHP
3. **R1-fixC：按动作相位代理（仅 OHP 分支）**
   - OHP 采用“上肢抬举相关代理信号”，不与 Squat 共享同一 proxy

门控：

- 若修复后仍无法超过 B9 主线（至少在 `macro` 或 `acc` 上超过），则将 phase-aware SSL 作为可选增强，不并入默认主线。

---

## 6. R1-fixA 结果（phase_weight=0.2）

运行：

- SSL 预训练：`runs/p1_ssl_phaseaware_pw02_seed42_20260317_gpu1`
- 微调：`runs/p1_b9_from_ssl_phaseaware_pw02_seed42_20260317_gpu1`

test tuned（与 B9 / pw05 对比）：

- B9：`acc=0.6261, f1=0.7691, macro=0.5268, micro=0.5614, subset=0.2205`
- pw05：`acc=0.6173, f1=0.7559, macro=0.5172, micro=0.5578, subset=0.2469`
- pw02：`acc=0.6279, f1=0.7648, macro=0.5197, micro=0.5648, subset=0.2751`

结论：

- `pw02` 相比 `pw05` 明显回升；
- 但仍未超过 B9 的 `macro/f1`，仅在 `acc/micro/subset` 上更高。

---

## 7. R1-fixB 结果（action-split）

运行：

- Squat（from pw02）：`runs/p1_actionsplit_squat_b11_from_ssl_pw02_seed42_20260317_gpu1_escalated`
- OHP（from pw02 + supcon）：`runs/p1_actionsplit_ohp_b11_from_ssl_pw02_seed42_20260317_gpu1`
- OHP（from pw02 + no-supcon）：`runs/p1_actionsplit_ohp_b12_nosupcon_from_ssl_pw02_seed42_20260317_gpu1`

test tuned（detect）：

- Squat：`macro=0.5372, f1=0.8337`
- OHP-b11：`macro=0.4566, f1=0.6637`
- OHP-b12(no-supcon)：`macro=0.4715, f1=0.7186`

对比 B9 分动作：

- B9 Squat：`macro=0.5485, f1=0.8296`
- B9 OHP：`macro=0.5050, f1=0.7212`

结论：

- Squat 的 `f1` 略升，但 `macro` 仍低于 B9；
- OHP 即使关闭 SupCon 也仅部分回升，`macro` 仍显著低于 B9；
- action-split 当前不满足门控，暂不并入主线。

---

## 8. R1-fixC 结果（action-conditioned phase proxy）

代码新增（OHP 动作条件相位代理）：

1. `src/fusionaqa/losses/ssl.py`
   - 新增 `_phase_from_signal`
   - `estimate_phase_scalar_from_skeleton` 支持 `action_ids` 和 `ohp_action_ids`
   - OHP 代理改为“肩-腕抬举相位”
2. `src/fusionaqa/engine/trainer_ssl.py`
   - 新增 `training.ssl.phase_ohp_action_ids` 参数读取与日志
3. 新配置：
   - `configs/p1_ssl_phaseaware_pretrain_pw02_actionproxy.yaml`
   - `configs/p1_kinecl_b9_from_ssl_phaseaware_pw02_actionproxy.yaml`

运行：

- SSL：`runs/p1_ssl_phaseaware_pw02_actionproxy_seed42_20260317_gpu1`
- 微调：`runs/p1_b9_from_ssl_phaseaware_pw02_actionproxy_seed42_20260317_gpu1`

test tuned：

- actionproxy：`acc=0.6296, f1=0.7712, macro=0.5166, micro=0.5592, subset=0.2487`
- B9：`acc=0.6261, f1=0.7691, macro=0.5268, micro=0.5614, subset=0.2205`

分动作（detect）：

- actionproxy Squat：`macro=0.5452, f1=0.8296`
- actionproxy OHP：`macro=0.4881, f1=0.7251`

结论：

- OHP 的 `f1` 有回升（超过 B9 的 `0.7212`），但 `macro` 仍低；
- 全局 `macro` 仍低于 B9（`0.5166 < 0.5268`）；
- R1-fixC 依旧未通过“主线替换”门控，暂定为可选增强。

---

## 9. 当前决策（R1 收敛结论）

1. **默认主线仍保持 B9**（当前综合最稳）。
2. phase-aware SSL 相关分支（pw02 / actionproxy）保留为可选实验分支。
3. 后续应进入：
   - R2 的类不均衡与阈值策略精修（围绕 KIE/ELS/KEN）；
   - 或直接推进 R3 的区间信息回接，增强“可解释证据”贡献而非继续在 R1 反复迭代。
