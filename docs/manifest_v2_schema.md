# Manifest V2 Schema (FusionAQA)

更新时间：2026-03-09

## 1. 顶层字段（v2 强约束）

每一行 JSONL 必须包含：

1. `manifest_version`: 固定为 `2`
2. `sample_id`: 样本唯一标识（字符串）
3. `path`: 骨架文件路径（可绝对/相对）
4. `action`: 动作 id（整数）
5. `action_uid`: 动作语义唯一 id，格式建议 `dataset_id:action`
6. `split`: `train|val|test`
7. `dataset_id`: 数据集标识（如 `uiprmd`、`fitness_aqa`、`kimore`）
8. `targets`: 监督目标字典
9. `target_mask`: 监督可用性掩码字典
10. `meta`: 额外元数据字典

兼容字段（可保留，用于旧脚本）：

1. `score`
2. `quality_bin`
3. `violations`

## 2. targets 规范

`targets` 可包含以下键：

1. `score`: 连续分数（float）
2. `quality_bin`: 质量分档（int）
3. `subgrade_bin`: 细粒度分档（int）
4. `violations`: 多标签违规向量（list/tuple）

说明：

1. `targets` 允许缺项。
2. 缺项必须由 `target_mask` 显式置 0，而不是伪造默认标签。

## 3. target_mask 规范

`target_mask` 必须包含以下键，且都在 `[0,1]`：

1. `score`
2. `quality_bin`
3. `subgrade_bin`
4. `violations`
5. `rank`

语义：

1. `1.0` 表示该目标可监督。
2. `0.0` 表示该目标缺失，不参与反向传播。
3. `rank` 通常与 `score` 对齐。

## 4. split 规范

`split` 只能是：

1. `train`
2. `val`
3. `test`

## 5. meta 最低建议字段

建议在 `meta` 中提供：

1. `joint_schema`
2. `subject_id`
3. `group_id`
4. `raw_file`
5. 数据源特定补充信息（如 `split_source`, `source_label_files`）

## 6. 校验建议

开发阶段推荐使用：

```powershell
python scripts/check_manifest_health.py --manifest "<path>.jsonl" --strict --check_files
```

当需要门禁数据集覆盖时：

```powershell
python scripts/check_manifest_health.py --manifest "<path>.jsonl" --strict --dataset_required uiprmd kimore
```

