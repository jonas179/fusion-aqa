# 骨架提取流水线 (skeleton_pipeline)

将 LLSP 和 Fitness-AQA 视频数据转换为骨架数据集（对齐 FitnessRep 格式）。

## 目录结构

```
skeleton_pipeline/
├── config.py                        # 全局路径与参数配置（先改这里）
├── run_all.py                       # 一键运行脚本
├── phase0_scan.py                   # Phase 0: 视频质量预扫描
├── phase1_extract.py                # Phase 1+2: 骨架提取 + 插值 + 平滑
├── phase5_validate.py               # Phase 5: 数据集完整性校验
├── utils/
│   └── skeleton.py                  # 核心工具函数（提取/插值/平滑）
└── datasets/
    ├── llsp/
    │   └── build_annotation.py      # Phase 4: LLSP 标注生成
    └── fitness_aqa/
        └── build_annotation.py      # Phase 4: Fitness-AQA 标注生成
```

## 输出目录结构

```
D:\质量评估\数据\skeleton\
├── LLSP/
│   ├── train/  valid/  test/        # .npy 骨架文件 (T, 33, 3)
│   ├── annotation/
│   │   ├── fine-grained/            # train.csv / valid.csv / test.csv
│   │   └── single-frame/            # train.csv / valid.csv / test.csv
│   ├── quality_report.csv           # Phase 0 质量报告
│   └── extract_report.csv           # Phase 1 提取报告
└── FitnessAQA/
    ├── OHP/
    │   ├── train/  valid/  test/
    │   └── annotation/
    │       └── OHP/  train.csv ...
    ├── Squat/
    │   ├── train/  valid/  test/
    │   └── annotation/
    │       └── Squat/  train.csv ...
    ├── BarbellRow/
    │   ├── train/
    │   └── annotation/
    │       └── BarbellRow/  train.csv
    ├── quality_report.csv
    └── extract_report.csv
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r ../requirements.txt
```

### 2. 确认配置

打开 `config.py`，检查 `DATA_ROOT` 路径是否与实际一致：

```python
DATA_ROOT = r"D:\质量评估\数据"   # 根据实际修改
```

### 3. 一键运行（推荐）

```bash
# 全部数据集，全部阶段
python run_all.py

# 只处理 LLSP
python run_all.py --dataset llsp

# 只处理 Fitness-AQA
python run_all.py --dataset fitness_aqa

# 先只扫描，看看质量报告再决定是否提取
python run_all.py --phase scan
```

### 4. 分阶段运行

```bash
# Phase 0: 预扫描（约 1~2 小时）
python phase0_scan.py --dataset all

# 查看报告后，Phase 1+2: 提取骨架（约 4~8 小时）
python phase1_extract.py --dataset llsp
python phase1_extract.py --dataset fitness_aqa

# Phase 4: 生成标注 CSV
python datasets/llsp/build_annotation.py
python datasets/fitness_aqa/build_annotation.py

# Phase 5: 完整性校验
python phase5_validate.py --dataset all
```

### 5. 断点续跑

所有提取脚本会自动跳过已存在的 `.npy` 文件，可以随时中断后重新运行。

## GPU 提取（RTMDet + RTMPose）

如果你已经在 `zhuanli` 环境安装好 `torch + mmdet + mmpose`，可使用 GPU 提取脚本：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --split train --limit 20
```

先做 GPU 体检（推荐）：

```bash
python tools/check_gpu_runtime.py --device cuda:0 --mat-size 1024 --iters 30
```

如何确认“真的在跑 GPU”：

1. 启动提取脚本后，日志应出现：  
   - `[Runtime] cuda available: True`  
   - `[Init] pose device    : cuda:0`  
   - `[Init] detector device: cuda:0`
2. 另开一个终端执行：  
   `nvidia-smi -l 1`  
   观察 `python.exe` 的 `GPU-Util` 和显存占用是否上升。

若想拿到更硬的证据，可打开运行期剖析并查看 `extract_report_gpu.csv` 新增列：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --split train --limit 20 --force --runtime-profile --cuda-debug-every 20
```

新增列说明：

- `det_ms_per_frame`：检测器每帧耗时（ms）
- `pose_ms_per_frame`：姿态模型每帧耗时（ms）
- `gpu_peak_mem_mb`：该视频处理过程 GPU 峰值显存（MB）
- `det_infer_calls`：检测器推理调用次数
- `pose_infer_calls`：姿态推理调用次数（双模型时会更高）

全量执行示例：

```bash
python phase1_extract_gpu.py --dataset all --device cuda:0
```

输出目录：

```text
D:\质量评估\数据\skeleton_gpu\
  ├─ LLSP/
  └─ FitnessAQA/
```

如果临时排障需要，可关闭检测器走降级模式（精度会下降，不建议用于最终数据）：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --split train --limit 20 --no-detector
```

默认已开启后处理稳定化（低置信回退、尖峰抑制、骨长一致性、角度修复）。  
如需做对照实验可关闭：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --disable-post-stabilize
```

V2.1 强化链路（更抗跳变/遮挡）已默认开启：

- 双向预测时序稳定（减少突跳）
- 短不稳定段自动修复
- 可选 flip-test（更稳但更慢）
- 可选双姿态模型融合（更稳但更慢）
- 检测框平滑/扩框 + 短时丢检恢复（减轻遮挡断裂）

推荐命令（先小样本验证）：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --split train --limit 200 --force --use-flip-test
python phase1_extract_gpu.py --dataset fitness_aqa --action OHP --split train --limit 200 --force --use-flip-test
python phase1_extract_gpu.py --dataset fitness_aqa --action Squat --split train --limit 200 --force --use-flip-test
```

强精度预设（推荐你当前先试这个）：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --split train --limit 200 --force --use-flip-test --pose-profile rtmpose_l_aic_coco_384
```

注意：`rtmo_*` 是 **bottom-up** 模型，和当前 `phase1_extract_gpu.py` 的 top-down 管线不兼容。  
脚本会直接报错拦截，避免出现 `vfr` 大面积崩盘。若要用 RTMO，需要单独 bottom-up 提取脚本。

双模型融合（兼容 top-down）：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --split train --limit 120 --force --use-flip-test --pose-profile rtmpose_l_aic_coco_384 --pose2-profile rtmpose_l_coco_256
```

若只做速度优先，可关闭高级时序稳定：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --split train --limit 200 --force --disable-advanced-temporal-refine
```

可手调遮挡恢复参数（建议小步调整）：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --split train --limit 120 --force --bbox-expand-ratio 0.12 --max-bbox-miss 12 --max-pose-miss 8 --carry-conf-decay 0.5
```

V2.2 新增升级（遮挡对称修复 + 自适应时序滤波，默认开启）：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --action OHP --split train --limit 200 --force --use-flip-test --pose-profile rtmpose_l_aic_coco_384 --occlusion-low-conf-thr 0.22 --occlusion-high-conf-thr 0.60 --occlusion-conf-boost 0.55 --occlusion-blend 0.80 --adaptive-base-alpha 0.18 --adaptive-max-alpha 0.72 --adaptive-motion-ratio 0.35
```

如需做对照实验，可关闭该升级：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --action OHP --split train --limit 200 --force --use-flip-test --pose-profile rtmpose_l_aic_coco_384 --disable-occlusion-upgrade
```

V2.3 强化版（更慢，理论上更稳）：低质帧扩框二次推理并择优替换

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --action OHP --split train --limit 200 --force --use-flip-test --pose-profile rtmpose_l_aic_coco_384 --enable-strong-rescue --rescue-critical-conf-thr 0.45 --rescue-expand-ratio 0.30 --rescue-min-improve 0.03 --occlusion-low-conf-thr 0.22 --occlusion-high-conf-thr 0.60 --occlusion-conf-boost 0.55 --occlusion-blend 0.80 --adaptive-base-alpha 0.18 --adaptive-max-alpha 0.72 --adaptive-motion-ratio 0.35
```

V2.4（C5）最终增强版：`RTMPose-L 主模型 + ViTPose-L 辅助模型融合 + V2.3 强化救援`

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --action OHP --split train --limit 200 --force --use-flip-test --pose-profile rtmpose_l_aic_coco_384 --pose2-profile vitpose_l_coco_256_simple --enable-strong-rescue --rescue-critical-conf-thr 0.45 --rescue-expand-ratio 0.30 --rescue-min-improve 0.03 --occlusion-low-conf-thr 0.22 --occlusion-high-conf-thr 0.60 --occlusion-conf-boost 0.55 --occlusion-blend 0.80 --adaptive-base-alpha 0.18 --adaptive-max-alpha 0.72 --adaptive-motion-ratio 0.35 --bbox-expand-ratio 0.12 --bbox-smooth-alpha 0.72 --max-bbox-miss 12 --max-pose-miss 8 --carry-conf-decay 0.5 --runtime-profile
python phase4_audit_gpu_v2.py --dataset fitness_aqa
python tools/analyze_audit_v2.py --dataset fitness_aqa
```

若环境报错 `mmpretrain.VisionTransformer is not in the registry`，说明缺少 ViTPose 依赖：

```bash
# 方案1：安装依赖后继续使用 ViTPose 辅助分支
python -m pip install -U mmpretrain

# 方案2：不装新依赖，改用 RTMPose-M 辅助分支（兼容性更高）
python phase1_extract_gpu.py --dataset fitness_aqa --action OHP --split train --limit 200 --force --use-flip-test --pose-profile rtmpose_l_aic_coco_384 --pose2-profile rtmpose_m_aic_coco_384 --enable-strong-rescue --rescue-critical-conf-thr 0.45 --rescue-expand-ratio 0.30 --rescue-min-improve 0.03 --occlusion-low-conf-thr 0.22 --occlusion-high-conf-thr 0.60 --occlusion-conf-boost 0.55 --occlusion-blend 0.80 --adaptive-base-alpha 0.18 --adaptive-max-alpha 0.72 --adaptive-motion-ratio 0.35 --bbox-expand-ratio 0.12 --bbox-smooth-alpha 0.72 --max-bbox-miss 12 --max-pose-miss 8 --carry-conf-decay 0.5 --runtime-profile
```

默认行为：检测器初始化失败会直接报错（避免悄悄降级影响质量）。  
若你明确接受自动降级，可加：

```bash
python phase1_extract_gpu.py --dataset fitness_aqa --allow-detector-fallback
```

### GPU V2 审计（提取后执行）

提取完成后，基于 `extract_report_gpu.csv` 生成 V2 质量报告与 keep 清单：

```bash
python phase4_audit_gpu_v2.py --dataset fitness_aqa
python phase4_audit_gpu_v2.py --dataset llsp
```

如需复算“旧口径”（用于新旧分级差异对比），可加：

```bash
python phase4_audit_gpu_v2.py --dataset fitness_aqa --legacy-view-angle --suffix legacy_full
```

查看 D 级主因（推荐）：

```bash
python tools/analyze_audit_v2.py --dataset fitness_aqa
python tools/analyze_audit_v2.py --dataset llsp
```

A/B 边界质量抽检（推荐，最终过关前执行）：

```bash
python tools/analyze_ab_quality.py --dataset fitness_aqa --action OHP --split train --n-a 20 --n-b 20
python tools/analyze_ab_quality.py --dataset fitness_aqa --action OHP --split train --n-a 15 --n-b 15 --render
```

输出包括：

```text
quality_report_v2.csv
drop_log_v2.csv
train_keep_v2.csv / val_keep_v2.csv / test_keep_v2.csv
```

### GPU 结果可视化（抽检）

```bash
python tools/visualize_gpu_results.py --dataset fitness_aqa --n 5
python tools/visualize_gpu_results.py --dataset fitness_aqa --action OHP --n 5
python tools/visualize_gpu_results.py --dataset fitness_aqa --grade D --n 10
```

### 新旧分级变化可视化（重点：D->A/B 与当前 D）

```bash
python tools/visualize_grade_transition.py ^
  --old-report "D:\质量评估\数据\skeleton_gpu\FitnessAQA\quality_report_v2_legacy_full.csv" ^
  --new-report "D:\质量评估\数据\skeleton_gpu\FitnessAQA\quality_report_v2.csv" ^
  --dataset fitness_aqa --n-promoted 30 --n-d 30 --per-reason 5
```

若不想做全量重算，可基于已保存的新报告做“抽样反算旧口径 + 视频证据”：

```bash
python tools/visualize_transition_from_saved.py ^
  --new-report "D:\质量评估\数据\skeleton_gpu\FitnessAQA\quality_report_v2_20260320_1052.csv" ^
  --dataset fitness_aqa --n-legacy-check 500 --n-promoted 30 --n-d 30 --per-reason 6
```

## 骨架格式说明

- **格式**：`.npy`，`numpy.ndarray`，`dtype=float64`
- **Shape**：`(T, 33, 3)`
  - `T`：帧数
  - `33`：MediaPipe Pose 33 关节点
  - `3`：`(x, y, z)` 归一化坐标

## 标注格式说明

### LLSP（与 FitnessRep 完全对齐）

**fine-grained/**
```
index, type, name, count, L1, L2, L3, ...
0, squat, stu1_0.npy, 5, 10, 45, 46, 89, ...
```
- `L1,L2` = 第1次动作的起止帧，`L3,L4` = 第2次，以此类推

**single-frame/**
```
index, type, name, count, M1, M2, M3, ...
0, squat, stu1_0.npy, 5, 27, 67, ...
```
- `M1,M2,...` = 每次动作的中间帧

### Fitness-AQA（质量评估格式）

```
index, action, name, has_error, error_elbows, error_knees
0, ohp, 62794_6.npy, 1, "[[2.01,2.95]]", "[]"
```
- `has_error`：0=正确，1=存在错误
- 错误区间单位为**秒**，转帧号需乘以 fps

## 常见问题

**Q: MediaPipe 报 GPU/CUDA 相关错误？**
A: MediaPipe CPU 版本无需 GPU，确保安装的是 `mediapipe` 而非 `mediapipe-gpu`。

**Q: BarbellRow 图像帧目录为空？**
A: 检查 `Fitness-AQA_dataset_release/BarbellRow/Labeled_Dataset/barbellrow_images_raw/` 是否已解压。

**Q: 扫描后 C 级比例过高（>30%）？**
A: 可适当降低分级阈值，在 `config.py` 中修改 `GRADE_B_DETECT_RATE = 0.50`。

**Q: 提取速度太慢？**
A: 将 `config.py` 中 `MEDIAPIPE_COMPLEXITY = 1`（牺牲少量精度换取 2x 速度提升）。





