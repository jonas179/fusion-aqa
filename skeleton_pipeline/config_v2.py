# -*- coding: utf-8 -*-
"""
config_v2.py — V2 流程阈值配置
所有 V2 硬剔除/分级/可判定性阈值统一在此定义，与 config.py 分开管理。
"""
import os
from config import *  # 继承 V1 路径配置

# ============================================================
# V2 输出目录（与 V1 分开，避免覆盖旧数据）
# ============================================================
DATA_ROOT_V2 = os.path.join(DATA_ROOT, "skeleton_v2")

LLSP_OUT_V2       = os.path.join(DATA_ROOT_V2, "LLSP")
LLSP_SKEL_V2      = {sp: os.path.join(LLSP_OUT_V2, sp)
                     for sp in ("train", "valid", "test")}
LLSP_REPORT_V2    = os.path.join(LLSP_OUT_V2, "quality_report_v2.csv")
LLSP_DROP_LOG_V2  = os.path.join(LLSP_OUT_V2, "drop_log_v2.csv")
LLSP_ANNO_OUT_V2  = os.path.join(LLSP_OUT_V2, "annotation")

FAQA_OUT_V2      = os.path.join(DATA_ROOT_V2, "FitnessAQA")
FAQA_SKEL_V2     = {
    "OHP":   {sp: os.path.join(FAQA_OUT_V2, "OHP",   sp) for sp in ("train", "valid", "test")},
    "Squat": {sp: os.path.join(FAQA_OUT_V2, "Squat", sp) for sp in ("train", "valid", "test")},
}
FAQA_REPORT_V2   = os.path.join(FAQA_OUT_V2, "quality_report_v2.csv")
FAQA_DROP_LOG_V2 = os.path.join(FAQA_OUT_V2, "drop_log_v2.csv")
FAQA_ANNO_OUT_V2 = os.path.join(FAQA_OUT_V2, "annotation")

# ============================================================
# D 级硬剔除阈值
# ============================================================
D_MIN_FRAMES        = 24      # 最少帧数
D_MIN_VFR           = 0.60    # 有效帧比例下限
D_MIN_CJV           = 0.65    # 关键关节可见率下限
D_MAX_ID_SWITCH     = 1       # 最大允许 ID 切换次数
D_MAX_BONE_CV       = 0.18    # 骨段长度变异系数上限
D_MAX_IMP_ANGLE     = 0.15    # 不可能角度帧比例上限
# 归一化 jerk P95 上限
# 说明：
# - 文档推荐值为 500（更适合检测-跟踪-高质量2D姿态链路）
# - 当前 V2 仍基于 MediaPipe 回退实现，经验上需放宽到 10000 才不会过度误剔除
# - 若后续切换 RTMDet+ByteTrack+RTMPose，可再收紧回 500~2000 区间
D_MAX_JERK          = 10000.0

# ============================================================
# A / B 级分级阈值
# ============================================================
A_MIN_VFR           = 0.90
A_MIN_CJV           = 0.80
A_MAX_BONE_CV       = 0.10
A_MAX_IMP_ANGLE     = 0.05

B_MIN_VFR           = 0.70
B_MIN_CJV           = 0.65

# ============================================================
# 可判定性阈值
# ============================================================
JUDGE_KIE_VIS       = 0.75    # KIE 双侧髋膝踝可见率
JUDGE_KFE_VIS       = 0.75    # KFE 单侧髋膝踝可见率
JUDGE_ELS_VIS       = 0.80    # ELS 上肢可见率
JUDGE_KEN_VIS       = 0.80    # KEN 下肢可见率
FRONT_SCORE_MIN     = 0.60    # KIE 需要正面视角分数
SIDE_SCORE_MIN      = 0.60    # KFE 需要侧面视角分数

# ============================================================
# 插值参数（V2）
# ============================================================
MAX_INTERP_GAP      = 15      # 最大允许插值的连续缺失帧数
INTERP_VIS_THRESH   = 0.30    # 低于此值视为缺失

# ============================================================
# 预扫描参数
# ============================================================
SCAN_SAMPLE_EVERY_V2 = 5      # 每 N 帧采样一次（比 V1 更密）

# ============================================================
# 版本元数据（写入 extraction_meta_v2.json）
# ============================================================
EXTRACT_META = {
    "version":            "v2",
    "mediapipe_version":  "0.10.x",
    "detector":           "mediapipe_pose",
    "tracker":            "mediapipe_pose_tracking",
    "pose_model":         "mediapipe_pose_complexity2",
    "smooth_method":      "savitzky-golay",
    "smooth_window":      SMOOTH_WINDOW,
    "smooth_polyorder":   SMOOTH_POLYORDER,
    "target_fps":         TARGET_FPS,
    "max_interp_gap":     MAX_INTERP_GAP,
    "d_min_frames":       D_MIN_FRAMES,
    "d_min_vfr":          D_MIN_VFR,
    "d_min_cjv":          D_MIN_CJV,
    "d_max_id_switch":    D_MAX_ID_SWITCH,
    "d_max_bone_cv":      D_MAX_BONE_CV,
    "d_max_imp_angle":    D_MAX_IMP_ANGLE,
    "d_max_jerk":         D_MAX_JERK,
}

