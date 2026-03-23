# -*- coding: utf-8 -*-
"""
config_gpu.py
GPU 骨架提取配置（RTMDet + RTMPose, 单主体跟踪）。

说明：
- 不覆盖现有 skeleton / skeleton_v2 输出，单独写入 skeleton_gpu。
- 默认输出仍保持 (T, 33, 3) 结构，便于兼容现有训练代码。
"""
import os
from config import *  # 复用 DATA_ROOT 与数据集路径定义

# ============================================================
# 输出目录（GPU链路）
# ============================================================
DATA_ROOT_GPU = os.path.join(DATA_ROOT, "skeleton_gpu")

LLSP_OUT_GPU = os.path.join(DATA_ROOT_GPU, "LLSP")
LLSP_SKEL_GPU = {
    "train": os.path.join(LLSP_OUT_GPU, "train"),
    "valid": os.path.join(LLSP_OUT_GPU, "valid"),
    "test":  os.path.join(LLSP_OUT_GPU, "test"),
}
LLSP_EXTRACT_REPORT_GPU = os.path.join(LLSP_OUT_GPU, "extract_report_gpu.csv")
LLSP_QUALITY_REPORT_V2_GPU = os.path.join(LLSP_OUT_GPU, "quality_report_v2.csv")
LLSP_DROP_LOG_V2_GPU = os.path.join(LLSP_OUT_GPU, "drop_log_v2.csv")
LLSP_KEEP_TRAIN_V2_GPU = os.path.join(LLSP_OUT_GPU, "train_keep_v2.csv")
LLSP_KEEP_VALID_V2_GPU = os.path.join(LLSP_OUT_GPU, "val_keep_v2.csv")
LLSP_KEEP_TEST_V2_GPU = os.path.join(LLSP_OUT_GPU, "test_keep_v2.csv")

FAQA_OUT_GPU = os.path.join(DATA_ROOT_GPU, "FitnessAQA")
FAQA_SKEL_GPU = {
    "OHP": {
        "train": os.path.join(FAQA_OUT_GPU, "OHP", "train"),
        "valid": os.path.join(FAQA_OUT_GPU, "OHP", "valid"),
        "test":  os.path.join(FAQA_OUT_GPU, "OHP", "test"),
    },
    "Squat": {
        "train": os.path.join(FAQA_OUT_GPU, "Squat", "train"),
        "valid": os.path.join(FAQA_OUT_GPU, "Squat", "valid"),
        "test":  os.path.join(FAQA_OUT_GPU, "Squat", "test"),
    },
}
FAQA_EXTRACT_REPORT_GPU = os.path.join(FAQA_OUT_GPU, "extract_report_gpu.csv")
FAQA_QUALITY_REPORT_V2_GPU = os.path.join(FAQA_OUT_GPU, "quality_report_v2.csv")
FAQA_DROP_LOG_V2_GPU = os.path.join(FAQA_OUT_GPU, "drop_log_v2.csv")
FAQA_KEEP_TRAIN_V2_GPU = os.path.join(FAQA_OUT_GPU, "train_keep_v2.csv")
FAQA_KEEP_VALID_V2_GPU = os.path.join(FAQA_OUT_GPU, "val_keep_v2.csv")
FAQA_KEEP_TEST_V2_GPU = os.path.join(FAQA_OUT_GPU, "test_keep_v2.csv")

# ============================================================
# 模型默认配置（基于已安装 mmpose/mmdet 包内配置）
# ============================================================
# 运行时会自动拼接到 mmpose 安装目录
MMPPOSE_DET_CFG_REL = os.path.join(
    ".mim", "demo", "mmdetection_cfg", "rtmdet_m_640-8xb32_coco-person.py")
MMPPOSE_POSE_CFG_REL = os.path.join(
    ".mim", "configs", "body_2d_keypoint", "rtmpose", "coco",
    "rtmpose-l_8xb256-420e_coco-256x192.py")

# 官方权重链接（可通过命令行覆盖）
DET_CKPT_DEFAULT = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
    "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth"
)
POSE_CKPT_DEFAULT = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
    "rtmpose-l_simcc-coco_pt-aic-coco_420e-256x192-1352a4d2_20230127.pth"
)

# 姿态模型预设（用于 --pose-profile / --pose2-profile）
# cfg_rel 会自动拼接到 mmpose 包目录
POSE_MODEL_PROFILES = {
    # 默认：速度/精度平衡
    "rtmpose_l_coco_256": {
        "cfg_rel": os.path.join(
            ".mim", "configs", "body_2d_keypoint", "rtmpose", "coco",
            "rtmpose-l_8xb256-420e_coco-256x192.py",
        ),
        "ckpt": (
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
            "rtmpose-l_simcc-coco_pt-aic-coco_420e-256x192-1352a4d2_20230127.pth"
        ),
    },
    # 强精度：更高分辨率 + AIC 联训（建议优先用于你当前场景）
    "rtmpose_l_aic_coco_384": {
        "cfg_rel": os.path.join(
            ".mim", "configs", "body_2d_keypoint", "rtmpose", "coco",
            "rtmpose-l_8xb256-420e_aic-coco-384x288.py",
        ),
        "ckpt": (
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
            "rtmpose-l_simcc-aic-coco_pt-aic-coco_420e-384x288-97d6cb0f_20230228.pth"
        ),
    },
    # 兼容性强的辅助模型：不依赖 mmpretrain，适合作为 pose2 融合分支
    "rtmpose_m_aic_coco_384": {
        "cfg_rel": os.path.join(
            ".mim", "configs", "body_2d_keypoint", "rtmpose", "coco",
            "rtmpose-m_8xb256-420e_aic-coco-384x288.py",
        ),
        "ckpt": (
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
            "rtmpose-m_simcc-aic-coco_pt-aic-coco_420e-384x288-a62a0b32_20230228.pth"
        ),
    },
    # 精度增强备选：ViTPose-L（simple head）
    # 用法建议：作为 --pose2-profile 与 RTMPose-L 融合，优先修复遮挡与跳变难帧
    "vitpose_l_coco_256_simple": {
        "cfg_rel": os.path.join(
            ".mim", "configs", "body_2d_keypoint", "topdown_heatmap", "coco",
            "td-hm_ViTPose-large-simple_8xb64-210e_coco-256x192.py",
        ),
        "ckpt": (
            "https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/"
            "topdown_heatmap/coco/"
            "td-hm_ViTPose-large-simple_8xb64-210e_coco-256x192-3a7ee9e1_20230314.pth"
        ),
    },
    # 遮挡稳健：RTMO 大模型（对拥挤/遮挡更稳，代价是更慢）
    "rtmo_l_coco_640": {
        "cfg_rel": os.path.join(
            ".mim", "configs", "body_2d_keypoint", "rtmo", "coco",
            "rtmo-l_16xb16-600e_coco-640x640.py",
        ),
        "ckpt": (
            "https://download.openmmlab.com/mmpose/v1/projects/rtmo/"
            "rtmo-l_16xb16-600e_coco-640x640-516a421f_20231211.pth"
        ),
    },
}

POSE_PROFILE_DEFAULT = "rtmpose_l_coco_256"
POSE_PROFILE_STRONG = "rtmpose_l_aic_coco_384"
POSE_PROFILE_OCCLUSION = "rtmo_l_coco_640"
POSE_PROFILE_ENSEMBLE_AUX = "vitpose_l_coco_256_simple"

# ============================================================
# 推理与后处理参数
# ============================================================
DEVICE = "cuda:0"
TARGET_FPS_GPU = TARGET_FPS

# 检测与跟踪
BBOX_THR = 0.30
TRACK_IOU_THR = 0.30
MIN_BBOX_AREA = 32 * 32

# 与 V2 后处理对齐
INTERP_VIS_THRESH_GPU = INTERP_VIS_THRESH
MAX_INTERP_GAP_GPU = 15
SMOOTH_WINDOW_GPU = SMOOTH_WINDOW
SMOOTH_POLYORDER_GPU = SMOOTH_POLYORDER
