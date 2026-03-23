# -*- coding: utf-8 -*-
"""
phase1_extract_gpu.py
GPU 骨架提取（RTMDet + RTMPose + 单主体跟踪），输出与现有流程兼容：
    {stem}.npy       (T, 33, 3)
    {stem}_conf.npy  (T, 33)
    {stem}_mask.npy  (T, 33)

用法示例：
    python phase1_extract_gpu.py --dataset fitness_aqa --split train
    python phase1_extract_gpu.py --dataset llsp --limit 20
    python phase1_extract_gpu.py --dataset all --force
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
import config_gpu as cfg
from utils.pose_gpu import (
    coco17_to_mediapipe33,
    parse_pose_result_to_coco17,
    select_main_person_bbox,
    to_numpy,
)
from utils.skeleton import (
    interpolate_missing_frames_v2,
    smooth_skeleton,
    zero_frame_rate,
)

# 关键骨段（MediaPipe 33点）
BONE_PAIRS = [
    (11, 13), (13, 15),  # 左臂
    (12, 14), (14, 16),  # 右臂
    (11, 23), (12, 24),  # 躯干侧
    (23, 25), (25, 27),  # 左腿
    (24, 26), (26, 28),  # 右腿
    (11, 12), (23, 24),  # 肩宽/髋宽
]

# 左右对称关节点（MediaPipe 33），用于遮挡补点
SYMMETRY_PAIRS_MP33 = [
    (11, 12),  # shoulder
    (13, 14),  # elbow
    (15, 16),  # wrist
    (23, 24),  # hip
    (25, 26),  # knee
    (27, 28),  # ankle
]

# COCO17 关键关节（肩肘腕髋膝踝），用于低质帧判断/救援
COCO17_CRITICAL_INDICES = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

# COCO17 左右关节点交换对（翻转增强用）
COCO17_FLIP_PAIRS = [
    (1, 2), (3, 4), (5, 6), (7, 8),
    (9, 10), (11, 12), (13, 14), (15, 16),
]

# 关键关节角度范围（2D，度），用于后处理阶段的低置信角度回退。
ANGLE_TRIPLES_RANGE = {
    (11, 13, 15): (5, 178),    # 左肘
    (12, 14, 16): (5, 178),    # 右肘
    (13, 11, 23): (10, 178),   # 左肩
    (14, 12, 24): (10, 178),   # 右肩
    (11, 23, 25): (35, 178),   # 左髋
    (12, 24, 26): (35, 178),   # 右髋
    (23, 25, 27): (5, 178),    # 左膝
    (24, 26, 28): (5, 178),    # 右膝
}


def _sanitize_run_tag(run_tag: Optional[str]) -> str:
    if run_tag is None:
        return ""
    s = str(run_tag).strip()
    if not s:
        return ""
    bad = '<>:"/\\|?*'
    for ch in bad:
        s = s.replace(ch, "_")
    return s


def _auto_run_tag() -> str:
    return "run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def resolve_run_tag(run_tag: Optional[str], legacy_overwrite: bool) -> Tuple[str, str]:
    """
    返回 (effective_tag, mode)
    mode: manual / auto / legacy
    """
    tag = _sanitize_run_tag(run_tag)
    if tag:
        return tag, "manual"
    if legacy_overwrite:
        return "", "legacy"
    return _auto_run_tag(), "auto"


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(text).strip() + "\n")


def record_latest_run_tag(run_tag: str, dataset_arg: str) -> None:
    if not run_tag:
        return
    runs_root = os.path.join(cfg.DATA_ROOT_GPU, "runs")
    try:
        _write_text(os.path.join(runs_root, "_latest_run_tag.txt"), run_tag)
        if dataset_arg in ("fitness_aqa", "all"):
            _write_text(os.path.join(runs_root, "_latest_run_tag_fitness_aqa.txt"), run_tag)
        if dataset_arg in ("llsp", "all"):
            _write_text(os.path.join(runs_root, "_latest_run_tag_llsp.txt"), run_tag)
    except Exception as e:
        print(f"[WARN] failed to record latest run tag: {e}")


def build_output_layout(run_tag: Optional[str]) -> Dict[str, object]:
    """
    构建输出路径布局。
    - run_tag 为空：保持历史默认路径（会覆盖）。
    - run_tag 非空：输出到 skeleton_gpu/runs/<run_tag>/ 下，互不覆盖。
    """
    tag = _sanitize_run_tag(run_tag)
    if not tag:
        return {
            "llsp_out": cfg.LLSP_OUT_GPU,
            "llsp_skel": cfg.LLSP_SKEL_GPU,
            "llsp_extract_report": cfg.LLSP_EXTRACT_REPORT_GPU,
            "faqa_out": cfg.FAQA_OUT_GPU,
            "faqa_skel": cfg.FAQA_SKEL_GPU,
            "faqa_extract_report": cfg.FAQA_EXTRACT_REPORT_GPU,
            "run_tag": "",
        }

    root = os.path.join(cfg.DATA_ROOT_GPU, "runs", tag)
    llsp_out = os.path.join(root, "LLSP")
    llsp_skel = {
        "train": os.path.join(llsp_out, "train"),
        "valid": os.path.join(llsp_out, "valid"),
        "test": os.path.join(llsp_out, "test"),
    }
    faqa_out = os.path.join(root, "FitnessAQA")
    faqa_skel = {
        "OHP": {
            "train": os.path.join(faqa_out, "OHP", "train"),
            "valid": os.path.join(faqa_out, "OHP", "valid"),
            "test": os.path.join(faqa_out, "OHP", "test"),
        },
        "Squat": {
            "train": os.path.join(faqa_out, "Squat", "train"),
            "valid": os.path.join(faqa_out, "Squat", "valid"),
            "test": os.path.join(faqa_out, "Squat", "test"),
        },
    }
    return {
        "llsp_out": llsp_out,
        "llsp_skel": llsp_skel,
        "llsp_extract_report": os.path.join(llsp_out, "extract_report_gpu.csv"),
        "faqa_out": faqa_out,
        "faqa_skel": faqa_skel,
        "faqa_extract_report": os.path.join(faqa_out, "extract_report_gpu.csv"),
        "run_tag": tag,
    }


def model_device_str(model) -> str:
    """返回模型参数所在设备字符串。"""
    if model is None:
        return "none"
    try:
        return str(next(model.parameters()).device)
    except Exception:
        return "unknown"


def verify_runtime_device(device: str) -> None:
    """
    运行前设备健康检查：
    - 当请求 cuda 时，显式校验 torch.cuda 可用；
    - 执行一次小型 CUDA 张量运算，确保上下文可用。
    """
    import torch

    print("[Runtime] torch version :", torch.__version__)
    print("[Runtime] torch cuda    :", torch.version.cuda)
    print("[Runtime] cuda available:", torch.cuda.is_available())

    dev = str(device).lower()
    if dev.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "请求了 CUDA 设备，但 torch.cuda.is_available() == False。\n"
                "请检查：\n"
                "1) conda 环境是否安装了 GPU 版 torch；\n"
                "2) 显卡驱动是否正常；\n"
                "3) CUDA 版本与 torch 是否兼容。"
            )

        # 解析设备索引
        idx = 0
        if ":" in dev:
            try:
                idx = int(dev.split(":")[1])
            except Exception as e:
                raise ValueError(f"非法 device={device}，应类似 cuda:0") from e
        ndev = torch.cuda.device_count()
        if idx < 0 or idx >= ndev:
            raise RuntimeError(f"请求 device={device}，但可用 CUDA 设备数为 {ndev}")

        name = torch.cuda.get_device_name(idx)
        print(f"[Runtime] cuda device   : {idx} ({name})")
        # 触发一次 GPU 计算，确认上下文可用
        x = torch.randn((512, 512), device=f"cuda:{idx}")
        y = torch.randn((512, 512), device=f"cuda:{idx}")
        z = x @ y
        _ = float(z[0, 0].item())
        torch.cuda.synchronize(idx)
        alloc_mb = torch.cuda.memory_allocated(idx) / (1024 ** 2)
        reserved_mb = torch.cuda.memory_reserved(idx) / (1024 ** 2)
        print(f"[Runtime] cuda mem(MB)  : allocated={alloc_mb:.1f}, reserved={reserved_mb:.1f}")
    else:
        print("[Runtime] warning       : 当前不是 CUDA 设备，正在走 CPU。")


def parse_cuda_index(device: str) -> int:
    """从 cuda:0 形式解析设备索引。"""
    dev = str(device).lower()
    if not dev.startswith("cuda"):
        return -1
    if ":" not in dev:
        return 0
    try:
        return int(dev.split(":")[1])
    except Exception:
        return 0


def ensure_topdown_pose_estimator(model, tag: str) -> None:
    """
    当前提取脚本是 top-down 管线（detector + bbox + inference_topdown）。
    若加载到 bottom-up 模型（如 RTMO），需直接拦截，避免质量崩盘。
    """
    cls_name = model.__class__.__name__ if model is not None else "None"
    print(f"[Init] {tag} estimator :", cls_name)
    if "Topdown" not in cls_name:
        raise RuntimeError(
            f"{tag} 模型类型为 {cls_name}，不是 TopdownPoseEstimator。\n"
            "当前 phase1_extract_gpu.py 仅支持 top-down 姿态模型。\n"
            "请改用 RTMPose/Topdown 系列配置；RTMO(bottom-up) 需单独 bottom-up 提取脚本。"
        )


def resolve_mmpose_relative_path(rel_path: str) -> str:
    """将 mmpose 安装目录下的相对路径解析为绝对路径。"""
    import importlib.util
    spec = importlib.util.find_spec("mmpose")
    if spec is None or spec.origin is None:
        raise RuntimeError("未找到 mmpose，请先在 zhuanli 环境安装并验证。")
    pkg_dir = os.path.dirname(spec.origin)
    abs_path = os.path.join(pkg_dir, rel_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"默认配置文件不存在: {abs_path}")
    return abs_path


def resolve_pose_profile(
    profile_name: Optional[str],
    pose_cfg_path: Optional[str],
    pose_ckpt: Optional[str],
    profile_arg_name: str,
) -> Tuple[Optional[str], Optional[str]]:
    """
    解析姿态模型预设：
    - 显式传入 cfg/ckpt 时优先使用显式值；
    - 未显式传入时，从 profile 自动补全；
    """
    if profile_name is None:
        return pose_cfg_path, pose_ckpt

    profiles = getattr(cfg, "POSE_MODEL_PROFILES", {})
    if profile_name not in profiles:
        raise ValueError(
            f"{profile_arg_name}={profile_name} 不在可用预设中，可选: {sorted(profiles.keys())}"
        )

    profile = profiles[profile_name]
    if not pose_cfg_path:
        pose_cfg_path = resolve_mmpose_relative_path(profile["cfg_rel"])
    if not pose_ckpt:
        pose_ckpt = profile["ckpt"]
    return pose_cfg_path, pose_ckpt


def init_models(
    det_cfg_path: Optional[str],
    det_ckpt: Optional[str],
    pose_profile: Optional[str],
    pose_cfg_path: Optional[str],
    pose_ckpt: Optional[str],
    pose2_profile: Optional[str],
    pose2_cfg_path: Optional[str],
    pose2_ckpt: Optional[str],
    device: str,
    disable_detector: bool = False,
    allow_detector_fallback: bool = False,
):
    """初始化 detector + pose estimator。"""
    from mmpose.apis import init_model as init_pose_model

    pose_cfg_path, pose_ckpt = resolve_pose_profile(
        profile_name=pose_profile,
        pose_cfg_path=pose_cfg_path,
        pose_ckpt=pose_ckpt,
        profile_arg_name="--pose-profile",
    )
    if pose_profile:
        print("[Init] pose profile   :", pose_profile)
    if not pose_cfg_path:
        pose_cfg_path = resolve_mmpose_relative_path(cfg.MMPPOSE_POSE_CFG_REL)
    if not pose_ckpt:
        pose_ckpt = cfg.POSE_CKPT_DEFAULT

    print("[Init] pose config    :", pose_cfg_path)
    print("[Init] pose ckpt      :", pose_ckpt)
    print("[Init] device         :", device)

    pose_estimator = init_pose_model(pose_cfg_path, pose_ckpt, device=device)
    print("[Init] pose device    :", model_device_str(pose_estimator))
    ensure_topdown_pose_estimator(pose_estimator, "pose")
    pose_estimator_aux = None
    pose2_cfg_path, pose2_ckpt = resolve_pose_profile(
        profile_name=pose2_profile,
        pose_cfg_path=pose2_cfg_path,
        pose_ckpt=pose2_ckpt,
        profile_arg_name="--pose2-profile",
    )
    if pose2_profile:
        print("[Init] pose2 profile  :", pose2_profile)
    if bool(pose2_cfg_path) ^ bool(pose2_ckpt):
        raise ValueError("第二姿态模型需同时提供 --pose2-config 和 --pose2-ckpt。")
    if pose2_cfg_path and pose2_ckpt:
        print("[Init] pose2 config   :", pose2_cfg_path)
        print("[Init] pose2 ckpt     :", pose2_ckpt)
        try:
            pose_estimator_aux = init_pose_model(pose2_cfg_path, pose2_ckpt, device=device)
        except ModuleNotFoundError as e:
            if "einops" in str(e):
                raise RuntimeError(
                    "第二姿态模型初始化失败：缺少依赖 `einops`（ViTPose 需要）。\n"
                    "请先安装：python -m pip install -U einops\n"
                    f"原始错误: {e}"
                ) from e
            raise
        except KeyError as e:
            emsg = str(e)
            if "mmpretrain.VisionTransformer" in emsg:
                raise RuntimeError(
                    "第二姿态模型初始化失败：检测到 ViTPose 依赖缺失（mmpretrain）。\n"
                    "可选修复：\n"
                    "1) 安装依赖：python -m pip install -U mmpretrain\n"
                    "2) 改用不依赖 mmpretrain 的辅助模型：--pose2-profile rtmpose_m_aic_coco_384\n"
                    f"原始错误: {e}"
                ) from e
            raise
        print("[Init] pose2 device   :", model_device_str(pose_estimator_aux))
        ensure_topdown_pose_estimator(pose_estimator_aux, "pose2")
    detector = None

    if disable_detector:
        print("[Init] detector      : disabled (manual full-frame / tracked bbox mode)")
        print("[WARN] no-detector 模式精度较低，仅用于调试/兜底。")
        return detector, pose_estimator, pose_estimator_aux

    # 正常模式：必须启用 detector。仅在显式允许时才降级。
    try:
        from mmdet.apis import init_detector
        if not det_cfg_path:
            det_cfg_path = resolve_mmpose_relative_path(cfg.MMPPOSE_DET_CFG_REL)
        if not det_ckpt:
            det_ckpt = cfg.DET_CKPT_DEFAULT
        print("[Init] detector config:", det_cfg_path)
        print("[Init] detector ckpt  :", det_ckpt)
        detector = init_detector(det_cfg_path, det_ckpt, device=device)
        print("[Init] detector device:", model_device_str(detector))
        print("[Init] detector      : enabled")
    except Exception as e:
        if allow_detector_fallback:
            print("[WARN] detector init failed, fallback to no-detector mode.")
            print(f"[WARN] reason: {e}")
            detector = None
        else:
            raise RuntimeError(
                "Detector 初始化失败（按 V2 方案不允许默认降级）。\n"
                f"原因: {e}\n"
                "解决建议：\n"
                "1) 检查 det checkpoint 下载/路径；\n"
                "2) 若仅做临时调试，可显式加 --no-detector；\n"
                "3) 若希望失败时自动降级，显式加 --allow-detector-fallback。"
            ) from e

    return detector, pose_estimator, pose_estimator_aux


def bbox_from_keypoints(
    keypoints_xy: np.ndarray,
    keypoint_scores: np.ndarray,
    img_w: int,
    img_h: int,
    score_thr: float = 0.15,
    expand_ratio: float = 0.20,
) -> Optional[np.ndarray]:
    """根据关键点反推 bbox（用于无检测器模式的帧间跟踪）。"""
    valid = keypoint_scores >= score_thr
    if valid.sum() < 4:
        return None
    pts = keypoints_xy[valid]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    bw = x2 - x1
    bh = y2 - y1
    if bw < 2 or bh < 2:
        return None
    ex = bw * expand_ratio
    ey = bh * expand_ratio
    x1 = max(0.0, x1 - ex)
    y1 = max(0.0, y1 - ey)
    x2 = min(float(img_w - 1), x2 + ex)
    y2 = min(float(img_h - 1), y2 + ey)
    if x2 <= x1 or y2 <= y1:
        return None
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _sanitize_bbox_xyxy(
    bbox_xyxy: Optional[np.ndarray],
    img_w: int,
    img_h: int,
    min_size: float = 2.0,
) -> Optional[np.ndarray]:
    """裁剪并校验 bbox。"""
    if bbox_xyxy is None:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    x1 = min(max(0.0, x1), float(img_w - 1))
    y1 = min(max(0.0, y1), float(img_h - 1))
    x2 = min(max(0.0, x2), float(img_w - 1))
    y2 = min(max(0.0, y2), float(img_h - 1))
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _expand_bbox_xyxy(
    bbox_xyxy: Optional[np.ndarray],
    img_w: int,
    img_h: int,
    expand_ratio: float = 0.10,
) -> Optional[np.ndarray]:
    """按比例扩框，提升遮挡/偏移时的鲁棒性。"""
    if bbox_xyxy is None:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 1e-6 or bh <= 1e-6:
        return None
    ex = bw * max(0.0, expand_ratio)
    ey = bh * max(0.0, expand_ratio)
    out = np.array([x1 - ex, y1 - ey, x2 + ex, y2 + ey], dtype=np.float32)
    return _sanitize_bbox_xyxy(out, img_w, img_h)


def _blend_bbox_xyxy(
    prev_bbox: Optional[np.ndarray],
    cur_bbox: Optional[np.ndarray],
    alpha: float = 0.75,
) -> Optional[np.ndarray]:
    """对检测框做指数平滑，抑制 detector 抖动导致的姿态跳点。"""
    if cur_bbox is None:
        return prev_bbox
    if prev_bbox is None:
        return cur_bbox
    a = float(np.clip(alpha, 0.0, 1.0))
    return (cur_bbox * a + prev_bbox * (1.0 - a)).astype(np.float32)


def _body_scale(xy33: np.ndarray) -> float:
    """估计当前帧身体尺度（肩宽优先，退化到髋宽）。"""
    shoulder = float(np.linalg.norm(xy33[11] - xy33[12]))
    if shoulder > 1e-6:
        return shoulder
    hip = float(np.linalg.norm(xy33[23] - xy33[24]))
    if hip > 1e-6:
        return hip
    return 0.08


def _angle_deg_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """计算平面夹角（度），b 为顶点。"""
    ba = a - b
    bc = c - b
    n1 = float(np.linalg.norm(ba))
    n2 = float(np.linalg.norm(bc))
    if n1 < 1e-8 or n2 < 1e-8:
        return -1.0
    cos_val = float(np.dot(ba, bc) / (n1 * n2))
    cos_val = float(np.clip(cos_val, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _coco_body_scale_px(kpts17: Optional[np.ndarray]) -> float:
    """COCO17 像素尺度（肩宽优先，退化到髋宽）。"""
    if kpts17 is None or kpts17.shape[0] < 17:
        return 60.0
    shoulder = float(np.linalg.norm(kpts17[5] - kpts17[6]))
    if shoulder > 1e-6:
        return shoulder
    hip = float(np.linalg.norm(kpts17[11] - kpts17[12]))
    if hip > 1e-6:
        return hip
    return 60.0


def _swap_coco17_left_right(
    keypoints: np.ndarray,
    scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """翻转后交换 COCO17 左右关节点。"""
    k = keypoints.copy()
    s = scores.copy()
    for a, b in COCO17_FLIP_PAIRS:
        k[[a, b]] = k[[b, a]]
        s[[a, b]] = s[[b, a]]
    return k, s


def _inference_coco17(
    pose_estimator,
    frame: np.ndarray,
    bbox_xyxy: np.ndarray,
    use_flip_test: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """单模型 topdown 推理（可选 flip test）。"""
    from mmengine.registry import init_default_scope
    from mmpose.apis import inference_topdown

    init_default_scope("mmpose")
    pose_results = inference_topdown(
        pose_estimator,
        frame,
        np.array([bbox_xyxy], dtype=np.float32),
        bbox_format="xyxy",
    )
    kpts, kpts_score = parse_pose_result_to_coco17(pose_results)
    if kpts is None:
        return None, None
    if not use_flip_test:
        return kpts, kpts_score

    h, w = frame.shape[:2]
    frame_f = cv2.flip(frame, 1)
    bbox_f = bbox_xyxy.copy().astype(np.float32)
    bbox_f[0] = float((w - 1) - bbox_xyxy[2])
    bbox_f[2] = float((w - 1) - bbox_xyxy[0])
    pose_results_f = inference_topdown(
        pose_estimator,
        frame_f,
        np.array([bbox_f], dtype=np.float32),
        bbox_format="xyxy",
    )
    kpts_f, score_f = parse_pose_result_to_coco17(pose_results_f)
    if kpts_f is None:
        return kpts, kpts_score

    kpts_f = kpts_f.copy()
    kpts_f[:, 0] = float(w - 1) - kpts_f[:, 0]
    kpts_f, score_f = _swap_coco17_left_right(kpts_f, score_f)

    w1 = np.clip(kpts_score, 1e-4, 1.0)[:, None]
    w2 = np.clip(score_f, 1e-4, 1.0)[:, None]
    kpts_mix = (kpts * w1 + kpts_f * w2) / (w1 + w2)
    score_mix = np.maximum(kpts_score, score_f)
    return kpts_mix.astype(np.float32), score_mix.astype(np.float32)


def _fuse_dual_pose(
    k1: Optional[np.ndarray],
    s1: Optional[np.ndarray],
    k2: Optional[np.ndarray],
    s2: Optional[np.ndarray],
    prev_k: Optional[np.ndarray],
    temporal_weight: float = 0.35,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    双模型融合：
    - 每关节在“高置信 + 时序连续”代价下选更优结果；
    - 两模型都高置信且相互接近时做加权平均。
    - 若两模型在关键关节上分歧明显，先做帧级投票，避免“关节拼接式”骨架。
    """
    valid = []
    if k1 is not None and s1 is not None:
        valid.append((k1, s1))
    if k2 is not None and s2 is not None:
        valid.append((k2, s2))
    if len(valid) == 0:
        return None, None
    if len(valid) == 1:
        return valid[0][0], valid[0][1]

    k_a, s_a = valid[0]
    k_b, s_b = valid[1]
    scale = max(_coco_body_scale_px(k_a), _coco_body_scale_px(k_b), 20.0)

    # C5: 帧级分歧仲裁（先投票，再决定是否执行关节级融合）
    crit_a = float(np.mean(s_a[COCO17_CRITICAL_INDICES]))
    crit_b = float(np.mean(s_b[COCO17_CRITICAL_INDICES]))
    if prev_k is None:
        cont_a = 1.0
        cont_b = 1.0
    else:
        move_a = float(np.mean(np.linalg.norm(
            k_a[COCO17_CRITICAL_INDICES] - prev_k[COCO17_CRITICAL_INDICES], axis=1
        )) / scale)
        move_b = float(np.mean(np.linalg.norm(
            k_b[COCO17_CRITICAL_INDICES] - prev_k[COCO17_CRITICAL_INDICES], axis=1
        )) / scale)
        cont_a = float(np.exp(-1.8 * move_a))
        cont_b = float(np.exp(-1.8 * move_b))

    disagree = float(np.mean(np.linalg.norm(
        k_a[COCO17_CRITICAL_INDICES] - k_b[COCO17_CRITICAL_INDICES], axis=1
    )) / scale)
    frame_score_a = 0.72 * crit_a + 0.28 * cont_a
    frame_score_b = 0.72 * crit_b + 0.28 * cont_b
    # 分歧大 + 优劣明显 => 直接选整帧赢家，抑制拼接骨架导致的角度异常
    if disagree >= 0.42 and abs(frame_score_a - frame_score_b) >= 0.04:
        if frame_score_a >= frame_score_b:
            return k_a, s_a
        return k_b, s_b

    out_k = np.zeros((17, 2), dtype=np.float32)
    out_s = np.zeros((17,), dtype=np.float32)

    for j in range(17):
        best_cost = 1e9
        best_xy = None
        best_sc = 0.0
        for k, s in valid:
            conf = float(s[j])
            temporal = 0.0
            if prev_k is not None:
                temporal = float(np.linalg.norm(k[j] - prev_k[j]) / scale)
            cost = (1.0 - conf) * (1.0 - temporal_weight) + min(temporal, 3.0) * temporal_weight
            if cost < best_cost:
                best_cost = cost
                best_xy = k[j]
                best_sc = conf

        conf_a = float(s_a[j])
        conf_b = float(s_b[j])
        dist_ab = float(np.linalg.norm(k_a[j] - k_b[j]) / scale)
        if conf_a >= 0.55 and conf_b >= 0.55 and dist_ab <= 0.25:
            wa = max(conf_a, 1e-4)
            wb = max(conf_b, 1e-4)
            best_xy = (k_a[j] * wa + k_b[j] * wb) / (wa + wb)
            best_sc = max(conf_a, conf_b)

        out_k[j] = best_xy.astype(np.float32)
        out_s[j] = float(best_sc)

    return out_k, out_s


def _critical_mean_conf_coco17(scores: Optional[np.ndarray]) -> float:
    """关键关节平均置信。"""
    if scores is None or len(scores) < 17:
        return 0.0
    return float(np.mean(scores[COCO17_CRITICAL_INDICES]))


def _pose_quality_score(
    keypoints17: Optional[np.ndarray],
    scores17: Optional[np.ndarray],
    prev_keypoints17: Optional[np.ndarray],
) -> float:
    """
    姿态质量打分（越大越好）：
    - 关键关节置信更高；
    - 与上一帧更连续（抑制救援误选）。
    """
    if keypoints17 is None or scores17 is None:
        return -1.0

    crit_conf = _critical_mean_conf_coco17(scores17)
    global_conf = float(np.mean(scores17))
    conf_score = crit_conf * 0.75 + global_conf * 0.25

    if prev_keypoints17 is None:
        continuity = 1.0
    else:
        scale = max(_coco_body_scale_px(keypoints17), 20.0)
        dist = np.linalg.norm(keypoints17[COCO17_CRITICAL_INDICES] - prev_keypoints17[COCO17_CRITICAL_INDICES], axis=1)
        motion = float(np.mean(dist) / scale)
        continuity = float(np.exp(-1.8 * motion))

    return conf_score * 0.78 + continuity * 0.22


def stabilize_by_conf_and_step(
    skeleton: np.ndarray,
    conf: np.ndarray,
    low_conf_thr: float = 0.35,
    max_step_ratio: float = 0.35,
) -> np.ndarray:
    """
    时序稳定化：
    1) 低置信关节回退到上一帧
    2) 限制单帧最大位移（防跳点）
    """
    out = skeleton.copy()
    T, J, _ = out.shape
    if T <= 1:
        return out

    for t in range(1, T):
        prev_xy = out[t - 1, :, :2]
        cur_xy = out[t, :, :2]
        scale = _body_scale(prev_xy)
        max_step = max(scale * max_step_ratio, 0.01)

        for j in range(J):
            if conf[t, j] < low_conf_thr:
                cur_xy[j] = prev_xy[j]
                continue

            delta = cur_xy[j] - prev_xy[j]
            dn = float(np.linalg.norm(delta))
            if dn > max_step and dn > 1e-8:
                cur_xy[j] = prev_xy[j] + delta / dn * max_step
        out[t, :, :2] = cur_xy

    return out


def temporal_predictive_smooth(
    skeleton: np.ndarray,
    conf: np.ndarray,
    low_conf_thr: float = 0.35,
    vel_momentum: float = 0.75,
    min_blend: float = 0.20,
    max_blend: float = 0.90,
    max_step_ratio: float = 0.42,
) -> np.ndarray:
    """
    预测式时序平滑（前向）：
    - 高置信帧跟随观测，低置信帧更依赖速度预测；
    - 限制单帧最大步长，抑制明显跳变。
    """
    out = skeleton.copy()
    T, J, _ = out.shape
    if T <= 1:
        return out

    vel = np.zeros((J, 2), dtype=np.float32)
    for t in range(1, T):
        prev_xy = out[t - 1, :, :2]
        cur_xy = out[t, :, :2]
        pred_xy = prev_xy + vel
        scale = _body_scale(prev_xy)
        max_step = max(scale * max_step_ratio, 0.012)

        new_xy = cur_xy.copy()
        for j in range(J):
            c = float(conf[t, j])
            if c < low_conf_thr:
                mixed = pred_xy[j]
            else:
                denom = max(1e-6, 1.0 - low_conf_thr)
                c01 = min(max((c - low_conf_thr) / denom, 0.0), 1.0)
                alpha = min_blend + (max_blend - min_blend) * c01
                mixed = cur_xy[j] * alpha + pred_xy[j] * (1.0 - alpha)

            delta = mixed - prev_xy[j]
            dn = float(np.linalg.norm(delta))
            if dn > max_step and dn > 1e-8:
                mixed = prev_xy[j] + delta / dn * max_step

            new_xy[j] = mixed
            vel[j] = vel[j] * vel_momentum + (new_xy[j] - prev_xy[j]) * (1.0 - vel_momentum)

        out[t, :, :2] = new_xy
    return out


def temporal_refine_bidirectional(
    skeleton: np.ndarray,
    conf: np.ndarray,
    low_conf_thr: float = 0.35,
) -> np.ndarray:
    """双向预测平滑并融合，减少单向滤波滞后和反应过冲。"""
    fw = temporal_predictive_smooth(skeleton, conf, low_conf_thr=low_conf_thr)
    bw = temporal_predictive_smooth(skeleton[::-1], conf[::-1], low_conf_thr=low_conf_thr)[::-1]
    ref = (fw + bw) * 0.5

    out = skeleton.copy()
    w_keep = np.clip((conf - 0.60) / 0.35, 0.0, 1.0) * 0.65
    out[:, :, :2] = skeleton[:, :, :2] * w_keep[:, :, None] + ref[:, :, :2] * (1.0 - w_keep[:, :, None])
    return out


def repair_short_unstable_segments(
    skeleton: np.ndarray,
    conf: np.ndarray,
    low_conf_thr: float = 0.45,
    max_gap: int = 8,
    root_jump_ratio: float = 0.55,
) -> np.ndarray:
    """
    修复短时不稳定段：
    - 当 root 突跳且全局置信低时，标记为不稳定帧；
    - 对短片段做前后稳定帧插值。
    """
    out = skeleton.copy()
    T = out.shape[0]
    if T <= 3:
        return out

    root = 0.5 * (out[:, 23, :2] + out[:, 24, :2])
    conf_mean = conf.mean(axis=1)
    unstable = np.zeros((T,), dtype=bool)
    for t in range(1, T):
        scale = _body_scale(out[t - 1, :, :2])
        jump = float(np.linalg.norm(root[t] - root[t - 1]))
        if jump > max(scale * root_jump_ratio, 0.018) and conf_mean[t] < low_conf_thr:
            unstable[t] = True

    t = 0
    while t < T:
        if not unstable[t]:
            t += 1
            continue
        end = t
        while end < T and unstable[end]:
            end += 1
        gap = end - t
        left = t - 1
        right = end
        if gap <= max_gap and left >= 0 and right < T:
            for k, fr in enumerate(range(t, end)):
                alpha = (k + 1) / (gap + 1)
                out[fr, :, :2] = out[left, :, :2] * (1.0 - alpha) + out[right, :, :2] * alpha
        t = end

    return out


def suppress_low_conf_spikes(
    skeleton: np.ndarray,
    conf: np.ndarray,
    low_conf_thr: float = 0.45,
    max_step_ratio: float = 0.25,
    median_window: int = 5,
) -> np.ndarray:
    """
    低置信尖峰抑制：
    - 仅处理低置信关节；
    - 若相对上一帧位移过大，先回退到局部中位轨迹，再做最大步长裁剪。
    """
    out = skeleton.copy()
    T, J, _ = out.shape
    if T <= 2:
        return out

    win = max(3, int(median_window))
    if win % 2 == 0:
        win += 1
    half = win // 2

    for t in range(1, T):
        prev_xy = out[t - 1, :, :2]
        cur_xy = out[t, :, :2]
        scale = _body_scale(prev_xy)
        max_step = max(scale * max_step_ratio, 0.008)

        l = max(0, t - half)
        r = min(T, t + half + 1)
        local_med = np.median(out[l:r, :, :2], axis=0)

        for j in range(J):
            if conf[t, j] >= low_conf_thr:
                continue

            delta = cur_xy[j] - prev_xy[j]
            dn = float(np.linalg.norm(delta))
            if dn <= max_step:
                continue

            cur_xy[j] = local_med[j]
            delta2 = cur_xy[j] - prev_xy[j]
            dn2 = float(np.linalg.norm(delta2))
            if dn2 > max_step and dn2 > 1e-8:
                cur_xy[j] = prev_xy[j] + delta2 / dn2 * max_step

        out[t, :, :2] = cur_xy

    return out


def _frame_center_xy(xy33: np.ndarray, conf33: np.ndarray, vis_thr: float = 0.20) -> np.ndarray:
    """估计单帧身体中心（优先髋中心，其次肩中心）。"""
    if conf33[23] >= vis_thr and conf33[24] >= vis_thr:
        return (xy33[23] + xy33[24]) * 0.5
    if conf33[11] >= vis_thr and conf33[12] >= vis_thr:
        return (xy33[11] + xy33[12]) * 0.5

    cand = []
    for j in (11, 12, 23, 24):
        if conf33[j] >= vis_thr:
            cand.append(xy33[j])
    if len(cand) > 0:
        return np.mean(np.stack(cand, axis=0), axis=0)
    return np.array([0.5, 0.5], dtype=np.float64)


def repair_occlusion_by_symmetry(
    skeleton: np.ndarray,
    conf: np.ndarray,
    low_conf_thr: float = 0.22,
    high_conf_thr: float = 0.60,
    conf_boost: float = 0.55,
    blend: float = 0.80,
    max_step_ratio: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    遮挡对称修复（单侧可见 -> 另一侧镜像补点）：
    - 仅在一侧低置信且对侧高置信时触发；
    - 镜像后做步长限制，避免引入新跳变；
    - 对修复点置信做温和提升，降低 vfr/cjv 的误杀概率。
    """
    out = skeleton.copy()
    out_conf = conf.copy()
    T = out.shape[0]
    if T <= 0:
        return out, out_conf

    blend = float(np.clip(blend, 0.0, 1.0))
    conf_boost = float(np.clip(conf_boost, 0.0, 1.0))

    for t in range(T):
        xy = out[t, :, :2]
        c = out_conf[t]
        center = _frame_center_xy(xy, c, vis_thr=max(0.15, low_conf_thr * 0.8))
        prev_xy = out[t - 1, :, :2] if t > 0 else None
        scale = _body_scale(prev_xy if prev_xy is not None else xy)
        max_step = max(scale * max_step_ratio, 0.012)

        def _repair(dst: int, src: int):
            nonlocal xy, c
            # src -> dst 镜像
            mirrored = xy[src].copy()
            mirrored[0] = 2.0 * center[0] - mirrored[0]

            if c[dst] > 0.0:
                candidate = xy[dst] * (1.0 - blend) + mirrored * blend
            else:
                candidate = mirrored

            if prev_xy is not None:
                delta = candidate - prev_xy[dst]
                dn = float(np.linalg.norm(delta))
                if dn > max_step and dn > 1e-8:
                    candidate = prev_xy[dst] + delta / dn * max_step

            xy[dst] = candidate
            src_conf = float(np.clip(c[src], 0.0, 1.0))
            c[dst] = max(float(c[dst]), min(1.0, max(conf_boost, src_conf * 0.85)))

        for left, right in SYMMETRY_PAIRS_MP33:
            cl = float(c[left])
            cr = float(c[right])
            if cl < low_conf_thr and cr >= high_conf_thr:
                _repair(left, right)
            elif cr < low_conf_thr and cl >= high_conf_thr:
                _repair(right, left)

        out[t, :, :2] = xy
        out_conf[t] = c

    return out, out_conf


def adaptive_conf_motion_filter(
    skeleton: np.ndarray,
    conf: np.ndarray,
    low_conf_thr: float = 0.35,
    base_alpha: float = 0.18,
    max_alpha: float = 0.72,
    motion_ratio: float = 0.35,
    low_conf_alpha_scale: float = 0.45,
    vel_momentum: float = 0.72,
    max_step_ratio: float = 0.45,
) -> np.ndarray:
    """
    自适应时序滤波（前向）：
    - 速度大时提高跟随，速度小时增强平滑；
    - 低置信点更依赖预测轨迹；
    - 限制单帧步长，抑制尖峰抖动。
    """
    out = skeleton.copy()
    T, J, _ = out.shape
    if T <= 1:
        return out

    vel = np.zeros((J, 2), dtype=np.float64)
    motion_ratio = max(float(motion_ratio), 1e-4)
    for t in range(1, T):
        prev_xy = out[t - 1, :, :2]
        cur_xy = out[t, :, :2]
        pred_xy = prev_xy + vel
        scale = _body_scale(prev_xy)
        max_step = max(scale * max_step_ratio, 0.012)

        nxt = cur_xy.copy()
        for j in range(J):
            speed = float(np.linalg.norm(cur_xy[j] - prev_xy[j])) / max(scale, 1e-6)
            speed01 = min(max(speed / motion_ratio, 0.0), 1.0)
            alpha = base_alpha + (max_alpha - base_alpha) * speed01

            cj = float(np.clip(conf[t, j], 0.0, 1.0))
            if cj < low_conf_thr:
                alpha *= low_conf_alpha_scale
            else:
                alpha *= (0.65 + 0.35 * cj)
            alpha = float(np.clip(alpha, 0.03, 0.95))

            fused = cur_xy[j] * alpha + pred_xy[j] * (1.0 - alpha)
            delta = fused - prev_xy[j]
            dn = float(np.linalg.norm(delta))
            if dn > max_step and dn > 1e-8:
                fused = prev_xy[j] + delta / dn * max_step

            nxt[j] = fused
            vel[j] = vel[j] * vel_momentum + (nxt[j] - prev_xy[j]) * (1.0 - vel_momentum)

        out[t, :, :2] = nxt
    return out


def adaptive_conf_motion_filter_bidirectional(
    skeleton: np.ndarray,
    conf: np.ndarray,
    low_conf_thr: float = 0.35,
    base_alpha: float = 0.18,
    max_alpha: float = 0.72,
    motion_ratio: float = 0.35,
) -> np.ndarray:
    """双向自适应滤波融合，减少单向滞后。"""
    fw = adaptive_conf_motion_filter(
        skeleton,
        conf,
        low_conf_thr=low_conf_thr,
        base_alpha=base_alpha,
        max_alpha=max_alpha,
        motion_ratio=motion_ratio,
    )
    bw = adaptive_conf_motion_filter(
        skeleton[::-1],
        conf[::-1],
        low_conf_thr=low_conf_thr,
        base_alpha=base_alpha,
        max_alpha=max_alpha,
        motion_ratio=motion_ratio,
    )[::-1]
    ref = (fw + bw) * 0.5

    out = skeleton.copy()
    keep = np.clip((conf - 0.60) / 0.30, 0.0, 1.0) * 0.72
    out[:, :, :2] = skeleton[:, :, :2] * keep[:, :, None] + ref[:, :, :2] * (1.0 - keep[:, :, None])
    return out


def repair_impossible_angles(
    skeleton: np.ndarray,
    conf: np.ndarray,
    vis_thr: float = 0.20,
    low_conf_thr: float = 0.55,
    max_iter: int = 2,
) -> np.ndarray:
    """
    低置信角度修复：
    - 当三元组角度超出生理范围时，仅回退三元组中最低置信关节到上一帧；
    - 避免改写高置信真实动作，主要针对遮挡/抖动导致的假异常。
    """
    out = skeleton.copy()
    T = out.shape[0]
    if T <= 1:
        return out

    for _ in range(max(1, int(max_iter))):
        changed = 0
        for t in range(1, T):
            for triple, (lo, hi) in ANGLE_TRIPLES_RANGE.items():
                a, b, c = triple
                cvals = conf[t, [a, b, c]]
                if np.any(cvals < vis_thr):
                    continue

                ang = _angle_deg_2d(out[t, a, :2], out[t, b, :2], out[t, c, :2])
                if ang < 0 or (lo <= ang <= hi):
                    continue

                min_i = int(np.argmin(cvals))
                tgt_joint = (a, b, c)[min_i]
                if cvals[min_i] >= low_conf_thr:
                    continue

                out[t, tgt_joint, :2] = out[t - 1, tgt_joint, :2]
                changed += 1

        if changed == 0:
            break

    return out


def enforce_bone_length_consistency(
    skeleton: np.ndarray,
    conf: np.ndarray,
    vis_thr: float = 0.20,
    low_conf_for_fix: float = 0.60,
    dev_ratio: float = 0.35,
) -> np.ndarray:
    """
    骨长一致性回退：
    - 先估计每段骨长的中位数
    - 对明显异常且低置信的子关节，回退到目标骨长位置
    """
    out = skeleton.copy()
    T = out.shape[0]
    if T <= 1:
        return out

    target_len = {}
    for a, b in BONE_PAIRS:
        valid = (conf[:, a] >= vis_thr) & (conf[:, b] >= vis_thr)
        if valid.sum() < 5:
            continue
        lens = np.linalg.norm(out[valid, a, :2] - out[valid, b, :2], axis=1)
        med = float(np.median(lens))
        if med > 1e-6:
            target_len[(a, b)] = med

    for t in range(T):
        for a, b in BONE_PAIRS:
            tgt = target_len.get((a, b))
            if tgt is None:
                continue
            p = out[t, a, :2]
            c = out[t, b, :2]
            v = c - p
            ln = float(np.linalg.norm(v))
            if ln < 1e-8:
                continue
            if ln <= tgt * (1 + dev_ratio) and ln >= tgt * (1 - dev_ratio):
                continue

            # 仅在低置信段进行回退，避免过度改写高置信动作细节
            if conf[t, a] >= low_conf_for_fix and conf[t, b] >= low_conf_for_fix:
                continue

            out[t, b, :2] = p + v / ln * tgt
    return out


def extract_skeleton_from_video_gpu(
    video_path: str,
    detector,
    pose_estimator,
    pose_estimator_aux,
    target_fps: Optional[float] = None,
    bbox_thr: float = 0.30,
    track_iou_thr: float = 0.30,
    min_bbox_area: float = 32 * 32,
    use_flip_test: bool = False,
    bbox_expand_ratio: float = 0.10,
    bbox_smooth_alpha: float = 0.75,
    max_bbox_miss: int = 10,
    max_pose_miss: int = 6,
    carry_conf_decay: float = 0.55,
    runtime_profile: bool = False,
    cuda_debug_every: int = 0,
    enable_strong_rescue: bool = False,
    rescue_critical_conf_thr: float = 0.45,
    rescue_expand_ratio: float = 0.30,
    rescue_min_improve: float = 0.03,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, Dict[str, float]]:
    """
    逐帧执行：检测 -> 主体跟踪 -> topdown姿态。

    返回:
        skeleton: (T,33,3)
        conf:     (T,33)
        mask:     (T,33)
        actual_fps: float
    """
    from mmengine.registry import init_default_scope

    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0:
        src_fps = 30.0
    interval = max(1, round(src_fps / target_fps)) if target_fps else 1
    actual_fps = src_fps / interval

    skeletons, confs, masks = [], [], []
    prev_bbox = None
    prev_kpts17 = None
    prev_joints33 = None
    prev_conf33 = None
    bbox_miss_count = 0
    pose_miss_count = 0
    bbox_smooth_alpha = float(np.clip(bbox_smooth_alpha, 0.0, 1.0))
    carry_conf_decay = float(np.clip(carry_conf_decay, 0.05, 0.95))
    max_bbox_miss = max(0, int(max_bbox_miss))
    max_pose_miss = max(0, int(max_pose_miss))
    frame_idx = 0

    # 运行期统计：用于验证是否真实发生 GPU 推理
    det_time_sum = 0.0
    pose_time_sum = 0.0
    prof_frames = 0
    det_infer_calls = 0
    pose_infer_calls = 0
    rescue_trigger_count = 0
    rescue_accept_count = 0
    cuda_idx = -1
    torch_mod = None
    if runtime_profile:
        try:
            import torch as _torch
            torch_mod = _torch
            cuda_idx = parse_cuda_index(model_device_str(pose_estimator))
            if cuda_idx >= 0 and torch_mod.cuda.is_available():
                torch_mod.cuda.reset_peak_memory_stats(cuda_idx)
        except Exception:
            torch_mod = None
            cuda_idx = -1
    cuda_debug_every = max(0, int(cuda_debug_every))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval != 0:
            frame_idx += 1
            continue

        h, w = frame.shape[:2]
        joints33 = np.zeros((33, 3), dtype=np.float64)
        conf33 = np.zeros((33,), dtype=np.float32)
        mask33 = np.zeros((33,), dtype=bool)

        bbox = None

        # 检测模式：RTMDet + 短时丢检恢复；降级模式：上一帧bbox或全图bbox
        if detector is not None:
            from mmdet.apis import inference_detector
            # mmdet 与 mmpose 共用 mmengine registry，需要显式切回 mmdet scope
            init_default_scope("mmdet")
            t_det0 = None
            if runtime_profile:
                t_det0 = time.perf_counter()
                if torch_mod is not None and cuda_idx >= 0 and torch_mod.cuda.is_available():
                    torch_mod.cuda.synchronize(cuda_idx)
            det_result = inference_detector(detector, frame)
            det_infer_calls += 1
            if runtime_profile and t_det0 is not None:
                if torch_mod is not None and cuda_idx >= 0 and torch_mod.cuda.is_available():
                    torch_mod.cuda.synchronize(cuda_idx)
                det_time_sum += (time.perf_counter() - t_det0)
            bbox_det = None
            pred = getattr(det_result, "pred_instances", None)
            if pred is not None and hasattr(pred, "bboxes"):
                bboxes = to_numpy(pred.bboxes)
                scores = to_numpy(pred.scores)
                labels = to_numpy(pred.labels)
                bbox_det = select_main_person_bbox(
                    bboxes=bboxes,
                    scores=scores,
                    labels=labels,
                    prev_bbox=prev_bbox,
                    bbox_thr=bbox_thr,
                    track_iou_thr=track_iou_thr,
                    min_bbox_area=min_bbox_area,
                )
            bbox_det = _sanitize_bbox_xyxy(bbox_det, w, h)
            if bbox_det is not None:
                bbox = _blend_bbox_xyxy(prev_bbox, bbox_det, bbox_smooth_alpha)
                bbox = _expand_bbox_xyxy(bbox, w, h, bbox_expand_ratio)
                bbox_miss_count = 0
            elif prev_bbox is not None and bbox_miss_count < max_bbox_miss:
                # 短时丢检时沿用历史框，减轻遮挡导致的瞬时断裂
                bbox = _expand_bbox_xyxy(prev_bbox, w, h, max(0.0, bbox_expand_ratio * 0.5))
                bbox_miss_count += 1
            else:
                bbox = None
                bbox_miss_count = 0
        else:
            if prev_bbox is not None:
                bbox = _expand_bbox_xyxy(prev_bbox, w, h, max(0.0, bbox_expand_ratio * 0.35))
            if bbox is None:
                bbox = np.array([0.0, 0.0, float(w - 1), float(h - 1)], dtype=np.float32)

        if bbox is not None:
            # top-down 姿态推理前切回 mmpose scope
            init_default_scope("mmpose")
            t_pose0 = None
            if runtime_profile:
                t_pose0 = time.perf_counter()
                if torch_mod is not None and cuda_idx >= 0 and torch_mod.cuda.is_available():
                    torch_mod.cuda.synchronize(cuda_idx)
            k1, s1 = _inference_coco17(
                pose_estimator=pose_estimator,
                frame=frame,
                bbox_xyxy=bbox,
                use_flip_test=use_flip_test,
            )
            pose_infer_calls += 1
            if pose_estimator_aux is not None:
                k2, s2 = _inference_coco17(
                    pose_estimator=pose_estimator_aux,
                    frame=frame,
                    bbox_xyxy=bbox,
                    use_flip_test=use_flip_test,
                )
                pose_infer_calls += 1
            else:
                k2, s2 = None, None
            kpts, kpts_score = _fuse_dual_pose(k1, s1, k2, s2, prev_kpts17)

            # 强化救援：关键关节置信过低时，对扩框做二次推理并择优替换
            if enable_strong_rescue:
                crit_conf = _critical_mean_conf_coco17(kpts_score)
                need_rescue = (kpts is None) or (crit_conf < rescue_critical_conf_thr)
                if need_rescue:
                    rescue_trigger_count += 1
                    bbox_rescue = _expand_bbox_xyxy(
                        bbox, w, h, expand_ratio=max(0.0, rescue_expand_ratio)
                    )
                    if bbox_rescue is not None:
                        kr1, sr1 = _inference_coco17(
                            pose_estimator=pose_estimator,
                            frame=frame,
                            bbox_xyxy=bbox_rescue,
                            use_flip_test=use_flip_test,
                        )
                        pose_infer_calls += 1
                        if pose_estimator_aux is not None:
                            kr2, sr2 = _inference_coco17(
                                pose_estimator=pose_estimator_aux,
                                frame=frame,
                                bbox_xyxy=bbox_rescue,
                                use_flip_test=use_flip_test,
                            )
                            pose_infer_calls += 1
                        else:
                            kr2, sr2 = None, None
                        k_res, s_res = _fuse_dual_pose(kr1, sr1, kr2, sr2, prev_kpts17)
                        if k_res is not None:
                            if kpts is None:
                                kpts, kpts_score = k_res, s_res
                                rescue_accept_count += 1
                            else:
                                q_base = _pose_quality_score(kpts, kpts_score, prev_kpts17)
                                q_res = _pose_quality_score(k_res, s_res, prev_kpts17)
                                if q_res > q_base + rescue_min_improve:
                                    kpts, kpts_score = k_res, s_res
                                    rescue_accept_count += 1

            if runtime_profile and t_pose0 is not None:
                if torch_mod is not None and cuda_idx >= 0 and torch_mod.cuda.is_available():
                    torch_mod.cuda.synchronize(cuda_idx)
                pose_time_sum += (time.perf_counter() - t_pose0)
            if kpts is not None:
                joints33, conf33, mask33 = coco17_to_mediapipe33(kpts, kpts_score, w, h)
                prev_kpts17 = kpts.copy()
                prev_joints33 = joints33.copy()
                prev_conf33 = conf33.copy()
                pose_miss_count = 0
                if detector is not None:
                    prev_bbox = bbox.copy()
                else:
                    # 无检测器时使用关键点估框进行帧间跟踪
                    est = bbox_from_keypoints(kpts, kpts_score, w, h)
                    if est is not None:
                        prev_bbox = _blend_bbox_xyxy(prev_bbox, est, bbox_smooth_alpha)
                    else:
                        prev_bbox = bbox.copy()
            else:
                if prev_joints33 is not None and pose_miss_count < max_pose_miss:
                    joints33 = prev_joints33.copy()
                    conf33 = np.clip(prev_conf33 * carry_conf_decay, 0.0, 1.0)
                    # 回填帧标记为非原始可见，避免审计误当真值观测
                    mask33 = np.zeros((33,), dtype=bool)
                    prev_conf33 = conf33.copy()
                    pose_miss_count += 1
                else:
                    prev_kpts17 = None
                    prev_joints33 = None
                    prev_conf33 = None
                    pose_miss_count = 0
                    if detector is not None:
                        prev_bbox = None
        else:
            if prev_joints33 is not None and pose_miss_count < max_pose_miss:
                joints33 = prev_joints33.copy()
                conf33 = np.clip(prev_conf33 * carry_conf_decay, 0.0, 1.0)
                mask33 = np.zeros((33,), dtype=bool)
                prev_conf33 = conf33.copy()
                pose_miss_count += 1
            else:
                prev_bbox = None
                prev_kpts17 = None
                prev_joints33 = None
                prev_conf33 = None
                pose_miss_count = 0

        skeletons.append(joints33)
        confs.append(conf33)
        masks.append(mask33)
        if runtime_profile:
            prof_frames += 1
            if (
                cuda_debug_every > 0
                and (prof_frames % cuda_debug_every == 0)
                and torch_mod is not None
                and cuda_idx >= 0
                and torch_mod.cuda.is_available()
            ):
                torch_mod.cuda.synchronize(cuda_idx)
                cur_alloc = torch_mod.cuda.memory_allocated(cuda_idx) / (1024 ** 2)
                cur_reserved = torch_mod.cuda.memory_reserved(cuda_idx) / (1024 ** 2)
                print(
                    f"[CUDA-DEBUG] frame={prof_frames} alloc={cur_alloc:.1f}MB "
                    f"reserved={cur_reserved:.1f}MB det_calls={det_infer_calls} pose_calls={pose_infer_calls}"
                )
        frame_idx += 1

    cap.release()
    runtime_stats: Dict[str, float] = {}
    if runtime_profile:
        runtime_stats["profile_frames"] = float(prof_frames)
        runtime_stats["det_ms_per_frame"] = float(det_time_sum * 1000.0 / max(prof_frames, 1))
        runtime_stats["pose_ms_per_frame"] = float(pose_time_sum * 1000.0 / max(prof_frames, 1))
        runtime_stats["det_infer_calls"] = float(det_infer_calls)
        runtime_stats["pose_infer_calls"] = float(pose_infer_calls)
        runtime_stats["rescue_trigger_count"] = float(rescue_trigger_count)
        runtime_stats["rescue_accept_count"] = float(rescue_accept_count)
        if torch_mod is not None and cuda_idx >= 0 and torch_mod.cuda.is_available():
            runtime_stats["gpu_peak_mem_mb"] = float(
                torch_mod.cuda.max_memory_allocated(cuda_idx) / (1024 ** 2)
            )
        else:
            runtime_stats["gpu_peak_mem_mb"] = 0.0

    return (
        np.array(skeletons, dtype=np.float64),
        np.array(confs, dtype=np.float32),
        np.array(masks, dtype=bool),
        float(actual_fps),
        runtime_stats,
    )


def process_one_video(
    video_path: str,
    out_dir: str,
    detector,
    pose_estimator,
    pose_estimator_aux,
    target_fps: Optional[float],
    vis_thresh: float,
    max_interp_gap: int,
    smooth_window: int,
    smooth_poly: int,
    stabilize_low_conf_thr: float,
    stabilize_max_step_ratio: float,
    bone_fix_dev_ratio: float,
    disable_post_stabilize: bool,
    disable_advanced_temporal_refine: bool,
    unstable_max_gap: int,
    disable_occlusion_upgrade: bool,
    occlusion_low_conf_thr: float,
    occlusion_high_conf_thr: float,
    occlusion_conf_boost: float,
    occlusion_blend: float,
    adaptive_base_alpha: float,
    adaptive_max_alpha: float,
    adaptive_motion_ratio: float,
    bbox_thr: float,
    track_iou_thr: float,
    min_bbox_area: float,
    use_flip_test: bool,
    bbox_expand_ratio: float,
    bbox_smooth_alpha: float,
    max_bbox_miss: int,
    max_pose_miss: int,
    carry_conf_decay: float,
    runtime_profile: bool,
    cuda_debug_every: int,
    enable_strong_rescue: bool,
    rescue_critical_conf_thr: float,
    rescue_expand_ratio: float,
    rescue_min_improve: float,
    force: bool = False,
) -> dict:
    """单视频处理并保存产物。"""
    stem = os.path.splitext(os.path.basename(video_path))[0]
    out_npy = os.path.join(out_dir, stem + ".npy")
    out_conf = os.path.join(out_dir, stem + "_conf.npy")
    out_mask = os.path.join(out_dir, stem + "_mask.npy")

    if os.path.exists(out_npy) and not force:
        return {
            "video_name": os.path.basename(video_path),
            "npy_name": stem + ".npy",
            "status": "skipped_exists",
            "reason": "",
        }

    try:
        skeleton, conf, mask, actual_fps, runtime_stats = extract_skeleton_from_video_gpu(
            video_path=video_path,
            detector=detector,
            pose_estimator=pose_estimator,
            pose_estimator_aux=pose_estimator_aux,
            target_fps=target_fps,
            bbox_thr=bbox_thr,
            track_iou_thr=track_iou_thr,
            min_bbox_area=min_bbox_area,
            use_flip_test=use_flip_test,
            bbox_expand_ratio=bbox_expand_ratio,
            bbox_smooth_alpha=bbox_smooth_alpha,
            max_bbox_miss=max_bbox_miss,
            max_pose_miss=max_pose_miss,
            carry_conf_decay=carry_conf_decay,
            runtime_profile=runtime_profile,
            cuda_debug_every=cuda_debug_every,
            enable_strong_rescue=enable_strong_rescue,
            rescue_critical_conf_thr=rescue_critical_conf_thr,
            rescue_expand_ratio=rescue_expand_ratio,
            rescue_min_improve=rescue_min_improve,
        )

        # 与现有流程对齐：可见性阈值插值 + 平滑
        skeleton = interpolate_missing_frames_v2(
            skeleton, conf, vis_threshold=vis_thresh, max_gap=max_interp_gap)
        if not disable_occlusion_upgrade:
            skeleton, conf = repair_occlusion_by_symmetry(
                skeleton,
                conf,
                low_conf_thr=occlusion_low_conf_thr,
                high_conf_thr=occlusion_high_conf_thr,
                conf_boost=occlusion_conf_boost,
                blend=occlusion_blend,
                max_step_ratio=max(0.30, stabilize_max_step_ratio),
            )
            skeleton = adaptive_conf_motion_filter_bidirectional(
                skeleton,
                conf,
                low_conf_thr=max(stabilize_low_conf_thr, occlusion_low_conf_thr),
                base_alpha=adaptive_base_alpha,
                max_alpha=adaptive_max_alpha,
                motion_ratio=adaptive_motion_ratio,
            )
        if not disable_post_stabilize:
            skeleton = stabilize_by_conf_and_step(
                skeleton, conf,
                low_conf_thr=stabilize_low_conf_thr,
                max_step_ratio=stabilize_max_step_ratio,
            )
            skeleton = suppress_low_conf_spikes(
                skeleton, conf,
                low_conf_thr=max(stabilize_low_conf_thr, 0.45),
                max_step_ratio=max(0.20, stabilize_max_step_ratio * 0.8),
            )
            if not disable_advanced_temporal_refine:
                skeleton = temporal_refine_bidirectional(
                    skeleton, conf,
                    low_conf_thr=max(stabilize_low_conf_thr, 0.35),
                )
                skeleton = repair_short_unstable_segments(
                    skeleton, conf,
                    low_conf_thr=max(stabilize_low_conf_thr, 0.45),
                    max_gap=unstable_max_gap,
                )
        skeleton = smooth_skeleton(skeleton, smooth_window, smooth_poly)
        if not disable_post_stabilize:
            skeleton = repair_impossible_angles(
                skeleton, conf,
                vis_thr=vis_thresh,
                low_conf_thr=max(stabilize_low_conf_thr, 0.55),
                max_iter=2,
            )
            skeleton = enforce_bone_length_consistency(
                skeleton, conf,
                vis_thr=vis_thresh,
                dev_ratio=bone_fix_dev_ratio,
            )
            skeleton = suppress_low_conf_spikes(
                skeleton, conf,
                low_conf_thr=max(stabilize_low_conf_thr, 0.50),
                max_step_ratio=max(0.16, stabilize_max_step_ratio * 0.6),
            )

        os.makedirs(out_dir, exist_ok=True)
        np.save(out_npy, skeleton.astype(np.float64))
        np.save(out_conf, conf.astype(np.float32))
        np.save(out_mask, mask.astype(bool))

        row = {
            "video_name": os.path.basename(video_path),
            "npy_name": stem + ".npy",
            "status": "ok",
            "reason": "",
            "frames": int(len(skeleton)),
            "fps": round(actual_fps, 2),
            "zero_frame_rate": round(zero_frame_rate(skeleton), 4),
        }
        if runtime_profile:
            row["det_ms_per_frame"] = round(float(runtime_stats.get("det_ms_per_frame", 0.0)), 3)
            row["pose_ms_per_frame"] = round(float(runtime_stats.get("pose_ms_per_frame", 0.0)), 3)
            row["gpu_peak_mem_mb"] = round(float(runtime_stats.get("gpu_peak_mem_mb", 0.0)), 1)
            row["det_infer_calls"] = int(round(float(runtime_stats.get("det_infer_calls", 0.0))))
            row["pose_infer_calls"] = int(round(float(runtime_stats.get("pose_infer_calls", 0.0))))
            row["rescue_trigger_count"] = int(round(float(runtime_stats.get("rescue_trigger_count", 0.0))))
            row["rescue_accept_count"] = int(round(float(runtime_stats.get("rescue_accept_count", 0.0))))
        return row
    except Exception as e:
        return {
            "video_name": os.path.basename(video_path),
            "npy_name": stem + ".npy",
            "status": "error",
            "reason": str(e) if str(e) else repr(e),
        }


def read_split_map(splits_dir: str) -> Dict[str, str]:
    split_map = {}
    for split_name, fname in [
        ("train", "train_keys.json"),
        ("valid", "val_keys.json"),
        ("test", "test_keys.json"),
    ]:
        fpath = os.path.join(splits_dir, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            keys = json.load(f)
        for k in keys:
            split_map[str(k)] = split_name
    return split_map


def collect_llsp_items(split_filter: Optional[str] = None) -> List[Tuple[str, str]]:
    items = []
    splits = [split_filter] if split_filter else ["train", "valid", "test"]
    for split in splits:
        vdir = cfg.LLSP_VIDEO_DIRS[split]
        if not os.path.isdir(vdir):
            continue
        for fn in os.listdir(vdir):
            if fn.lower().endswith(".mp4"):
                items.append((os.path.join(vdir, fn), split))
    return items


def collect_faqa_items(
    split_filter: Optional[str] = None,
    action_filter: Optional[str] = None,
) -> List[Tuple[str, str, str]]:
    items = []
    for action, video_dir, splits_dir in [
        ("OHP", cfg.FAQA_OHP_VIDEO_DIR, cfg.FAQA_OHP_SPLITS_DIR),
        ("Squat", cfg.FAQA_SQ_VIDEO_DIR, cfg.FAQA_SQ_SPLITS_DIR),
    ]:
        if action_filter and action != action_filter:
            continue
        if not os.path.isdir(video_dir):
            continue
        split_map = read_split_map(splits_dir)
        for fn in os.listdir(video_dir):
            if not fn.lower().endswith(".mp4"):
                continue
            stem = os.path.splitext(fn)[0]
            split = split_map.get(stem, "train")
            if split_filter and split != split_filter:
                continue
            items.append((os.path.join(video_dir, fn), action, split))
    return items


def run_llsp(
    detector,
    pose_estimator,
    pose_estimator_aux,
    split_filter: Optional[str],
    force: bool,
    target_fps: Optional[float],
    vis_thresh: float,
    max_interp_gap: int,
    smooth_window: int,
    smooth_poly: int,
    stabilize_low_conf_thr: float,
    stabilize_max_step_ratio: float,
    bone_fix_dev_ratio: float,
    disable_post_stabilize: bool,
    disable_advanced_temporal_refine: bool,
    unstable_max_gap: int,
    disable_occlusion_upgrade: bool,
    occlusion_low_conf_thr: float,
    occlusion_high_conf_thr: float,
    occlusion_conf_boost: float,
    occlusion_blend: float,
    adaptive_base_alpha: float,
    adaptive_max_alpha: float,
    adaptive_motion_ratio: float,
    bbox_thr: float,
    track_iou_thr: float,
    min_bbox_area: float,
    use_flip_test: bool,
    bbox_expand_ratio: float,
    bbox_smooth_alpha: float,
    max_bbox_miss: int,
    max_pose_miss: int,
    carry_conf_decay: float,
    runtime_profile: bool,
    cuda_debug_every: int,
    enable_strong_rescue: bool,
    rescue_critical_conf_thr: float,
    rescue_expand_ratio: float,
    rescue_min_improve: float,
    limit: Optional[int],
    output_layout: Dict[str, object],
):
    items = collect_llsp_items(split_filter)
    if limit is not None:
        items = items[:limit]
    print(f"[LLSP-GPU] 待处理视频: {len(items)}")

    rows = []
    for video_path, split in tqdm(items, ncols=80, desc="LLSP-GPU"):
        out_dir = output_layout["llsp_skel"][split]
        row = process_one_video(
            video_path=video_path,
            out_dir=out_dir,
            detector=detector,
            pose_estimator=pose_estimator,
            pose_estimator_aux=pose_estimator_aux,
            target_fps=target_fps,
            vis_thresh=vis_thresh,
            max_interp_gap=max_interp_gap,
            smooth_window=smooth_window,
            smooth_poly=smooth_poly,
            stabilize_low_conf_thr=stabilize_low_conf_thr,
            stabilize_max_step_ratio=stabilize_max_step_ratio,
            bone_fix_dev_ratio=bone_fix_dev_ratio,
            disable_post_stabilize=disable_post_stabilize,
            disable_advanced_temporal_refine=disable_advanced_temporal_refine,
            unstable_max_gap=unstable_max_gap,
            disable_occlusion_upgrade=disable_occlusion_upgrade,
            occlusion_low_conf_thr=occlusion_low_conf_thr,
            occlusion_high_conf_thr=occlusion_high_conf_thr,
            occlusion_conf_boost=occlusion_conf_boost,
            occlusion_blend=occlusion_blend,
            adaptive_base_alpha=adaptive_base_alpha,
            adaptive_max_alpha=adaptive_max_alpha,
            adaptive_motion_ratio=adaptive_motion_ratio,
            bbox_thr=bbox_thr,
            track_iou_thr=track_iou_thr,
            min_bbox_area=min_bbox_area,
            use_flip_test=use_flip_test,
            bbox_expand_ratio=bbox_expand_ratio,
            bbox_smooth_alpha=bbox_smooth_alpha,
            max_bbox_miss=max_bbox_miss,
            max_pose_miss=max_pose_miss,
            carry_conf_decay=carry_conf_decay,
            runtime_profile=runtime_profile,
            cuda_debug_every=cuda_debug_every,
            enable_strong_rescue=enable_strong_rescue,
            rescue_critical_conf_thr=rescue_critical_conf_thr,
            rescue_expand_ratio=rescue_expand_ratio,
            rescue_min_improve=rescue_min_improve,
            force=force,
        )
        row["split"] = split
        row["dataset"] = "LLSP"
        rows.append(row)

    os.makedirs(output_layout["llsp_out"], exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_layout["llsp_extract_report"], index=False, encoding="utf-8-sig")
    if runtime_profile and len(df) > 0:
        ok_df = df[df.get("status", "") == "ok"]
        if len(ok_df) > 0 and "pose_ms_per_frame" in ok_df.columns:
            rescue_summary = ""
            if "rescue_accept_count" in ok_df.columns:
                rescue_summary = (
                    f", rescue_accept(sum)={int(ok_df['rescue_accept_count'].sum())}/"
                    f"{int(ok_df['rescue_trigger_count'].sum())}"
                )
            print(
                "[LLSP-GPU][PROFILE] "
                f"pose_ms/frame={ok_df['pose_ms_per_frame'].mean():.2f}, "
                f"det_ms/frame={ok_df['det_ms_per_frame'].mean():.2f}, "
                f"gpu_peak_mem_mb(mean)={ok_df['gpu_peak_mem_mb'].mean():.1f}, "
                f"pose_calls(sum)={int(ok_df['pose_infer_calls'].sum())}"
                f"{rescue_summary}"
            )
    print(f"[LLSP-GPU] 提取报告: {output_layout['llsp_extract_report']}")


def run_faqa(
    detector,
    pose_estimator,
    pose_estimator_aux,
    action_filter: Optional[str],
    split_filter: Optional[str],
    force: bool,
    target_fps: Optional[float],
    vis_thresh: float,
    max_interp_gap: int,
    smooth_window: int,
    smooth_poly: int,
    stabilize_low_conf_thr: float,
    stabilize_max_step_ratio: float,
    bone_fix_dev_ratio: float,
    disable_post_stabilize: bool,
    disable_advanced_temporal_refine: bool,
    unstable_max_gap: int,
    disable_occlusion_upgrade: bool,
    occlusion_low_conf_thr: float,
    occlusion_high_conf_thr: float,
    occlusion_conf_boost: float,
    occlusion_blend: float,
    adaptive_base_alpha: float,
    adaptive_max_alpha: float,
    adaptive_motion_ratio: float,
    bbox_thr: float,
    track_iou_thr: float,
    min_bbox_area: float,
    use_flip_test: bool,
    bbox_expand_ratio: float,
    bbox_smooth_alpha: float,
    max_bbox_miss: int,
    max_pose_miss: int,
    carry_conf_decay: float,
    runtime_profile: bool,
    cuda_debug_every: int,
    enable_strong_rescue: bool,
    rescue_critical_conf_thr: float,
    rescue_expand_ratio: float,
    rescue_min_improve: float,
    limit: Optional[int],
    output_layout: Dict[str, object],
):
    items = collect_faqa_items(split_filter, action_filter=action_filter)
    if limit is not None:
        items = items[:limit]
    print(f"[FitnessAQA-GPU] 待处理视频: {len(items)}")

    rows = []
    for video_path, action, split in tqdm(items, ncols=80, desc="FitnessAQA-GPU"):
        out_dir = output_layout["faqa_skel"][action][split]
        row = process_one_video(
            video_path=video_path,
            out_dir=out_dir,
            detector=detector,
            pose_estimator=pose_estimator,
            pose_estimator_aux=pose_estimator_aux,
            target_fps=target_fps,
            vis_thresh=vis_thresh,
            max_interp_gap=max_interp_gap,
            smooth_window=smooth_window,
            smooth_poly=smooth_poly,
            stabilize_low_conf_thr=stabilize_low_conf_thr,
            stabilize_max_step_ratio=stabilize_max_step_ratio,
            bone_fix_dev_ratio=bone_fix_dev_ratio,
            disable_post_stabilize=disable_post_stabilize,
            disable_advanced_temporal_refine=disable_advanced_temporal_refine,
            unstable_max_gap=unstable_max_gap,
            disable_occlusion_upgrade=disable_occlusion_upgrade,
            occlusion_low_conf_thr=occlusion_low_conf_thr,
            occlusion_high_conf_thr=occlusion_high_conf_thr,
            occlusion_conf_boost=occlusion_conf_boost,
            occlusion_blend=occlusion_blend,
            adaptive_base_alpha=adaptive_base_alpha,
            adaptive_max_alpha=adaptive_max_alpha,
            adaptive_motion_ratio=adaptive_motion_ratio,
            bbox_thr=bbox_thr,
            track_iou_thr=track_iou_thr,
            min_bbox_area=min_bbox_area,
            use_flip_test=use_flip_test,
            bbox_expand_ratio=bbox_expand_ratio,
            bbox_smooth_alpha=bbox_smooth_alpha,
            max_bbox_miss=max_bbox_miss,
            max_pose_miss=max_pose_miss,
            carry_conf_decay=carry_conf_decay,
            runtime_profile=runtime_profile,
            cuda_debug_every=cuda_debug_every,
            enable_strong_rescue=enable_strong_rescue,
            rescue_critical_conf_thr=rescue_critical_conf_thr,
            rescue_expand_ratio=rescue_expand_ratio,
            rescue_min_improve=rescue_min_improve,
            force=force,
        )
        row["split"] = split
        row["dataset"] = f"FitnessAQA_{action}"
        rows.append(row)

    os.makedirs(output_layout["faqa_out"], exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_layout["faqa_extract_report"], index=False, encoding="utf-8-sig")
    if runtime_profile and len(df) > 0:
        ok_df = df[df.get("status", "") == "ok"]
        if len(ok_df) > 0 and "pose_ms_per_frame" in ok_df.columns:
            rescue_summary = ""
            if "rescue_accept_count" in ok_df.columns:
                rescue_summary = (
                    f", rescue_accept(sum)={int(ok_df['rescue_accept_count'].sum())}/"
                    f"{int(ok_df['rescue_trigger_count'].sum())}"
                )
            print(
                "[FitnessAQA-GPU][PROFILE] "
                f"pose_ms/frame={ok_df['pose_ms_per_frame'].mean():.2f}, "
                f"det_ms/frame={ok_df['det_ms_per_frame'].mean():.2f}, "
                f"gpu_peak_mem_mb(mean)={ok_df['gpu_peak_mem_mb'].mean():.1f}, "
                f"pose_calls(sum)={int(ok_df['pose_infer_calls'].sum())}"
                f"{rescue_summary}"
            )
    print(f"[FitnessAQA-GPU] 提取报告: {output_layout['faqa_extract_report']}")


def main():
    parser = argparse.ArgumentParser(description="GPU 骨架提取（RTMDet + RTMPose）")
    parser.add_argument("--dataset", choices=["llsp", "fitness_aqa", "all"], default="all")
    parser.add_argument("--action", choices=["OHP", "Squat"], default=None,
                        help="仅 fitness_aqa 生效；用于定向抽样/重提取")
    parser.add_argument("--split", choices=["train", "valid", "test"], default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="仅处理前 N 个视频（调试用）")
    parser.add_argument("--run-tag", type=str, default="",
                        help="输出隔离标签；非空时写入 skeleton_gpu/runs/<run_tag>/，避免覆盖历史结果")
    parser.add_argument(
        "--legacy-overwrite",
        action="store_true",
        help="使用历史默认目录（会覆盖旧结果）；默认关闭，未提供 run-tag 时将自动生成唯一标签",
    )

    parser.add_argument("--device", type=str, default=cfg.DEVICE)
    parser.add_argument("--target-fps", type=float, default=cfg.TARGET_FPS_GPU)
    parser.add_argument("--skip-runtime-device-check", action="store_true",
                        help="跳过运行前 CUDA 健康检查（不建议）")

    parser.add_argument("--det-config", type=str, default=None)
    parser.add_argument("--det-ckpt", type=str, default=cfg.DET_CKPT_DEFAULT)
    parser.add_argument("--no-detector", action="store_true",
                        help="禁用 mmdet 检测器，使用上一帧关键点估框/全图框模式")
    parser.add_argument("--allow-detector-fallback", action="store_true",
                        help="仅在 detector 初始化失败时自动降级到 no-detector（不推荐）")
    parser.add_argument(
        "--pose-profile",
        type=str,
        default=cfg.POSE_PROFILE_DEFAULT,
        choices=sorted(cfg.POSE_MODEL_PROFILES.keys()),
        help="姿态模型预设（可被 --pose-config/--pose-ckpt 覆盖）",
    )
    parser.add_argument("--pose-config", type=str, default=None)
    parser.add_argument("--pose-ckpt", type=str, default=None)
    parser.add_argument(
        "--pose2-profile",
        type=str,
        default=None,
        choices=sorted(cfg.POSE_MODEL_PROFILES.keys()),
        help="第二姿态模型预设（可被 --pose2-config/--pose2-ckpt 覆盖）",
    )
    parser.add_argument("--pose2-config", type=str, default=None,
                        help="第二姿态模型 config（可选，和 --pose2-ckpt 配对）")
    parser.add_argument("--pose2-ckpt", type=str, default=None,
                        help="第二姿态模型 checkpoint（可选）")
    parser.add_argument("--use-flip-test", action="store_true",
                        help="启用水平翻转测试增强（更稳但更慢）")

    parser.add_argument("--bbox-thr", type=float, default=cfg.BBOX_THR)
    parser.add_argument("--track-iou-thr", type=float, default=cfg.TRACK_IOU_THR)
    parser.add_argument("--min-bbox-area", type=float, default=cfg.MIN_BBOX_AREA)
    parser.add_argument("--bbox-expand-ratio", type=float, default=0.10,
                        help="检测框扩展比例（增大可提升遮挡鲁棒性）")
    parser.add_argument("--bbox-smooth-alpha", type=float, default=0.75,
                        help="检测框时序平滑权重（越大越跟随当前帧）")
    parser.add_argument("--max-bbox-miss", type=int, default=10,
                        help="检测短时丢失时可沿用历史框的最大连续帧数")
    parser.add_argument("--max-pose-miss", type=int, default=6,
                        help="姿态短时丢失时可低置信回填的最大连续帧数")
    parser.add_argument("--carry-conf-decay", type=float, default=0.55,
                        help="姿态回填帧的置信衰减系数")
    parser.add_argument("--runtime-profile", action="store_true",
                        help="记录 detector/pose 每帧耗时与 GPU 峰值显存（用于验证 GPU 推理）")
    parser.add_argument("--cuda-debug-every", type=int, default=0,
                        help="每 N 帧打印一次 CUDA 内存与推理计数（需与 --runtime-profile 搭配）")
    parser.add_argument("--enable-strong-rescue", action="store_true",
                        help="启用强化救援：低质帧扩框二次推理并择优替换（更慢）")
    parser.add_argument("--rescue-critical-conf-thr", type=float, default=0.45,
                        help="强化救援触发阈值（关键关节平均置信）")
    parser.add_argument("--rescue-expand-ratio", type=float, default=0.30,
                        help="强化救援扩框比例")
    parser.add_argument("--rescue-min-improve", type=float, default=0.03,
                        help="强化救援替换阈值（质量分数最小提升）")

    parser.add_argument("--vis-thr", type=float, default=cfg.INTERP_VIS_THRESH_GPU)
    parser.add_argument("--max-interp-gap", type=int, default=cfg.MAX_INTERP_GAP_GPU)
    parser.add_argument("--smooth-window", type=int, default=cfg.SMOOTH_WINDOW_GPU)
    parser.add_argument("--smooth-poly", type=int, default=cfg.SMOOTH_POLYORDER_GPU)
    parser.add_argument("--stabilize-low-conf-thr", type=float, default=0.35)
    parser.add_argument("--stabilize-max-step-ratio", type=float, default=0.35)
    parser.add_argument("--bone-fix-dev-ratio", type=float, default=0.35)
    parser.add_argument("--disable-occlusion-upgrade", action="store_true",
                        help="关闭遮挡对称修复 + 自适应时序滤波升级")
    parser.add_argument("--occlusion-low-conf-thr", type=float, default=0.22,
                        help="遮挡修复触发：目标侧低置信阈值")
    parser.add_argument("--occlusion-high-conf-thr", type=float, default=0.60,
                        help="遮挡修复触发：对侧高置信阈值")
    parser.add_argument("--occlusion-conf-boost", type=float, default=0.55,
                        help="遮挡修复后最低置信提升值")
    parser.add_argument("--occlusion-blend", type=float, default=0.80,
                        help="遮挡修复镜像融合比例")
    parser.add_argument("--adaptive-base-alpha", type=float, default=0.18,
                        help="自适应滤波基础跟随系数")
    parser.add_argument("--adaptive-max-alpha", type=float, default=0.72,
                        help="自适应滤波最大跟随系数")
    parser.add_argument("--adaptive-motion-ratio", type=float, default=0.35,
                        help="速度归一化比例（越小越敏感）")
    parser.add_argument("--disable-post-stabilize", action="store_true",
                        help="关闭低置信回退/位移限制/骨长一致性回退")
    parser.add_argument("--disable-advanced-temporal-refine", action="store_true",
                        help="关闭高级时序稳定（双向预测平滑 + 短不稳定段修复）")
    parser.add_argument("--unstable-max-gap", type=int, default=8,
                        help="短不稳定段最大修复长度（帧）")
    args = parser.parse_args()
    if not args.skip_runtime_device_check:
        verify_runtime_device(args.device)
    effective_run_tag, run_tag_mode = resolve_run_tag(args.run_tag, args.legacy_overwrite)
    output_layout = build_output_layout(effective_run_tag)
    if output_layout["run_tag"]:
        if run_tag_mode == "auto":
            print(f"[Output] auto run tag : {output_layout['run_tag']}")
        else:
            print(f"[Output] run tag      : {output_layout['run_tag']}")
        print(f"[Output] root         : {os.path.dirname(output_layout['faqa_out'])}")
    else:
        print("[WARN] run-tag is empty; outputs will overwrite default skeleton_gpu directories.")

    detector, pose_estimator, pose_estimator_aux = init_models(
        det_cfg_path=args.det_config,
        det_ckpt=args.det_ckpt,
        pose_profile=args.pose_profile,
        pose_cfg_path=args.pose_config,
        pose_ckpt=args.pose_ckpt,
        pose2_profile=args.pose2_profile,
        pose2_cfg_path=args.pose2_config,
        pose2_ckpt=args.pose2_ckpt,
        device=args.device,
        disable_detector=args.no_detector,
        allow_detector_fallback=args.allow_detector_fallback,
    )

    if args.dataset in ("llsp", "all"):
        run_llsp(
            detector=detector,
            pose_estimator=pose_estimator,
            pose_estimator_aux=pose_estimator_aux,
            split_filter=args.split,
            force=args.force,
            target_fps=args.target_fps,
            vis_thresh=args.vis_thr,
            max_interp_gap=args.max_interp_gap,
            smooth_window=args.smooth_window,
            smooth_poly=args.smooth_poly,
            stabilize_low_conf_thr=args.stabilize_low_conf_thr,
            stabilize_max_step_ratio=args.stabilize_max_step_ratio,
            bone_fix_dev_ratio=args.bone_fix_dev_ratio,
            disable_post_stabilize=args.disable_post_stabilize,
            disable_advanced_temporal_refine=args.disable_advanced_temporal_refine,
            unstable_max_gap=args.unstable_max_gap,
            disable_occlusion_upgrade=args.disable_occlusion_upgrade,
            occlusion_low_conf_thr=args.occlusion_low_conf_thr,
            occlusion_high_conf_thr=args.occlusion_high_conf_thr,
            occlusion_conf_boost=args.occlusion_conf_boost,
            occlusion_blend=args.occlusion_blend,
            adaptive_base_alpha=args.adaptive_base_alpha,
            adaptive_max_alpha=args.adaptive_max_alpha,
            adaptive_motion_ratio=args.adaptive_motion_ratio,
            bbox_thr=args.bbox_thr,
            track_iou_thr=args.track_iou_thr,
            min_bbox_area=args.min_bbox_area,
            use_flip_test=args.use_flip_test,
            bbox_expand_ratio=args.bbox_expand_ratio,
            bbox_smooth_alpha=args.bbox_smooth_alpha,
            max_bbox_miss=args.max_bbox_miss,
            max_pose_miss=args.max_pose_miss,
            carry_conf_decay=args.carry_conf_decay,
            runtime_profile=args.runtime_profile,
            cuda_debug_every=args.cuda_debug_every,
            enable_strong_rescue=args.enable_strong_rescue,
            rescue_critical_conf_thr=args.rescue_critical_conf_thr,
            rescue_expand_ratio=args.rescue_expand_ratio,
            rescue_min_improve=args.rescue_min_improve,
            limit=args.limit,
            output_layout=output_layout,
        )

    if args.dataset in ("fitness_aqa", "all"):
        run_faqa(
            detector=detector,
            pose_estimator=pose_estimator,
            pose_estimator_aux=pose_estimator_aux,
            action_filter=args.action,
            split_filter=args.split,
            force=args.force,
            target_fps=args.target_fps,
            vis_thresh=args.vis_thr,
            max_interp_gap=args.max_interp_gap,
            smooth_window=args.smooth_window,
            smooth_poly=args.smooth_poly,
            stabilize_low_conf_thr=args.stabilize_low_conf_thr,
            stabilize_max_step_ratio=args.stabilize_max_step_ratio,
            bone_fix_dev_ratio=args.bone_fix_dev_ratio,
            disable_post_stabilize=args.disable_post_stabilize,
            disable_advanced_temporal_refine=args.disable_advanced_temporal_refine,
            unstable_max_gap=args.unstable_max_gap,
            disable_occlusion_upgrade=args.disable_occlusion_upgrade,
            occlusion_low_conf_thr=args.occlusion_low_conf_thr,
            occlusion_high_conf_thr=args.occlusion_high_conf_thr,
            occlusion_conf_boost=args.occlusion_conf_boost,
            occlusion_blend=args.occlusion_blend,
            adaptive_base_alpha=args.adaptive_base_alpha,
            adaptive_max_alpha=args.adaptive_max_alpha,
            adaptive_motion_ratio=args.adaptive_motion_ratio,
            bbox_thr=args.bbox_thr,
            track_iou_thr=args.track_iou_thr,
            min_bbox_area=args.min_bbox_area,
            use_flip_test=args.use_flip_test,
            bbox_expand_ratio=args.bbox_expand_ratio,
            bbox_smooth_alpha=args.bbox_smooth_alpha,
            max_bbox_miss=args.max_bbox_miss,
            max_pose_miss=args.max_pose_miss,
            carry_conf_decay=args.carry_conf_decay,
            runtime_profile=args.runtime_profile,
            cuda_debug_every=args.cuda_debug_every,
            enable_strong_rescue=args.enable_strong_rescue,
            rescue_critical_conf_thr=args.rescue_critical_conf_thr,
            rescue_expand_ratio=args.rescue_expand_ratio,
            rescue_min_improve=args.rescue_min_improve,
            limit=args.limit,
            output_layout=output_layout,
        )
    record_latest_run_tag(str(output_layout.get("run_tag", "")), args.dataset)


if __name__ == "__main__":
    main()
