# -*- coding: utf-8 -*-
"""
utils/pose_gpu.py
GPU 姿态提取链路辅助函数（RTMDet + RTMPose）。
"""
from typing import Optional, Tuple

import numpy as np


# COCO 17 点 -> MediaPipe 33 点映射
# COCO: nose, leye, reye, lear, rear, lsho, rsho, lelbow, relbow,
#       lwrist, rwrist, lhip, rhip, lknee, rknee, lankle, rankle
COCO17_TO_MP33 = {
    0: 0,    # nose
    1: 2,    # left_eye
    2: 5,    # right_eye
    3: 7,    # left_ear
    4: 8,    # right_ear
    5: 11,   # left_shoulder
    6: 12,   # right_shoulder
    7: 13,   # left_elbow
    8: 14,   # right_elbow
    9: 15,   # left_wrist
    10: 16,  # right_wrist
    11: 23,  # left_hip
    12: 24,  # right_hip
    13: 25,  # left_knee
    14: 26,  # right_knee
    15: 27,  # left_ankle
    16: 28,  # right_ankle
}


def to_numpy(x):
    """将 torch/tensor/ndarray 统一为 numpy.ndarray。"""
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """计算两个 xyxy 框的 IoU。"""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 1e-6:
        return 0.0
    return float(inter / union)


def select_main_person_bbox(
    bboxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    prev_bbox: Optional[np.ndarray] = None,
    bbox_thr: float = 0.30,
    track_iou_thr: float = 0.30,
    min_bbox_area: float = 32 * 32,
) -> Optional[np.ndarray]:
    """
    从检测结果中选择主体人框。
    策略：
    - 过滤 person 类、低分框、小框
    - 有上一帧 bbox 时，优先 IoU 最大目标（且 IoU>=阈值）
    - 否则退化为当前分数最高目标
    """
    if bboxes is None or len(bboxes) == 0:
        return None

    keep = (labels == 0) & (scores >= bbox_thr)
    if keep.sum() == 0:
        return None

    cand_boxes = bboxes[keep].astype(np.float32)
    cand_scores = scores[keep].astype(np.float32)
    areas = (cand_boxes[:, 2] - cand_boxes[:, 0]) * (cand_boxes[:, 3] - cand_boxes[:, 1])
    area_keep = areas >= min_bbox_area
    if area_keep.sum() == 0:
        return None
    cand_boxes = cand_boxes[area_keep]
    cand_scores = cand_scores[area_keep]

    if prev_bbox is None or len(cand_boxes) == 1:
        return cand_boxes[int(np.argmax(cand_scores))]

    ious = np.array([iou_xyxy(prev_bbox, b) for b in cand_boxes], dtype=np.float32)
    best_i = int(np.argmax(ious))
    if ious[best_i] >= track_iou_thr:
        return cand_boxes[best_i]
    return cand_boxes[int(np.argmax(cand_scores))]


def parse_pose_result_to_coco17(pose_results) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    从 mmpose inference_topdown 返回结果中解析 keypoints 和 scores。
    返回:
        keypoints: (17, 2) 像素坐标
        scores:    (17,)   置信度
    """
    if not pose_results:
        return None, None

    pred = pose_results[0].pred_instances
    if not hasattr(pred, "keypoints"):
        return None, None

    keypoints = to_numpy(pred.keypoints)
    if keypoints is None or keypoints.size == 0:
        return None, None

    # (1, K, 2) -> (K, 2)
    if keypoints.ndim == 3:
        keypoints = keypoints[0]

    scores = None
    if hasattr(pred, "keypoint_scores"):
        scores = to_numpy(pred.keypoint_scores)
    elif hasattr(pred, "keypoints_visible"):
        scores = to_numpy(pred.keypoints_visible)

    if scores is None:
        scores = np.ones((keypoints.shape[0],), dtype=np.float32)
    elif scores.ndim == 2:
        scores = scores[0]

    # 仅保留前17个关键点（COCO格式）
    if keypoints.shape[0] < 17:
        return None, None
    keypoints = keypoints[:17, :2].astype(np.float32)
    scores = scores[:17].astype(np.float32)
    return keypoints, scores


def coco17_to_mediapipe33(
    keypoints_xy: np.ndarray,
    keypoint_scores: np.ndarray,
    image_w: int,
    image_h: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    将 COCO17 关键点转换到 MediaPipe33 格式。

    返回:
        joints33: (33, 3), x/y 归一化到 [0,1], z=0
        conf33:   (33,)
        mask33:   (33,) bool, 原始检测可见性掩码
    """
    joints33 = np.zeros((33, 3), dtype=np.float64)
    conf33 = np.zeros((33,), dtype=np.float32)
    mask33 = np.zeros((33,), dtype=bool)

    w = max(float(image_w), 1.0)
    h = max(float(image_h), 1.0)

    for coco_idx, mp_idx in COCO17_TO_MP33.items():
        x, y = keypoints_xy[coco_idx]
        s = keypoint_scores[coco_idx]
        joints33[mp_idx, 0] = float(np.clip(x / w, 0.0, 1.0))
        joints33[mp_idx, 1] = float(np.clip(y / h, 0.0, 1.0))
        joints33[mp_idx, 2] = 0.0
        conf33[mp_idx] = float(max(0.0, min(1.0, s)))
        mask33[mp_idx] = conf33[mp_idx] > 0.0

    # Eye inner/outer 用 eye 点复制，便于兼容旧的 33 点下游代码
    for dst_idx, src_idx in [(1, 2), (3, 2), (4, 5), (6, 5)]:
        joints33[dst_idx] = joints33[src_idx]
        conf33[dst_idx] = conf33[src_idx]
        mask33[dst_idx] = mask33[src_idx]

    return joints33, conf33, mask33

