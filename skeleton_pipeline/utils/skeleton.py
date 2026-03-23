"""
utils/skeleton.py
骨架提取、插值、平滑的核心工具函数。
所有函数无状态，可被各数据集流程复用。
"""
import cv2
import numpy as np
try:
    import mediapipe as mp
except Exception:
    mp = None
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from typing import Tuple, Optional


def _require_mediapipe() -> None:
    if mp is None:
        raise ImportError(
            "mediapipe is required for scan/extract functions in utils/skeleton.py. "
            "Install via: pip install mediapipe"
        )


# ------------------------------------------------------------------
# 关键关节点定义（MediaPipe Pose 33点）
# ------------------------------------------------------------------
CRITICAL_JOINTS = {
    "shoulders": [11, 12],
    "elbows":    [13, 14],
    "wrists":    [15, 16],
    "hips":      [23, 24],
    "knees":     [25, 26],
    "ankles":    [27, 28],
}
UPPER_JOINTS = list(range(0, 23))
LOWER_JOINTS = list(range(23, 33))


# ------------------------------------------------------------------
# 视频基础质量检查
# ------------------------------------------------------------------
def check_video_basic(video_path: str, min_fps: float = 10,
                      min_w: int = 320, min_h: int = 240) -> dict:
    """检查视频分辨率和帧率是否满足最低要求。"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    ok = (fps >= min_fps) and (w >= min_w) and (h >= min_h) and (total > 0)
    return {"ok": ok, "fps": fps, "width": w, "height": h, "total_frames": total}


# ------------------------------------------------------------------
# Phase 0: 预扫描
# ------------------------------------------------------------------
def scan_video(video_path: str, sample_every: int = 10,
               grade_a_dr: float = 0.90, grade_a_conf: float = 0.70,
               grade_b_dr: float = 0.60, grade_b_conf: float = 0.50) -> dict:
    """
    快速扫描视频，返回质量报告字典。
    grade: 'A' / 'B' / 'C'
    """
    _require_mediapipe()
    basic = check_video_basic(video_path)
    if not basic["ok"]:
        return {"video_path": video_path, "grade": "C",
                "skip_reason": "basic_check_failed", **basic}

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(video_path)
    detect_count = 0
    sample_count = 0
    all_vis = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_every == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)
            sample_count += 1
            if result.pose_landmarks:
                detect_count += 1
                vis = [lm.visibility for lm in result.pose_landmarks.landmark]
                all_vis.append(vis)
        frame_idx += 1

    cap.release()
    pose.close()

    detect_rate = detect_count / max(sample_count, 1)
    mean_conf   = float(np.mean(all_vis)) if all_vis else 0.0

    # 判断身体可见部分
    body_part = "unknown"
    if all_vis:
        vis_arr = np.array(all_vis)  # (N, 33)
        upper_v = vis_arr[:, UPPER_JOINTS].mean()
        lower_v = vis_arr[:, LOWER_JOINTS].mean()
        if upper_v < 0.1:
            body_part = "lower_only"
        elif lower_v < 0.1:
            body_part = "upper_only"
        else:
            body_part = "full_body"

    # 分级
    if detect_rate >= grade_a_dr and mean_conf >= grade_a_conf:
        grade = "A"
    elif detect_rate >= grade_b_dr and mean_conf >= grade_b_conf:
        grade = "B"
    else:
        grade = "C"

    return {
        "video_path":    video_path,
        "total_frames":  basic["total_frames"],
        "fps":           basic["fps"],
        "width":         basic["width"],
        "height":        basic["height"],
        "detect_rate":   round(detect_rate, 4),
        "mean_confidence": round(mean_conf, 4),
        "body_part":     body_part,
        "grade":         grade,
        "skip_reason":   "" if grade != "C" else "low_quality",
    }


# ------------------------------------------------------------------
# Phase 1: 骨架提取（视频）
# ------------------------------------------------------------------
def extract_skeleton_from_video(
    video_path: str,
    target_fps: Optional[float] = None,
    model_complexity: int = 2,
    min_det_conf: float = 0.5,
    min_trk_conf: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    从视频文件提取骨架序列。
    返回:
        skeleton    : (T, 33, 3)  float64
        visibility  : (T, 33)     float32
        actual_fps  : float
    """
    _require_mediapipe()
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        enable_segmentation=False,
        min_detection_confidence=min_det_conf,
        min_tracking_confidence=min_trk_conf,
    )
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0:
        src_fps = 30.0
    interval = max(1, round(src_fps / target_fps)) if target_fps else 1
    actual_fps = src_fps / interval

    skeletons, visibilities = [], []
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_landmarks:
                joints = np.array([[lm.x, lm.y, lm.z]
                                   for lm in res.pose_landmarks.landmark], dtype=np.float64)
                vis = np.array([lm.visibility
                                for lm in res.pose_landmarks.landmark], dtype=np.float32)
            else:
                joints = np.zeros((33, 3), dtype=np.float64)
                vis    = np.zeros(33, dtype=np.float32)
            skeletons.append(joints)
            visibilities.append(vis)
        frame_idx += 1

    cap.release()
    pose.close()
    return np.array(skeletons), np.array(visibilities), actual_fps


# ------------------------------------------------------------------
# Phase 1: 骨架提取（图像帧目录，BarbellRow 专用）
# ------------------------------------------------------------------
def extract_skeleton_from_frames(
    frames_dir: str,
    model_complexity: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从图像帧目录提取骨架序列（static_image_mode=True）。
    返回:
        skeleton   : (T, 33, 3)
        visibility : (T, 33)
    """
    _require_mediapipe()
    import os
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = sorted(
        [f for f in os.listdir(frames_dir) if f.lower().endswith(exts)],
        key=lambda x: int("".join(filter(str.isdigit, x)) or "0")
    )
    if not files:
        raise FileNotFoundError(f"No image files in {frames_dir}")

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True, model_complexity=model_complexity)
    skeletons, visibilities = [], []

    for fname in files:
        img = cv2.imread(os.path.join(frames_dir, fname))
        if img is None:
            skeletons.append(np.zeros((33, 3), dtype=np.float64))
            visibilities.append(np.zeros(33, dtype=np.float32))
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if res.pose_landmarks:
            joints = np.array([[lm.x, lm.y, lm.z]
                               for lm in res.pose_landmarks.landmark], dtype=np.float64)
            vis = np.array([lm.visibility
                            for lm in res.pose_landmarks.landmark], dtype=np.float32)
        else:
            joints = np.zeros((33, 3), dtype=np.float64)
            vis    = np.zeros(33, dtype=np.float32)
        skeletons.append(joints)
        visibilities.append(vis)

    pose.close()
    return np.array(skeletons), np.array(visibilities)


# ------------------------------------------------------------------
# Phase 2: 缺失帧插值
# ------------------------------------------------------------------
def interpolate_missing_frames(
    skeleton: np.ndarray,
    visibility: np.ndarray,
    vis_threshold: float = 0.30,
) -> np.ndarray:
    """
    对 visibility < threshold 的帧进行线性插值修复。
    skeleton   : (T, 33, 3)
    visibility : (T, 33)
    """
    result = skeleton.copy()
    T = skeleton.shape[0]

    for j in range(33):
        valid_mask   = visibility[:, j] >= vis_threshold
        valid_frames = np.where(valid_mask)[0]
        if len(valid_frames) < 2:
            continue
        invalid_frames = np.where(~valid_mask)[0]
        if len(invalid_frames) == 0:
            continue
        for d in range(3):
            f = interp1d(
                valid_frames,
                skeleton[valid_frames, j, d],
                kind="linear",
                bounds_error=False,
                fill_value=(
                    skeleton[valid_frames[0],  j, d],
                    skeleton[valid_frames[-1], j, d],
                ),
            )
            result[invalid_frames, j, d] = f(invalid_frames)
    return result


# ------------------------------------------------------------------
# Phase 2: Savitzky-Golay 平滑
# ------------------------------------------------------------------
def smooth_skeleton(
    skeleton: np.ndarray,
    window_length: int = 7,
    polyorder: int = 2,
) -> np.ndarray:
    """
    对骨架坐标序列做 Savitzky-Golay 平滑。
    skeleton : (T, 33, 3)
    """
    T, J, D = skeleton.shape
    # window_length 必须为奇数且 <= T
    wl = min(window_length, T)
    if wl % 2 == 0:
        wl -= 1
    if wl < polyorder + 2:
        return skeleton.copy()
    smoothed = skeleton.copy()
    for j in range(J):
        for d in range(D):
            smoothed[:, j, d] = savgol_filter(skeleton[:, j, d], wl, polyorder)
    return smoothed


# ------------------------------------------------------------------
# 辅助：零帧率统计
# ------------------------------------------------------------------
def zero_frame_rate(skeleton: np.ndarray) -> float:
    """计算骨架中全零帧（检测失败未修复帧）的比例。"""
    return float((skeleton.sum(axis=(1, 2)) == 0).mean())


# ==================================================================
# V2 质量指标函数
# ==================================================================

# 骨段定义（MediaPipe 33点，用于骨段长度计算）
BONE_PAIRS = [
    (11, 13), (13, 15),   # 左上臂、左前臂
    (12, 14), (14, 16),   # 右上臂、右前臂
    (11, 23), (12, 24),   # 左右躯干侧
    (23, 25), (25, 27),   # 左大腿、左小腿
    (24, 26), (26, 28),   # 右大腿、右小腿
    (11, 12),             # 肩宽
    (23, 24),             # 髋宽
]

# 关节三元组（用于角度计算）：(A, B, C) -> B 是顶点
JOINT_TRIPLES = [
    (11, 13, 15),   # 左肘
    (12, 14, 16),   # 右肘
    (13, 11, 23),   # 左肩
    (14, 12, 24),   # 右肩
    (11, 23, 25),   # 左髋
    (12, 24, 26),   # 右髋
    (23, 25, 27),   # 左膝
    (24, 26, 28),   # 右膝
    (25, 27, 29),   # 左踝
    (26, 28, 30),   # 右踝
]

# 各关节生理角度范围（度），超出视为不可能角度
JOINT_ANGLE_RANGE = {
    (11, 13, 15): (0, 178),    # 左肘（放宽上限，降低直臂误判）
    (12, 14, 16): (0, 178),    # 右肘
    (13, 11, 23): (0, 180),    # 左肩
    (14, 12, 24): (0, 180),    # 右肩
    (11, 23, 25): (35, 180),   # 左髋（深蹲/透视误差容忍）
    (12, 24, 26): (35, 180),   # 右髋
    (23, 25, 27): (0, 178),    # 左膝
    (24, 26, 28): (0, 178),    # 右膝
    (25, 27, 29): (0, 180),    # 左踝
    (26, 28, 30): (0, 180),    # 右踝
}


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """计算向量 BA 和 BC 的夹角（度），b 为顶点。"""
    ba = a - b
    bc = c - b
    n1 = np.linalg.norm(ba)
    n2 = np.linalg.norm(bc)
    if n1 < 1e-6 or n2 < 1e-6:
        return -1.0  # 无效
    cos_a = np.clip(np.dot(ba, bc) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def compute_bone_len_cv(skeleton: np.ndarray) -> float:
    """
    骨段长度变异系数（跨帧）。
    skeleton: (T, 33, 3)
    返回所有骨段 CV 的均值，越低越稳定。
    """
    T = skeleton.shape[0]
    if T < 2:
        return 0.0
    cvs = []
    for a, b in BONE_PAIRS:
        lens = np.linalg.norm(skeleton[:, a, :2] - skeleton[:, b, :2], axis=1)  # 只用 x,y
        mean_l = lens.mean()
        if mean_l < 1e-6:
            continue
        cvs.append(lens.std() / mean_l)
    return float(np.mean(cvs)) if cvs else 0.0


def compute_impossible_angle_rate(skeleton: np.ndarray,
                                  visibility: np.ndarray,
                                  vis_thresh: float = 0.3) -> float:
    """
    超出生理角度范围的帧比例（对所有有效帧计算）。
    skeleton:   (T, 33, 3)
    visibility: (T, 33)
    """
    T = skeleton.shape[0]
    impossible_count = 0
    total_count = 0

    for triple, (lo, hi) in JOINT_ANGLE_RANGE.items():
        a_idx, b_idx, c_idx = triple
        for t in range(T):
            # 三个关节都可见才计算
            if (visibility[t, a_idx] < vis_thresh or
                    visibility[t, b_idx] < vis_thresh or
                    visibility[t, c_idx] < vis_thresh):
                continue
            total_count += 1
            ang = _angle_deg(
                skeleton[t, a_idx, :3],
                skeleton[t, b_idx, :3],
                skeleton[t, c_idx, :3],
            )
            if ang < 0:  # 无效
                continue
            if ang < lo or ang > hi:
                impossible_count += 1

    return float(impossible_count / total_count) if total_count > 0 else 0.0


def compute_jerk_p95(skeleton: np.ndarray,
                     fps: float = 30.0,
                     visibility: np.ndarray = None,
                     vis_thresh: float = 0.3) -> float:
    """
    归一化 jerk 的 P95（关节加加速度，检测高频跳变）。
    skeleton: (T, 33, 3)，只使用 x,y 坐标。
    visibility: (T, 33)，可选。提供后仅在连续可见关节上统计 jerk，
                避免因检测缺失（0填充）引入伪跳变。
    """
    if skeleton.shape[0] < 4:
        return 0.0
    xy = skeleton[:, :, :2]   # (T, 33, 2)
    vel   = np.diff(xy, n=1, axis=0) * fps
    acc   = np.diff(vel,   n=1, axis=0) * fps
    jerk  = np.diff(acc,   n=1, axis=0) * fps
    jerk_mag = np.linalg.norm(jerk, axis=-1)   # (T-3, 33)

    # 仅保留连续可见窗口上的 jerk，避免把缺失导致的跳变当成抖动。
    if visibility is not None and visibility.shape == skeleton[:, :, 0].shape:
        vis = visibility >= vis_thresh  # (T, 33)
        valid_win = vis[:-3] & vis[1:-2] & vis[2:-1] & vis[3:]  # (T-3, 33)
        jerk_vals = jerk_mag[valid_win]
    else:
        jerk_vals = jerk_mag.reshape(-1)

    if jerk_vals.size == 0:
        return 0.0

    # 用骨架尺寸（肩宽）归一化
    shoulder_w_series = np.linalg.norm(
        skeleton[:, 11, :2] - skeleton[:, 12, :2], axis=-1
    )
    if visibility is not None and visibility.shape == skeleton[:, :, 0].shape:
        sh_ok = (visibility[:, 11] >= vis_thresh) & (visibility[:, 12] >= vis_thresh)
        shoulder_w_series = shoulder_w_series[sh_ok]
    shoulder_w_series = shoulder_w_series[shoulder_w_series > 1e-6]
    shoulder_w = shoulder_w_series.mean() if shoulder_w_series.size > 0 else 1.0
    if shoulder_w < 1e-6:
        shoulder_w = 1.0
    norm_jerk = jerk_vals / shoulder_w
    return float(np.percentile(norm_jerk, 95))


def compute_id_switch_count(skeleton: np.ndarray,
                            visibility: np.ndarray,
                            vis_thresh: float = 0.3,
                            jump_thresh: float = 0.25) -> int:
    """
    估算主体 ID 切换次数：鼻子（索引0）归一化坐标发生突变视为切换。
    jump_thresh: 相邻帧鼻子 x 坐标变化超过此值（归一化）视为跳变。
    """
    nose_x = skeleton[:, 0, 0]  # (T,)
    nose_vis = visibility[:, 0]
    valid = nose_vis >= vis_thresh
    switches = 0
    prev_x = None
    for t in range(len(nose_x)):
        if not valid[t]:
            prev_x = None
            continue
        if prev_x is not None and abs(nose_x[t] - prev_x) > jump_thresh:
            switches += 1
        prev_x = nose_x[t]
    return switches


def compute_critical_joint_visible_ratio(
    visibility: np.ndarray, vis_thresh: float = 0.3
) -> float:
    """
    关键关节（肩肘腕髋膝踝）的平均可见率。
    visibility: (T, 33)
    """
    critical_indices = (
        CRITICAL_JOINTS["shoulders"] +
        CRITICAL_JOINTS["elbows"] +
        CRITICAL_JOINTS["wrists"] +
        CRITICAL_JOINTS["hips"] +
        CRITICAL_JOINTS["knees"] +
        CRITICAL_JOINTS["ankles"]
    )
    return float((visibility[:, critical_indices] >= vis_thresh).mean())


def compute_view_score(skeleton: np.ndarray,
                       visibility: np.ndarray,
                       vis_thresh: float = 0.3) -> dict:
    """
    估算视角分数：
    - front_score: 正面视角置信度（左右对称性强、髋膝踝双侧可见）
    - side_score:  侧面视角置信度（左右不对称、单侧髋膝踝可见）

    返回 {'front': float, 'side': float}
    """
    T = skeleton.shape[0]
    front_scores = []
    side_scores = []

    left_chain = [11, 23, 25, 27]   # 左肩-髋-膝-踝
    right_chain = [12, 24, 26, 28]  # 右肩-髋-膝-踝

    # 斜率系数越大，front/side 分数越“果断”，能减少两边都卡在中间区间的情况。
    k = 12.0
    ratio_center = 0.35

    for t in range(T):
        vis_t = visibility[t]
        skel_t = skeleton[t]

        left_ok = (vis_t[left_chain] >= vis_thresh).all()
        right_ok = (vis_t[right_chain] >= vis_thresh).all()

        if not (left_ok or right_ok):
            continue

        if left_ok and right_ok:
            shoulder_dx = abs(skel_t[11, 0] - skel_t[12, 0])
            hip_dx = abs(skel_t[23, 0] - skel_t[24, 0])
            mid_shoulder_y = 0.5 * (skel_t[11, 1] + skel_t[12, 1])
            mid_hip_y = 0.5 * (skel_t[23, 1] + skel_t[24, 1])
            torso_h = abs(mid_shoulder_y - mid_hip_y)
            torso_h = max(torso_h, 1e-3)

            # 用“左右宽度 / 躯干高度”做尺度归一化，避免远景被误判成侧面。
            width_ratio = ((shoulder_dx + hip_dx) / 2.0) / torso_h
            width_ratio = float(np.clip(width_ratio, 0.0, 2.0))

            front = 1.0 / (1.0 + np.exp(-k * (width_ratio - ratio_center)))
            side = 1.0 - front
            front_scores.append(float(front))
            side_scores.append(float(side))
        else:
            # 仅一侧链可见，强偏侧面。
            side_scores.append(0.85)
            front_scores.append(0.15)

    front = float(np.mean(front_scores)) if front_scores else 0.0
    side = float(np.mean(side_scores)) if side_scores else 0.0
    return {"front": round(front, 4), "side": round(side, 4)}


def compute_valid_frame_ratio(
    visibility: np.ndarray, vis_thresh: float = 0.3,
    min_joints: int = 15
) -> float:
    """
    有效帧比例：某帧中可见关节数 >= min_joints 视为有效帧。
    visibility: (T, 33)
    """
    per_frame = (visibility >= vis_thresh).sum(axis=1)  # (T,)
    return float((per_frame >= min_joints).mean())


def interpolate_missing_frames_v2(
    skeleton: np.ndarray,
    visibility: np.ndarray,
    vis_threshold: float = 0.30,
    max_gap: int = 15,
) -> np.ndarray:
    """
    V2 版插值：只修复连续缺失 <= max_gap 帧的片段，超出则保持原值（不强行补齐）。
    skeleton   : (T, 33, 3)
    visibility : (T, 33)
    """
    result = skeleton.copy()
    T = skeleton.shape[0]

    for j in range(33):
        valid_mask = visibility[:, j] >= vis_threshold
        # 找所有连续缺失段
        t = 0
        while t < T:
            if not valid_mask[t]:
                # 找缺失段终点
                end = t
                while end < T and not valid_mask[end]:
                    end += 1
                gap = end - t
                if gap <= max_gap:
                    # 找插值端点
                    left  = t - 1
                    right = end  # 第一个有效帧
                    if left >= 0 and right < T:
                        for d in range(3):
                            left_val  = skeleton[left,  j, d]
                            right_val = skeleton[right, j, d]
                            for k, frame in enumerate(range(t, end)):
                                alpha = (k + 1) / (gap + 1)
                                result[frame, j, d] = left_val + alpha * (right_val - left_val)
                    elif left < 0 and right < T:
                        # 序列开头缺失，用第一个有效值填充
                        for d in range(3):
                            for frame in range(t, end):
                                result[frame, j, d] = skeleton[right, j, d]
                    elif left >= 0 and right >= T:
                        # 序列末尾缺失，用最后一个有效值填充
                        for d in range(3):
                            for frame in range(t, end):
                                result[frame, j, d] = skeleton[left, j, d]
                    # else: 整段都缺失，保持零值
                t = end
            else:
                t += 1
    return result


def check_judgeability(visibility: np.ndarray,
                       error_type: str,
                       vis_thresh: float = 0.3) -> dict:
    """
    V2 可判定性检查。
    error_type: 'KIE' | 'KFE' | 'ELS' | 'KEN'
    返回 {'judgeable': bool, 'reason': str}
    """
    T = visibility.shape[0]

    def _vis_rate(indices):
        return float((visibility[:, indices] >= vis_thresh).mean())

    if error_type == "KIE":   # 膝内扣，需正面视角，双膝/双踝/双髋可见
        rate = _vis_rate([23, 24, 25, 26, 27, 28])  # 双髋膝踝
        ok = rate > 0.75
        return {"judgeable": ok,
                "reason": "" if ok else "unjudgeable_kie: 双侧髋膝踝可见率不足"}

    elif error_type == "KFE":  # 膝前移，需侧面视角，单侧髋-膝-踝链
        left_rate  = _vis_rate([23, 25, 27])
        right_rate = _vis_rate([24, 26, 28])
        ok = (left_rate > 0.75 or right_rate > 0.75)
        return {"judgeable": ok,
                "reason": "" if ok else "unjudgeable_kfe: 单侧髋膝踝可见率不足"}

    elif error_type == "ELS":  # 肘部错误，OHP
        rate = _vis_rate([11, 12, 13, 14, 15, 16])  # 双肩肘腕
        ok = rate > 0.80
        return {"judgeable": ok,
                "reason": "" if ok else "unjudgeable_els: 上肢关节可见率不足"}

    elif error_type == "KEN":  # 膝部错误，OHP
        rate = _vis_rate([23, 24, 25, 26, 27, 28])
        ok = rate > 0.80
        return {"judgeable": ok,
                "reason": "" if ok else "unjudgeable_ken: 下肢关节可见率不足"}

    return {"judgeable": True, "reason": ""}


def grade_sample_v2(
    total_frames: int,
    valid_frame_ratio: float,
    critical_joint_vis: float,
    id_switch_count: int,
    bone_len_cv: float,
    impossible_angle_rate: float,
    jerk_p95: float = 0.0,
    # D 级硬剔除阈值（来自 config_v2）
    d_min_frames: int = 24,
    d_min_vfr: float = 0.60,
    d_min_cjv: float = 0.65,
    d_max_id_switch: int = 1,
    d_max_bone_cv: float = 0.18,
    d_max_imp_angle: float = 0.15,
    d_max_jerk: float = 500.0,
    # A/B 阈值
    a_min_vfr: float = 0.90,
    a_min_cjv: float = 0.80,
    a_max_bone_cv: float = 0.10,
    a_max_imp_angle: float = 0.05,
    b_min_vfr: float = 0.70,
    b_min_cjv: float = 0.65,
) -> str:
    """
    V2 四级分级：D / C / B / A
    D: 硬剔除（满足任一条件）
    A: 高质量，直接训练
    B: 中等，修复后可训练
    C: 风险，仅预训练/分析
    """
    # --- D 级硬剔除 ---
    if total_frames < d_min_frames:
        return "D"
    if valid_frame_ratio < d_min_vfr:
        return "D"
    if critical_joint_vis < d_min_cjv:
        return "D"
    if id_switch_count > d_max_id_switch:
        return "D"
    if bone_len_cv > d_max_bone_cv:
        return "D"
    if impossible_angle_rate > d_max_imp_angle:
        return "D"
    if jerk_p95 > d_max_jerk:
        return "D"

    # --- A 级 ---
    if (valid_frame_ratio >= a_min_vfr and
            critical_joint_vis >= a_min_cjv and
            bone_len_cv <= a_max_bone_cv and
            impossible_angle_rate <= a_max_imp_angle):
        return "A"

    # --- B 级 ---
    if (valid_frame_ratio >= b_min_vfr and
            critical_joint_vis >= b_min_cjv):
        return "B"

    # --- C 级 ---
    return "C"






