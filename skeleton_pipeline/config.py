"""
config.py — 全局路径与参数配置
两个数据集完全分开管理，所有路径在此统一定义。
"""
import os

# ============================================================
# 路径解析辅助
# ============================================================
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))


def _first_existing(candidates):
    for p in candidates:
        if p and os.path.exists(p):
            return os.path.abspath(p)
    return None


def _resolve_data_root() -> str:
    """
    解析数据根目录（优先级从高到低）：
    1) 环境变量显式指定：
       - SKELETON_PIPELINE_DATA_ROOT
       - FUSION_AQA_DATA_ROOT
       - DATA_ROOT
    2) 自动探测常见目录
    """
    for key in ("SKELETON_PIPELINE_DATA_ROOT", "FUSION_AQA_DATA_ROOT", "DATA_ROOT"):
        val = os.environ.get(key, "").strip()
        if val and os.path.isdir(val):
            return os.path.abspath(val)

    candidates = [
        os.path.join(_REPO_ROOT, "..", "数据"),
        os.path.join(_REPO_ROOT, "data_raw"),
        os.path.join(_REPO_ROOT, "data"),
        "/mnt/disk1/ljp/数据",
        _REPO_ROOT,
    ]
    found = _first_existing(candidates)
    if found:
        return found
    return os.path.abspath(candidates[-1])


def _resolve_faqa_root(data_root: str) -> str:
    candidates = [
        os.path.join(data_root, "Fitness-AQA_dataset_release"),
        os.path.join(_REPO_ROOT, "Fitness-AQA_dataset_release"),
    ]
    found = _first_existing(candidates)
    if found:
        return found
    return os.path.abspath(candidates[0])


def _resolve_llsp_root(data_root: str) -> str:
    # 兼容不同机器目录布局
    candidates = [
        os.path.join(data_root, "LLSP"),
        os.path.join(data_root, "skeleton", "LLSP"),
        os.path.join(_REPO_ROOT, "LLSP"),
    ]
    found = _first_existing(candidates)
    if found:
        return found
    return os.path.abspath(candidates[0])


# ============================================================
# 根目录
# ============================================================
DATA_ROOT = _resolve_data_root()

# ============================================================
# LLSP 数据集
# ============================================================
LLSP_ROOT = _resolve_llsp_root(DATA_ROOT)
LLSP_VIDEO_DIRS = {
    "train": os.path.join(LLSP_ROOT, "video", "train"),
    "valid": os.path.join(LLSP_ROOT, "video", "valid"),
    "test": os.path.join(LLSP_ROOT, "video", "test"),
}
LLSP_ANNO_DIRS = {
    "train": os.path.join(LLSP_ROOT, "annotation", "train.csv"),
    "valid": os.path.join(LLSP_ROOT, "annotation", "valid.csv"),
    "test": os.path.join(LLSP_ROOT, "annotation", "test.csv"),
}

# LLSP 骨架输出目录（可通过环境变量覆盖）
SKELETON_OUT_ROOT = os.path.abspath(
    os.environ.get("SKELETON_PIPELINE_OUTPUT_ROOT", os.path.join(DATA_ROOT, "skeleton"))
)

LLSP_OUT_ROOT = os.path.join(SKELETON_OUT_ROOT, "LLSP")
LLSP_SKEL_DIRS = {
    "train": os.path.join(LLSP_OUT_ROOT, "train"),
    "valid": os.path.join(LLSP_OUT_ROOT, "valid"),
    "test": os.path.join(LLSP_OUT_ROOT, "test"),
}
LLSP_ANNO_OUT = os.path.join(LLSP_OUT_ROOT, "annotation")
LLSP_REPORT = os.path.join(LLSP_OUT_ROOT, "quality_report.csv")

# ============================================================
# Fitness-AQA 数据集
# ============================================================
FAQA_ROOT = _resolve_faqa_root(DATA_ROOT)

# OHP
FAQA_OHP_VIDEO_DIR = os.path.join(FAQA_ROOT, "OHP", "Labeled_Dataset", "videos")
FAQA_OHP_SPLITS_DIR = os.path.join(FAQA_ROOT, "OHP", "Labeled_Dataset", "Splits")
FAQA_OHP_LABELS_DIR = os.path.join(FAQA_ROOT, "OHP", "Labeled_Dataset", "Labels")

# Squat
FAQA_SQ_VIDEO_DIR = os.path.join(FAQA_ROOT, "Squat", "Labeled_Dataset", "videos")
FAQA_SQ_SPLITS_DIR = os.path.join(FAQA_ROOT, "Squat", "Labeled_Dataset", "Splits")
FAQA_SQ_LABELS_DIR = os.path.join(FAQA_ROOT, "Squat", "Labeled_Dataset", "Labels")

# BarbellRow（图像帧）
FAQA_BR_FRAMES_DIR = os.path.join(FAQA_ROOT, "BarbellRow", "Labeled_Dataset", "barbellrow_images_raw")
FAQA_BR_LABELS_DIR = os.path.join(FAQA_ROOT, "BarbellRow", "Labeled_Dataset", "Labels")
FAQA_BR_SPLITS_DIR = os.path.join(FAQA_ROOT, "BarbellRow", "Labeled_Dataset", "Splits")

# Fitness-AQA 骨架输出目录
FAQA_OUT_ROOT = os.path.join(SKELETON_OUT_ROOT, "FitnessAQA")
FAQA_SKEL_DIRS = {
    "OHP": {
        "train": os.path.join(FAQA_OUT_ROOT, "OHP", "train"),
        "valid": os.path.join(FAQA_OUT_ROOT, "OHP", "valid"),
        "test": os.path.join(FAQA_OUT_ROOT, "OHP", "test"),
    },
    "Squat": {
        "train": os.path.join(FAQA_OUT_ROOT, "Squat", "train"),
        "valid": os.path.join(FAQA_OUT_ROOT, "Squat", "valid"),
        "test": os.path.join(FAQA_OUT_ROOT, "Squat", "test"),
    },
    "BarbellRow": {
        "train": os.path.join(FAQA_OUT_ROOT, "BarbellRow", "train"),
        "valid": os.path.join(FAQA_OUT_ROOT, "BarbellRow", "valid"),
        "test": os.path.join(FAQA_OUT_ROOT, "BarbellRow", "test"),
    },
}
FAQA_ANNO_OUT = os.path.join(FAQA_OUT_ROOT, "annotation")
FAQA_REPORT = os.path.join(FAQA_OUT_ROOT, "quality_report.csv")

# ============================================================
# 提取参数
# ============================================================
TARGET_FPS = 30  # 统一降采样到此帧率（None=保留原始帧率）
MEDIAPIPE_COMPLEXITY = 2  # 0/1/2，越高精度越好但越慢
MIN_DETECTION_CONF = 0.5
MIN_TRACKING_CONF = 0.5

# 质量分级阈值
GRADE_A_DETECT_RATE = 0.90
GRADE_A_CONF = 0.70
GRADE_B_DETECT_RATE = 0.60
GRADE_B_CONF = 0.50

# 预扫描采样间隔（每N帧采一次）
SCAN_SAMPLE_EVERY = 10

# 插值阈值：visibility 低于此值的帧视为缺失
INTERP_VIS_THRESH = 0.30

# 平滑参数
SMOOTH_WINDOW = 7  # Savitzky-Golay 窗口（奇数）
SMOOTH_POLYORDER = 2
SMOOTH_WINDOW_STATIC = 11  # BarbellRow 图像帧用更大窗口

# 最低视频质量要求
MIN_FPS = 10
MIN_WIDTH = 320
MIN_HEIGHT = 240

# 并行进程数
NUM_WORKERS = 4
