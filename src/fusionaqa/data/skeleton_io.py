from pathlib import Path
from typing import Tuple

import numpy as np


def _reshape_flat_sequence(arr: np.ndarray) -> np.ndarray:
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [T, D], got shape {arr.shape}")
    t, d = arr.shape
    if d % 3 != 0:
        raise ValueError(f"Feature dim must be multiple of 3 for xyz, got {d}")
    j = d // 3
    return arr.reshape(t, j, 3).astype(np.float32)


def load_skeleton(path: str) -> np.ndarray:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".txt":
        arr = np.loadtxt(path, dtype=np.float32)
        return _reshape_flat_sequence(arr)
    if suffix == ".npy":
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3:
            return arr
        if arr.ndim == 2:
            return _reshape_flat_sequence(arr)
        raise ValueError(f"Unsupported npy shape {arr.shape} for {path}")
    if suffix == ".npz":
        npz = np.load(path)
        if "skeleton" in npz:
            arr = npz["skeleton"].astype(np.float32)
        elif "arr_0" in npz:
            arr = npz["arr_0"].astype(np.float32)
        else:
            raise KeyError(f"No skeleton-like key in npz: {path}")
        if arr.ndim == 3:
            return arr
        if arr.ndim == 2:
            return _reshape_flat_sequence(arr)
        raise ValueError(f"Unsupported npz shape {arr.shape} for {path}")
    raise ValueError(f"Unsupported file type {suffix} for {path}")


def normalize_skeleton(seq: np.ndarray, root_idx: int = 0) -> np.ndarray:
    # Root-centering + scale normalization.
    seq = seq.astype(np.float32)
    root = seq[:, root_idx : root_idx + 1, :]
    centered = seq - root
    per_frame_norm = np.linalg.norm(centered.reshape(centered.shape[0], -1), axis=1)
    scale = float(np.median(per_frame_norm) + 1e-6)
    return centered / scale


def temporal_resample(seq: np.ndarray, target_len: int) -> np.ndarray:
    t, j, c = seq.shape
    if t == target_len:
        return seq
    x_old = np.linspace(0.0, 1.0, t, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.zeros((target_len, j, c), dtype=np.float32)
    for jj in range(j):
        for cc in range(c):
            out[:, jj, cc] = np.interp(x_new, x_old, seq[:, jj, cc])
    return out


def sequence_stats(seq: np.ndarray) -> Tuple[np.ndarray, float]:
    # Basic handcrafted stats for pseudo-score generation.
    vel = np.diff(seq, axis=0, prepend=seq[:1])
    acc = np.diff(vel, axis=0, prepend=vel[:1])
    speed = np.linalg.norm(vel, axis=-1)  # [T, J]
    accel = np.linalg.norm(acc, axis=-1)
    feature = np.array(
        [
            speed.mean(),
            speed.std(),
            accel.mean(),
            accel.std(),
            np.max(seq[:, :, 1]) - np.min(seq[:, :, 1]),  # vertical range
            np.max(seq[:, :, 0]) - np.min(seq[:, :, 0]),  # x range
            np.max(seq[:, :, 2]) - np.min(seq[:, :, 2]),  # z range
        ],
        dtype=np.float32,
    )
    jerk = float(np.mean(np.abs(np.diff(acc, axis=0))))
    return feature, jerk

