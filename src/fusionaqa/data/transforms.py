from typing import Dict

import numpy as np


class SkeletonAugment:
    def __init__(self, jitter_std: float = 0.0, temporal_crop_ratio: float = 1.0) -> None:
        self.jitter_std = float(jitter_std)
        self.temporal_crop_ratio = float(temporal_crop_ratio)

    def _temporal_crop(self, seq: np.ndarray) -> np.ndarray:
        if self.temporal_crop_ratio >= 0.999:
            return seq
        t = seq.shape[0]
        keep = max(8, int(t * self.temporal_crop_ratio))
        if keep >= t:
            return seq
        start = np.random.randint(0, t - keep + 1)
        return seq[start : start + keep]

    def _jitter(self, seq: np.ndarray) -> np.ndarray:
        if self.jitter_std <= 1e-9:
            return seq
        noise = np.random.normal(0.0, self.jitter_std, size=seq.shape).astype(np.float32)
        return seq + noise

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        seq = self._temporal_crop(seq)
        seq = self._jitter(seq)
        return seq


def build_augment(cfg: Dict) -> SkeletonAugment:
    return SkeletonAugment(
        jitter_std=cfg.get("jitter_std", 0.0),
        temporal_crop_ratio=cfg.get("temporal_crop_ratio", 1.0),
    )

