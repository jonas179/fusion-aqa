from typing import List, Tuple

import numpy as np
import torch


def _default_edges(num_joints: int) -> List[Tuple[int, int]]:
    # Kinect-like conservative topology; falls back to chain for unseen joints.
    kinect_edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (2, 4),
        (4, 5),
        (5, 6),
        (6, 7),
        (2, 8),
        (8, 9),
        (9, 10),
        (10, 11),
        (0, 12),
        (12, 13),
        (13, 14),
        (14, 15),
        (0, 16),
        (16, 17),
        (17, 18),
        (18, 19),
    ]
    edges = [(a, b) for a, b in kinect_edges if a < num_joints and b < num_joints]
    for j in range(1, num_joints):
        if (j - 1, j) not in edges and (j, j - 1) not in edges:
            edges.append((j - 1, j))
    return edges


def build_adjacency(num_joints: int) -> torch.Tensor:
    a = np.eye(num_joints, dtype=np.float32)
    for i, j in _default_edges(num_joints):
        a[i, j] = 1.0
        a[j, i] = 1.0
    deg = np.sum(a, axis=1, keepdims=True)
    a = a / np.clip(deg, 1e-6, None)
    return torch.from_numpy(a)

