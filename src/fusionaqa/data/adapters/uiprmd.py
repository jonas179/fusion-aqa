import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from fusionaqa.data.skeleton_io import load_skeleton, normalize_skeleton, sequence_stats


_PATTERN = re.compile(r"m(?P<action>\d+)_s(?P<subject>\d+)_positions(?P<inc>_inc)?\.txt$", re.IGNORECASE)


@dataclass
class _Item:
    sample_id: str
    path: str
    action: int
    subject: int
    split: str
    is_incorrect: bool
    feat: np.ndarray


def _split_by_subject(subject: int) -> str:
    if subject <= 6:
        return "train"
    if subject <= 8:
        return "val"
    return "test"


def _scan_paths(uiprmd_root: str) -> List[Path]:
    root = Path(uiprmd_root).resolve()
    good_dir = root / "raw" / "Movements" / "Kinect" / "Positions"
    bad_dir = root / "raw" / "Incorrect Movements" / "Kinect" / "Positions"
    if not good_dir.exists():
        raise FileNotFoundError(f"UI-PRMD path not found: {good_dir}")
    out = list(good_dir.glob("*.txt"))
    if bad_dir.exists():
        out.extend(list(bad_dir.glob("*.txt")))
    if not out:
        raise FileNotFoundError("No UI-PRMD position txt files found.")
    return sorted(out)


def _quality_bin(score: float, num_bins: int) -> int:
    idx = int(score * num_bins)
    return min(num_bins - 1, max(0, idx))


def build_uiprmd_manifest_rows(uiprmd_root: str, num_bins: int = 5) -> List[Dict]:
    root = Path(uiprmd_root).resolve()
    items: List[_Item] = []
    paths = _scan_paths(uiprmd_root)
    for p in paths:
        m = _PATTERN.search(p.name)
        if m is None:
            continue
        action = int(m.group("action")) - 1
        subject = int(m.group("subject"))
        is_incorrect = m.group("inc") is not None

        seq = normalize_skeleton(load_skeleton(str(p)))
        feat, jerk = sequence_stats(seq)
        feat = np.concatenate([feat, np.array([jerk], dtype=np.float32)], axis=0)

        sample_id = p.stem
        items.append(
            _Item(
                sample_id=sample_id,
                path=str(p),
                action=action,
                subject=subject,
                split=_split_by_subject(subject),
                is_incorrect=is_incorrect,
                feat=feat,
            )
        )

    if not items:
        raise RuntimeError("No valid UI-PRMD samples parsed.")

    action_centers: Dict[int, np.ndarray] = {}
    action_stds: Dict[int, np.ndarray] = {}
    for a in sorted(set(i.action for i in items)):
        proto = [i.feat for i in items if i.action == a and i.split == "train" and (not i.is_incorrect)]
        if not proto:
            proto = [i.feat for i in items if i.action == a and i.split == "train"]
        if not proto:
            proto = [i.feat for i in items if i.action == a]
        arr = np.stack(proto, axis=0)
        action_centers[a] = arr.mean(axis=0)
        action_stds[a] = arr.std(axis=0) + 1e-6

    distances_by_action: Dict[int, List[float]] = {}
    for i in items:
        if i.split != "train":
            continue
        center = action_centers[i.action]
        std = action_stds[i.action]
        dist = float(np.linalg.norm((i.feat - center) / std))
        distances_by_action.setdefault(i.action, []).append(dist)

    dminmax: Dict[int, Tuple[float, float]] = {}
    for a, d_list in distances_by_action.items():
        d_arr = np.array(d_list, dtype=np.float32)
        dminmax[a] = (float(d_arr.min()), float(d_arr.max()))

    rows: List[Dict] = []
    for i in items:
        center = action_centers[i.action]
        std = action_stds[i.action]
        dist = float(np.linalg.norm((i.feat - center) / std))
        if i.action in dminmax:
            dmin, dmax = dminmax[i.action]
        else:
            dmin, dmax = (0.0, max(1.0, dist))
        d_norm = (dist - dmin) / (dmax - dmin + 1e-6)
        base = float(np.clip(1.0 - d_norm, 0.0, 1.0))
        if i.is_incorrect:
            score = 0.1 + 0.5 * base
            violations = [1]
        else:
            score = 0.7 + 0.3 * base
            violations = [0]
        score = float(np.clip(score, 0.0, 1.0))

        rows.append(
            {
                "sample_id": i.sample_id,
                "path": str(Path(i.path).relative_to(root)).replace("\\", "/"),
                "action": i.action,
                "score": score,
                "split": i.split,
                "quality_bin": _quality_bin(score, num_bins),
                "violations": violations,
                "dataset": "uiprmd",
                "meta": {
                    "subject": i.subject,
                    "is_incorrect": i.is_incorrect,
                    "joint_schema": "uiprmd_kinect_22j_xyz",
                    "raw_file": Path(i.path).name,
                },
            }
        )

    return rows
