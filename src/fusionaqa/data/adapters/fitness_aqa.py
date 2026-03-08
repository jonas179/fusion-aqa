import hashlib
from pathlib import Path
from typing import Dict, List

from fusionaqa.utils.io import load_json


def build_fitness_aqa_manifest_rows(fitness_root: str, pose_root: str) -> List[Dict]:
    """
    Scaffold adapter for Fitness-AQA labeled error annotations.

    Notes:
    - The local Fitness-AQA release in this workspace mainly contains videos and error labels.
    - Skeleton trajectories are often stored separately or need pose extraction.
    - This function demonstrates how to create manifest rows when `pose_root` contains
      pre-extracted skeleton files named as `{video_id}.npy` or `{video_id}.npz`.
    """
    root = Path(fitness_root)
    pose_dir = Path(pose_root)
    if not root.exists():
        raise FileNotFoundError(f"Fitness-AQA root not found: {fitness_root}")
    if not pose_dir.exists():
        raise FileNotFoundError(f"Pose root not found: {pose_root}")

    rows: List[Dict] = []
    by_video: Dict[str, Dict] = {}

    candidates = [
        root / "Squat" / "Labeled_Dataset" / "Labels" / "error_knees_inward.json",
        root / "Squat" / "Labeled_Dataset" / "Labels" / "error_knees_forward.json",
        root / "OHP" / "Labeled_Dataset" / "Labels" / "error_elbows.json",
        root / "OHP" / "Labeled_Dataset" / "Labels" / "error_knees.json",
        root / "BarbellRow" / "Labeled_Dataset" / "Labels" / "labels_lumbar_error.json",
        root / "BarbellRow" / "Labeled_Dataset" / "Labels" / "labels_torso_angle_error.json",
    ]

    action_map = {"Squat": 0, "OHP": 1, "BarbellRow": 2}

    def _split_from_id(video_id: str) -> str:
        h = hashlib.md5(video_id.encode("utf-8")).hexdigest()
        f = int(h[:8], 16) / float(0xFFFFFFFF)
        if f < 0.8:
            return "train"
        if f < 0.9:
            return "val"
        return "test"

    def _infer_action_id(path: Path) -> int:
        for key, aid in action_map.items():
            if key.lower() in str(path).lower():
                return aid
        return 0

    for label_file in candidates:
        if not label_file.exists():
            continue
        action_id = _infer_action_id(label_file)
        ann = load_json(str(label_file))
        for video_id, intervals in ann.items():
            npy = pose_dir / f"{video_id}.npy"
            npz = pose_dir / f"{video_id}.npz"
            if npy.exists():
                path = str(npy)
            elif npz.exists():
                path = str(npz)
            else:
                # Skip if skeleton file is not prepared.
                continue

            has_error = 1 if len(intervals) > 0 else 0
            rec = by_video.setdefault(
                video_id,
                {
                    "sample_id": video_id,
                    "path": path,
                    "action": action_id,
                    "has_error": 0,
                    "sources": [],
                },
            )
            rec["has_error"] = max(rec["has_error"], has_error)
            rec["sources"].append(str(label_file))

    for video_id, rec in by_video.items():
        has_error = int(rec["has_error"])
        # Fallback pseudo-score: samples with error intervals receive lower score.
        score = 0.35 if has_error else 0.85
        rows.append(
            {
                "sample_id": rec["sample_id"],
                "path": rec["path"],
                "action": int(rec["action"]),
                "score": score,
                "split": _split_from_id(video_id),
                "quality_bin": 1 if has_error else 4,
                "violations": [has_error],
                "dataset": "fitness_aqa",
                "meta": {"source_label_files": rec["sources"]},
            }
        )

    return rows
