import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from fusionaqa.utils.io import load_json


_ACTION_MAP = {"Squat": 0, "OHP": 1, "BarbellRow": 2}
_LABEL_FILES = {
    "Squat": ["error_knees_inward.json", "error_knees_forward.json"],
    "OHP": ["error_elbows.json", "error_knees.json"],
    "BarbellRow": ["labels_lumbar_error.json", "labels_torso_angle_error.json"],
}
_SPLIT_ALIAS = {"train": "train", "val": "val", "valid": "val", "test": "test"}


def _stable_split_from_id(video_id: str) -> str:
    h = hashlib.md5(video_id.encode("utf-8")).hexdigest()
    f = int(h[:8], 16) / float(0xFFFFFFFF)
    if f < 0.8:
        return "train"
    if f < 0.9:
        return "val"
    return "test"


def _normalize_video_key(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    s = s.replace("\\", "/")
    s = s.split("/")[-1]
    return Path(s).stem.strip()


def _iter_split_keys(payload: Any) -> Iterable[Any]:
    if isinstance(payload, dict):
        list_values = [v for v in payload.values() if isinstance(v, (list, tuple, set))]
        if list_values:
            for values in list_values:
                for item in values:
                    yield item
            return
        for key in payload.keys():
            yield key
        return
    if isinstance(payload, (list, tuple, set)):
        for item in payload:
            yield item
        return
    yield payload


def _load_split_keys(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    payload = load_json(str(path))
    out: Set[str] = set()
    for raw in _iter_split_keys(payload):
        key = _normalize_video_key(raw)
        if key:
            out.add(key)
    return out


def _load_official_split_map(fitness_root: Path, action_name: str) -> Tuple[Dict[str, str], bool]:
    split_dir = fitness_root / action_name / "Labeled_Dataset" / "Splits"
    train_path = split_dir / "train_keys.json"
    val_path = split_dir / "val_keys.json"
    test_path = split_dir / "test_keys.json"

    has_official_files = train_path.exists() or val_path.exists() or test_path.exists()
    out: Dict[str, str] = {}
    for split_name, split_path in (("train", train_path), ("val", val_path), ("test", test_path)):
        for key in _load_split_keys(split_path):
            out[key] = split_name
    return out, has_official_files


def _build_pose_index(pose_root: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for ext in ("*.npy", "*.npz"):
        for p in pose_root.rglob(ext):
            key = _normalize_video_key(p.name)
            if not key or key in out:
                continue
            out[key] = p.resolve()
    return out


def _load_action_annotation(annotation_root: Path, action_name: str) -> Tuple[Dict[str, Dict[str, bool]], Dict[str, str]]:
    """
    Build per-video error flags from annotation JSONs under:
      {annotation_root}/{action_name}/{label_file}.json
    Returns:
      - flags_by_video: {video_id: {label_name: bool_error}}
      - label_file_map: {label_name: label_file_path}
    """
    flags_by_video: Dict[str, Dict[str, bool]] = {}
    label_file_map: Dict[str, str] = {}
    action_ann_dir = annotation_root / action_name
    for label_name in _LABEL_FILES.get(action_name, []):
        label_path = action_ann_dir / label_name
        if not label_path.exists():
            continue
        payload = load_json(str(label_path))
        if not isinstance(payload, dict):
            continue
        label_key = Path(label_name).stem
        label_file_map[label_key] = str(label_path)
        for raw_video_id, intervals in payload.items():
            video_id = _normalize_video_key(raw_video_id)
            if not video_id:
                continue
            has_error = bool(len(intervals or []) > 0)
            per_video = flags_by_video.setdefault(video_id, {})
            per_video[label_key] = has_error
    return flags_by_video, label_file_map


def _build_from_skeleton_release(skeleton_root: Path) -> List[Dict]:
    """
    Parse skeleton-only FitnessAQA release layout:
      skeleton_root/
        annotation/{action}/*.json
        {action}/{train|valid|test}/*.npy

    This loader ignores image data by design and only scans .npy/.npz skeleton files.
    """
    rows: List[Dict] = []
    annotation_root = skeleton_root / "annotation"

    total_by_action: Dict[str, int] = {}
    miss_ann_by_action: Dict[str, int] = {}

    for action_name, action_id in _ACTION_MAP.items():
        action_dir = skeleton_root / action_name
        if not action_dir.exists():
            continue

        flags_by_video, label_file_map = _load_action_annotation(annotation_root=annotation_root, action_name=action_name)

        total = 0
        miss_ann = 0
        for split_dir in sorted([p for p in action_dir.iterdir() if p.is_dir()]):
            split = _SPLIT_ALIAS.get(split_dir.name.strip().lower())
            if split is None:
                continue
            for ext in ("*.npy", "*.npz"):
                for pose_path in sorted(split_dir.glob(ext)):
                    video_id = _normalize_video_key(pose_path.name)
                    if not video_id:
                        continue

                    per_label_flags = dict(flags_by_video.get(video_id, {}))
                    has_any_ann = video_id in flags_by_video
                    if not has_any_ann:
                        miss_ann += 1
                    has_error = 1 if any(bool(v) for v in per_label_flags.values()) else 0

                    # Fallback pseudo-score keeps compatibility with current training heads.
                    score = 0.35 if has_error else 0.85

                    rows.append(
                        {
                            "sample_id": f"fitness_{action_name}_{video_id}",
                            "path": str(pose_path.resolve()),
                            "action": int(action_id),
                            "score": score,
                            "split": split,
                            "quality_bin": 1 if has_error else 4,
                            "violations": [has_error],
                            "target_mask": {
                                "score": 1.0,
                                "quality_bin": 1.0,
                                "subgrade_bin": 0.0,
                                "violations": 1.0,
                                "rank": 1.0,
                            },
                            "dataset": "fitness_aqa",
                            "meta": {
                                "action_name": action_name,
                                "video_id": video_id,
                                "joint_schema": "fitness_mediapipe_33j_xyz",
                                "split_source": "skeleton_dir",
                                "annotation_source": "skeleton_annotation_json",
                                "missing_annotation": (not has_any_ann),
                                "error_flags": per_label_flags,
                                "source_label_files": sorted(label_file_map.values()),
                            },
                        }
                    )
                    total += 1

        if total > 0:
            total_by_action[action_name] = total
            miss_ann_by_action[action_name] = miss_ann

    if total_by_action:
        msg = ", ".join(
            [
                f"{k}:total={total_by_action[k]},missing_ann={miss_ann_by_action.get(k,0)}"
                for k in sorted(total_by_action.keys())
            ]
        )
        print(f"[fitness_aqa] skeleton-release rows -> {msg}, all={len(rows)}")

    return rows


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

    # New dataset layout: skeleton release already contains split folders + annotation.
    # Prefer this path when available, because it directly matches user-provided data.
    if (pose_dir / "annotation").exists() and any((pose_dir / action).exists() for action in _ACTION_MAP.keys()):
        rows = _build_from_skeleton_release(pose_dir)
        if rows:
            return rows

    rows: List[Dict] = []
    by_video: Dict[Tuple[str, str], Dict] = {}
    pose_index = _build_pose_index(pose_dir)

    for action_name, action_id in _ACTION_MAP.items():
        official_split_map, has_official_files = _load_official_split_map(root, action_name)

        for label_name in _LABEL_FILES[action_name]:
            label_file = root / action_name / "Labeled_Dataset" / "Labels" / label_name
            if not label_file.exists():
                continue

            ann = load_json(str(label_file))
            if not isinstance(ann, dict):
                continue

            for raw_video_id, intervals in ann.items():
                video_id = _normalize_video_key(raw_video_id)
                if not video_id:
                    continue

                pose_path: Optional[Path] = pose_index.get(video_id)
                if pose_path is None:
                    # Skip if skeleton file is not prepared.
                    continue

                split = official_split_map.get(video_id)
                if split:
                    split_source = "official"
                else:
                    split = _stable_split_from_id(f"{action_name}:{video_id}")
                    split_source = "hash"

                has_error = 1 if len(intervals or []) > 0 else 0
                key = (action_name, video_id)
                rec = by_video.setdefault(
                    key,
                    {
                        "sample_id": f"fitness_{action_name}_{video_id}",
                        "action_name": action_name,
                        "video_id": video_id,
                        "path": str(pose_path),
                        "action": action_id,
                        "split": split,
                        "split_source": split_source,
                        "official_split_files_exist": bool(has_official_files),
                        "has_error": 0,
                        "source_label_files": [],
                        "split_conflict": False,
                    },
                )

                rec["has_error"] = max(int(rec["has_error"]), has_error)
                rec["source_label_files"].append(str(label_file))

                # Prefer official split over hash split if both appear.
                if rec["split_source"] != "official" and split_source == "official":
                    rec["split"] = split
                    rec["split_source"] = "official"
                elif rec["split_source"] == "official" and split_source == "official" and rec["split"] != split:
                    rec["split_conflict"] = True

    official_count = 0
    hash_count = 0
    for rec in by_video.values():
        has_error = int(rec["has_error"])
        # Fallback pseudo-score: samples with error intervals receive lower score.
        score = 0.35 if has_error else 0.85
        split_source = str(rec["split_source"])
        if split_source == "official":
            official_count += 1
        else:
            hash_count += 1

        meta = {
            "source_label_files": sorted(set(str(x) for x in rec["source_label_files"])),
            "split_source": split_source,
            "official_split_files_exist": bool(rec["official_split_files_exist"]),
            "action_name": rec["action_name"],
            "video_id": rec["video_id"],
            "joint_schema": "fitness_pose_unknownj_xyz",
        }
        if rec["split_conflict"]:
            meta["split_conflict"] = True

        rows.append(
            {
                "sample_id": rec["sample_id"],
                "path": rec["path"],
                "action": int(rec["action"]),
                "score": score,
                "split": str(rec["split"]),
                "quality_bin": 1 if has_error else 4,
                "violations": [has_error],
                "target_mask": {
                    "score": 1.0,
                    "quality_bin": 1.0,
                    "subgrade_bin": 0.0,
                    "violations": 1.0,
                    "rank": 1.0,
                },
                "dataset": "fitness_aqa",
                "meta": meta,
            }
        )

    if by_video:
        print(
            f"[fitness_aqa] split_source stats: official={official_count} hash={hash_count} total={len(by_video)}"
        )

    return rows
