import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


# MediaPipe Pose 33j -> project-specific 22j subset.
# Keep full-body signal (upper/lower limbs + feet + head anchor).
DEFAULT_INDICES_22 = [
    0,   # nose
    11,  # left_shoulder
    13,  # left_elbow
    15,  # left_wrist
    19,  # left_index
    21,  # left_thumb
    12,  # right_shoulder
    14,  # right_elbow
    16,  # right_wrist
    20,  # right_index
    22,  # right_thumb
    23,  # left_hip
    25,  # left_knee
    27,  # left_ankle
    29,  # left_heel
    31,  # left_foot_index
    24,  # right_hip
    26,  # right_knee
    28,  # right_ankle
    30,  # right_heel
    32,  # right_foot_index
    8,   # right_ear (head anchor)
]


def _parse_indices(text: str) -> List[int]:
    parts = [x.strip() for x in str(text).split(",") if x.strip()]
    out = [int(x) for x in parts]
    if not out:
        raise ValueError("indices is empty")
    return out


def _load_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _save_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as g:
        for row in rows:
            g.write(json.dumps(row, ensure_ascii=False) + "\n")


def _resolve_path(raw_path: str, manifest_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    return (manifest_dir / p).resolve()


def _load_skeleton(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    elif path.suffix.lower() == ".npz":
        npz = np.load(path)
        if "skeleton" in npz:
            arr = npz["skeleton"]
        elif "arr_0" in npz:
            arr = npz["arr_0"]
        else:
            raise KeyError(f"No skeleton-like key in npz: {path}")
    else:
        raise ValueError(f"Unsupported file type: {path}")

    arr = np.asarray(arr)
    if arr.ndim != 3:
        raise ValueError(f"Expected [T,J,C], got shape={arr.shape}, path={path}")
    return arr


def _convert_one(
    row: Dict[str, Any],
    manifest_dir: Path,
    output_root: Path,
    indices: List[int],
    overwrite: bool,
) -> Tuple[Dict[str, Any], bool]:
    dataset = str(row.get("dataset_id", row.get("dataset", "")))
    if dataset != "fitness_aqa":
        return row, False

    src_path = _resolve_path(str(row.get("path", "")), manifest_dir=manifest_dir)
    src = _load_skeleton(src_path)
    if src.shape[1] <= max(indices):
        raise ValueError(
            f"source joints={src.shape[1]} < max index={max(indices)} for sample={row.get('sample_id')}, path={src_path}"
        )
    dst = src[:, indices, :].astype(np.float32)

    meta = row.get("meta", {})
    if not isinstance(meta, dict):
        meta = {}
    action_name = str(meta.get("action_name", f"action_{int(row.get('action', 0))}"))
    split = str(row.get("split", "train"))
    stem = src_path.stem
    out_path = output_root / action_name / split / f"{stem}.npy"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite or (not out_path.exists()):
        np.save(out_path, dst)

    out = dict(row)
    out["path"] = str(out_path.resolve())
    out_meta = dict(meta)
    out_meta["joint_schema"] = "fitness_mediapipe_22j_xyz"
    out_meta["source_skeleton_path"] = str(src_path)
    out_meta["skeleton_format"] = "npy"
    out_meta["converted_from"] = "fitness_mediapipe_33j_to_22j"
    out_meta["joint_indices_22"] = list(indices)
    out["meta"] = out_meta
    return out, True


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert FitnessAQA 33j skeleton manifest to 22j subset")
    parser.add_argument("--input_manifest", required=True, type=str)
    parser.add_argument("--output_manifest", required=True, type=str)
    parser.add_argument("--output_root", required=True, type=str)
    parser.add_argument(
        "--indices",
        default=",".join(str(x) for x in DEFAULT_INDICES_22),
        type=str,
        help="Comma-separated source indices for 22-joint projection.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_manifest = Path(args.input_manifest).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    output_root = Path(args.output_root).resolve()
    manifest_dir = input_manifest.parent
    indices = _parse_indices(args.indices)

    rows = _load_rows(input_manifest)
    out_rows: List[Dict[str, Any]] = []
    converted = 0
    skipped = 0
    for row in rows:
        new_row, changed = _convert_one(
            row=row,
            manifest_dir=manifest_dir,
            output_root=output_root,
            indices=indices,
            overwrite=bool(args.overwrite),
        )
        out_rows.append(new_row)
        if changed:
            converted += 1
        else:
            skipped += 1

    _save_rows(output_manifest, out_rows)
    print("Fitness 33j -> 22j conversion finished:")
    print(f"  input_manifest: {input_manifest}")
    print(f"  output_manifest: {output_manifest}")
    print(f"  output_root: {output_root}")
    print(f"  total_rows: {len(rows)}")
    print(f"  converted_rows: {converted}")
    print(f"  skipped_rows: {skipped}")
    print(f"  indices(22): {indices}")


if __name__ == "__main__":
    main()

