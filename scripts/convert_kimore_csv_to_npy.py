import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tqdm import tqdm


def _parse_joint_indices(text: str) -> List[int]:
    parts = [x.strip() for x in str(text).split(",") if x.strip()]
    if not parts:
        raise ValueError("joint_indices is empty")
    out: List[int] = []
    for p in parts:
        out.append(int(p))
    return out


def _load_kimore_csv(path: Path) -> np.ndarray:
    expected_joints = 25
    frames: List[np.ndarray] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            tokens = [t.strip() for t in line.split(",") if t.strip()]
            if not tokens:
                continue
            values: List[float] = []
            for t in tokens:
                try:
                    values.append(float(t))
                except Exception:
                    continue
            if not values:
                continue

            arr = np.asarray(values, dtype=np.float32)
            usable = (arr.size // 4) * 4
            if usable < expected_joints * 4:
                continue
            arr = arr[:usable]
            joints = usable // 4

            # Some files contain line-level frame concatenation (e.g., 50j / 75j), split by 25j chunks.
            n_chunks = joints // expected_joints
            if n_chunks == 0:
                continue
            chunk = arr[: n_chunks * expected_joints * 4].reshape(n_chunks, expected_joints, 4)
            frames.append(chunk[:, :, :3])

    if not frames:
        raise ValueError(f"No valid frames parsed from csv: {path}")

    seq3 = np.concatenate(frames, axis=0)
    seq3 = np.nan_to_num(seq3, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return seq3


def _convert_one(csv_path: Path, kimore_root: Path, output_root: Path, joint_indices: List[int]) -> Tuple[Path, int, int]:
    seq = _load_kimore_csv(csv_path)  # [T, J, 3]
    src_joints = int(seq.shape[1])
    max_idx = max(joint_indices)
    if max_idx >= src_joints:
        raise ValueError(
            f"joint_indices has max={max_idx}, but source joints={src_joints} in file: {csv_path}"
        )
    seq = seq[:, joint_indices, :]

    rel = csv_path.resolve().relative_to(kimore_root.resolve())
    out_path = (output_root / rel).with_suffix(".npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, seq)
    return out_path, src_joints, int(seq.shape[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert KiMoRe JointPosition CSV files to NPY skeleton tensors")
    parser.add_argument("--kimore_root", required=True, type=str)
    parser.add_argument("--output_root", required=True, type=str)
    parser.add_argument(
        "--joint_indices",
        default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21",
        type=str,
        help="Comma-separated source joint indices to keep (target order).",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", default=0, type=int)
    args = parser.parse_args()

    kimore_root = Path(args.kimore_root).resolve()
    output_root = Path(args.output_root).resolve()
    joint_indices = _parse_joint_indices(args.joint_indices)
    output_root.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(kimore_root.rglob("JointPosition*.csv"))
    if args.limit > 0:
        csv_files = csv_files[: int(args.limit)]
    if not csv_files:
        raise FileNotFoundError(f"No JointPosition*.csv found under: {kimore_root}")

    converted = 0
    skipped = 0
    failed = 0
    src_joint_counts = {}
    target_joint_count = None

    pbar = tqdm(csv_files, ncols=100, desc="convert_kimore")
    for csv_path in pbar:
        try:
            rel = csv_path.resolve().relative_to(kimore_root)
            out_path = (output_root / rel).with_suffix(".npy")
            if out_path.exists() and (not args.overwrite):
                skipped += 1
                continue
            out_path, src_joints, dst_joints = _convert_one(
                csv_path=csv_path,
                kimore_root=kimore_root,
                output_root=output_root,
                joint_indices=joint_indices,
            )
            src_joint_counts[src_joints] = src_joint_counts.get(src_joints, 0) + 1
            target_joint_count = dst_joints
            converted += 1
            pbar.set_postfix(converted=converted, skipped=skipped, failed=failed)
        except Exception as e:
            failed += 1
            pbar.write(f"[FAIL] {csv_path}: {e}")
            pbar.set_postfix(converted=converted, skipped=skipped, failed=failed)

    print("KiMoRe conversion finished:")
    print(f"  kimore_root: {kimore_root}")
    print(f"  output_root: {output_root}")
    print(f"  total_csv: {len(csv_files)}")
    print(f"  converted: {converted}")
    print(f"  skipped: {skipped}")
    print(f"  failed: {failed}")
    print(f"  src_joint_counts: {src_joint_counts}")
    print(f"  target_joint_count: {target_joint_count}")
    print(f"  joint_indices: {joint_indices}")

    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
