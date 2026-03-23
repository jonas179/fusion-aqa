#!/usr/bin/env python3
"""
Generate pseudo-error skeleton samples from correct Fitness-AQA clips.

For each correct sample (all violation labels = 0), apply a targeted
kinematic perturbation to simulate a specific error type, save the
perturbed skeleton as a new .npy file, and append a new manifest entry
with the corresponding pseudo-error label.

Usage:
    python scripts/generate_pseudo_errors.py \
        --manifest manifests/p3_clean/fitness_explain_v2_dropzero.jsonl \
        --output_dir data/pseudo_errors \
        --output_manifest manifests/p3_clean/fitness_explain_v2_dropzero_pseudo.jsonl \
        --max_pseudo_ratio 0.2 \
        --error_types_per_sample 1 \
        --num_variants 2 \
        --seed 42
"""
import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ── 22-joint layout (from convert_fitness33_to_22.py) ──────────────
# Index : Joint
# 0     : nose
# 1     : left_shoulder
# 2     : left_elbow
# 3     : left_wrist
# 4     : left_index
# 5     : left_thumb
# 6     : right_shoulder
# 7     : right_elbow
# 8     : right_wrist
# 9     : right_index
# 10    : right_thumb
# 11    : left_hip
# 12    : left_knee
# 13    : left_ankle
# 14    : left_heel
# 15    : left_foot_index
# 16    : right_hip
# 17    : right_knee
# 18    : right_ankle
# 19    : right_heel
# 20    : right_foot_index
# 21    : right_ear (head anchor)

# Error-type → affected joints + perturbation axis
ERROR_CONFIGS = {
    "error_knees_inward": {
        "label_index": 0,
        "joints": [12, 17],  # left_knee, right_knee
        "axis": 0,           # x-axis (medial-lateral)
        "direction": "inward",
        "magnitude_range": (0.03, 0.08),
        "description": "Push knees toward midline (valgus)",
    },
    "error_knees_forward": {
        "label_index": 1,
        "joints": [12, 17],  # left_knee, right_knee
        "axis": 2,           # z-axis (anterior-posterior)
        "direction": "forward",
        "magnitude_range": (0.03, 0.08),
        "description": "Push knees forward past toes",
    },
    "error_elbows": {
        "label_index": 2,
        "joints": [2, 7],    # left_elbow, right_elbow
        "axis": 0,           # x-axis (flare out)
        "direction": "outward",
        "magnitude_range": (0.03, 0.08),
        "description": "Flare elbows outward",
    },
    "error_knees": {
        "label_index": 3,
        "joints": [12, 17],  # left_knee, right_knee
        "axis": 1,           # y-axis (vertical collapse)
        "direction": "down",
        "magnitude_range": (0.02, 0.06),
        "description": "Knee instability / vertical deviation",
    },
}


def _compute_midline_x(seq: np.ndarray) -> np.ndarray:
    """Compute per-frame midline x-coordinate from hips.
    seq: [T, 22, 3]
    Returns: [T] midline x values
    """
    left_hip = seq[:, 11, 0]   # x of left_hip
    right_hip = seq[:, 16, 0]  # x of right_hip
    return (left_hip + right_hip) / 2.0


def apply_pseudo_error(
    seq: np.ndarray,
    error_type: str,
    rng: np.random.RandomState,
    intensity: float = 1.0,
) -> np.ndarray:
    """
    Apply a kinematic perturbation to simulate a specific error type.

    Args:
        seq: [T, 22, 3] normalized skeleton
        error_type: one of ERROR_CONFIGS keys
        rng: random state for reproducibility
        intensity: 0.0-1.0 strength multiplier

    Returns:
        perturbed: [T, 22, 3] skeleton with synthetic error
    """
    cfg = ERROR_CONFIGS[error_type]
    perturbed = seq.copy()
    T = seq.shape[0]

    mag_lo, mag_hi = cfg["magnitude_range"]
    magnitude = rng.uniform(mag_lo, mag_hi) * intensity

    # Create a smooth temporal envelope so the error isn't uniform.
    # Peak in the middle 60% of the sequence (where the main movement is).
    t = np.linspace(0, 1, T)
    envelope = np.exp(-((t - 0.5) ** 2) / (2 * 0.15**2))
    envelope = envelope / envelope.max()  # [T], peak=1.0

    axis = cfg["axis"]
    joints = cfg["joints"]
    direction = cfg["direction"]

    if direction == "inward":
        midline = _compute_midline_x(seq)
        for j in joints:
            joint_x = seq[:, j, axis]
            sign = np.sign(midline - joint_x)  # push toward midline
            perturbed[:, j, axis] += sign * magnitude * envelope
    elif direction == "outward":
        midline = _compute_midline_x(seq)
        for j in joints:
            joint_x = seq[:, j, axis]
            sign = np.sign(joint_x - midline)  # push away from midline
            perturbed[:, j, axis] += sign * magnitude * envelope
    elif direction == "forward":
        for j in joints:
            perturbed[:, j, axis] += magnitude * envelope
    elif direction == "down":
        for j in joints:
            perturbed[:, j, axis] -= magnitude * envelope
    else:
        # Generic displacement
        for j in joints:
            perturbed[:, j, axis] += magnitude * envelope

    return perturbed


def is_correct_sample(row: Dict[str, Any]) -> bool:
    """Check if a sample has no errors (all violation labels = 0)."""
    targets = row.get("targets", {})
    violations = targets.get("violations", row.get("violations", []))
    if not violations:
        return True
    return all(float(v) == 0.0 for v in violations)


def load_manifest(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_manifest(rows: List[Dict[str, Any]], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate pseudo-error skeletons")
    parser.add_argument("--manifest", required=True, help="Input JSONL manifest")
    parser.add_argument("--output_dir", required=True, help="Dir for perturbed .npy files")
    parser.add_argument("--output_manifest", required=True, help="Output JSONL with original + pseudo entries")
    parser.add_argument(
        "--max_pseudo_ratio",
        type=float,
        default=1.0,
        help="Maximum pseudo count budget relative to original train size (e.g., 0.2 => <=20%% of train)",
    )
    parser.add_argument(
        "--error_types_per_sample",
        type=int,
        default=0,
        help="How many random error types to sample per selected correct sample; <=0 means all",
    )
    parser.add_argument("--num_variants", type=int, default=2, help="Number of pseudo-error variants per correct sample per error type")
    parser.add_argument("--intensity_range", type=str, default="0.5,1.5", help="Intensity range (lo,hi)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_only", action="store_true", default=True, help="Only augment train split")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    intensity_lo, intensity_hi = [float(x) for x in args.intensity_range.split(",")]

    rows = load_manifest(args.manifest)
    print(f"Loaded {len(rows)} entries from {args.manifest}")

    # Separate correct train samples
    train_rows = [r for r in rows if r.get("split") == "train"]
    correct_train = [r for r in train_rows if is_correct_sample(r)]
    print(f"Found {len(correct_train)} correct train samples for pseudo-error generation")

    max_ratio = max(0.0, float(args.max_pseudo_ratio))
    max_pseudo_budget = int(len(train_rows) * max_ratio)
    if max_ratio < 1.0:
        print(f"Pseudo budget by ratio: train={len(train_rows)} ratio={max_ratio:.4f} -> budget={max_pseudo_budget}")
    else:
        print(f"Pseudo budget: no cap (ratio={max_ratio:.4f})")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine violation label order
    sample_meta = rows[0].get("meta", {})
    violation_order = sample_meta.get("violation_label_order", list(ERROR_CONFIGS.keys()))
    num_violations = len(violation_order)
    print(f"Violation label order: {violation_order}")

    valid_error_types = [et for et in ERROR_CONFIGS.keys() if et in violation_order]
    if not valid_error_types:
        print("No valid error types found in violation label order. Exit.")
        save_manifest(rows, args.output_manifest)
        return

    if max_ratio < 1.0 and max_pseudo_budget > 0 and len(correct_train) > max_pseudo_budget:
        selected_idx = rng.choice(len(correct_train), size=max_pseudo_budget, replace=False)
        selected_correct = [correct_train[int(i)] for i in selected_idx]
    elif max_ratio < 1.0 and max_pseudo_budget <= 0:
        selected_correct = []
    else:
        selected_correct = list(correct_train)

    print(f"Selected {len(selected_correct)} correct samples for augmentation")

    req_k = int(args.error_types_per_sample)
    if req_k <= 0 or req_k >= len(valid_error_types):
        default_all_types = True
        print(f"error_types_per_sample={req_k} -> use all {len(valid_error_types)} error types")
    else:
        default_all_types = False
        print(f"error_types_per_sample={req_k} -> random {req_k} type(s) per sample")

    pseudo_rows = []
    generated = 0

    for row in selected_correct:
        src_path = row["path"]
        try:
            seq = np.load(src_path).astype(np.float32)
        except Exception as e:
            print(f"  Skip {src_path}: {e}")
            continue

        if seq.ndim != 3 or seq.shape[1] != 22 or seq.shape[2] != 3:
            print(f"  Skip {src_path}: unexpected shape {seq.shape}")
            continue

        if default_all_types:
            sample_error_types = list(valid_error_types)
        else:
            perm = rng.permutation(len(valid_error_types))
            sample_error_types = [valid_error_types[int(i)] for i in perm[:req_k]]

        for error_type in sample_error_types:
            label_idx = violation_order.index(error_type)

            for variant_i in range(args.num_variants):
                intensity = rng.uniform(intensity_lo, intensity_hi)
                perturbed = apply_pseudo_error(seq, error_type, rng, intensity)

                # Save perturbed skeleton
                base_name = Path(src_path).stem
                out_name = f"{base_name}_pseudo_{error_type}_v{variant_i}.npy"
                action_name = row.get("meta", {}).get("action_name", "Unknown")
                out_subdir = output_dir / action_name / "train"
                out_subdir.mkdir(parents=True, exist_ok=True)
                out_path = out_subdir / out_name
                np.save(str(out_path), perturbed)

                # Create manifest entry
                pseudo_violations = [0.0] * num_violations
                pseudo_violations[label_idx] = 1.0

                new_row = copy.deepcopy(row)
                new_row["sample_id"] = f"{row['sample_id']}_pseudo_{error_type}_v{variant_i}"
                new_row["path"] = str(out_path.resolve())
                new_row["targets"]["violations"] = pseudo_violations
                new_row["violations"] = pseudo_violations
                new_row["target_mask"]["violations"] = 1.0
                if "meta" not in new_row:
                    new_row["meta"] = {}
                new_row["meta"]["is_pseudo"] = True
                new_row["meta"]["pseudo_error_type"] = error_type
                new_row["meta"]["pseudo_intensity"] = float(intensity)
                new_row["meta"]["pseudo_source"] = row["sample_id"]

                pseudo_rows.append(new_row)
                generated += 1

    print(f"Generated {generated} pseudo-error samples")

    # Combine original + pseudo
    all_rows = rows + pseudo_rows
    save_manifest(all_rows, args.output_manifest)

    # Print statistics
    train_orig = sum(1 for r in rows if r.get("split") == "train")
    train_total = sum(1 for r in all_rows if r.get("split") == "train")
    print(f"\nManifest statistics:")
    print(f"  Original total: {len(rows)} (train={train_orig})")
    print(f"  Pseudo-error:   {generated}")
    print(f"  Combined total: {len(all_rows)} (train={train_total})")
    print(f"  Saved to: {args.output_manifest}")

    # Per-error-type breakdown
    print(f"\nPer-error-type breakdown:")
    for et in ERROR_CONFIGS:
        if et in violation_order:
            count = sum(1 for r in pseudo_rows if r["meta"].get("pseudo_error_type") == et)
            print(f"  {et}: {count}")


if __name__ == "__main__":
    main()
