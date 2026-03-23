from typing import Dict, List

import numpy as np


def _joint_velocity(seq: np.ndarray) -> np.ndarray:
    return np.diff(seq, axis=0, prepend=seq[:1])


def _joint_acceleration(vel: np.ndarray) -> np.ndarray:
    return np.diff(vel, axis=0, prepend=vel[:1])


def analyze_motion_rules(seq: np.ndarray, action_id: int) -> Dict:
    """
    Rule-based interpretable diagnosis for skeleton-only AQA.
    seq: [T, J, 3]
    """
    vel = _joint_velocity(seq)
    acc = _joint_acceleration(vel)
    jerk = np.diff(acc, axis=0, prepend=acc[:1])

    speed = np.linalg.norm(vel, axis=-1)
    accel = np.linalg.norm(acc, axis=-1)
    jerk_mag = np.linalg.norm(jerk, axis=-1)

    metrics = {
        "mean_speed": float(speed.mean()),
        "std_speed": float(speed.std()),
        "mean_accel": float(accel.mean()),
        "mean_jerk": float(jerk_mag.mean()),
        "vertical_range": float(seq[:, :, 1].max() - seq[:, :, 1].min()),
        "x_range": float(seq[:, :, 0].max() - seq[:, :, 0].min()),
        "z_range": float(seq[:, :, 2].max() - seq[:, :, 2].min()),
    }

    violations: List[Dict] = []

    if metrics["mean_jerk"] > 0.18:
        violations.append(
            {
                "type": "smoothness",
                "severity": "medium",
                "evidence": f"mean_jerk={metrics['mean_jerk']:.3f} is high",
                "advice": "Reduce abrupt transitions and keep rhythm smoother.",
            }
        )

    if metrics["vertical_range"] < 0.25:
        violations.append(
            {
                "type": "insufficient_rom",
                "severity": "medium",
                "evidence": f"vertical_range={metrics['vertical_range']:.3f} is limited",
                "advice": "Increase range of motion while keeping control.",
            }
        )

    # Basic left-right symmetry proxy if likely Kinect-like 22 joints.
    if seq.shape[1] >= 19:
        left_wrist = seq[:, 6, :] if seq.shape[1] > 6 else seq[:, 5, :]
        right_wrist = seq[:, 10, :] if seq.shape[1] > 10 else seq[:, 9, :]
        sym = float(np.mean(np.abs(left_wrist - right_wrist)))
        metrics["wrist_symmetry_gap"] = sym
        if sym > 0.4:
            violations.append(
                {
                    "type": "left_right_asymmetry",
                    "severity": "low",
                    "evidence": f"wrist_symmetry_gap={sym:.3f}",
                    "advice": "Keep bilateral movement more symmetrical.",
                }
            )

    summary = "good" if len(violations) == 0 else "needs_improvement"
    return {
        "action_id": action_id,
        "summary": summary,
        "metrics": metrics,
        "violations": violations,
    }

