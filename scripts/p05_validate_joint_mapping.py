import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.modeling.kinematic_stream import KinematicFeatureBuilder
from fusionaqa.utils.io import load_jsonl, load_yaml


def _safe_list(v: Any) -> List[Any]:
    if isinstance(v, list):
        return v
    if isinstance(v, tuple):
        return list(v)
    return []


def _maybe_plot(knee_curves: Dict[str, List[float]], out_png: Path) -> bool:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return False
    if not knee_curves:
        return False
    fig, ax = plt.subplots(1, 1, figsize=(9, 3))
    for key, arr in knee_curves.items():
        ax.plot(arr, label=key, linewidth=1.0)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Angle (deg)")
    ax.set_title("Knee Angle Curves (P0.5 Sample)")
    ax.set_ylim(0, 190)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="P0.5 joint mapping and kinematic sanity check")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--max_samples", type=int, default=256)
    parser.add_argument("--curve_samples", type=int, default=6)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_yaml(args.config)
    rows = load_jsonl(args.manifest)
    train_rows = [r for r in rows if str(r.get("split", "train")) == "train"]
    if not train_rows:
        train_rows = rows

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    joints = int(data_cfg.get("joints", 22))
    input_dim = int(data_cfg.get("input_dim", 3))
    builder = KinematicFeatureBuilder(
        joints=joints,
        joint_names=model_cfg.get("joint_names", data_cfg.get("joint_names")),
        angle_triplets=model_cfg.get("angle_triplets", data_cfg.get("angle_triplets")),
        symmetry_pairs=model_cfg.get("symmetry_pairs", data_cfg.get("symmetry_pairs")),
    )
    mapping_desc = builder.describe()

    index_errors: List[Dict[str, Any]] = []
    for tri in mapping_desc.get("angle_triplets", []):
        for idx in tri.get("indices", []):
            if int(idx) < 0 or int(idx) >= joints:
                index_errors.append({"type": "angle_triplet", "entry": tri})
                break
    for pair in mapping_desc.get("symmetry_pairs", []):
        for idx in pair.get("indices", []):
            if int(idx) < 0 or int(idx) >= joints:
                index_errors.append({"type": "symmetry_pair", "entry": pair})
                break

    shape_counter: Counter = Counter()
    schema_counter: Counter = Counter()
    checked = 0
    bad_shape = 0
    missing_path = 0

    knee_triplet_indices: Dict[str, int] = {}
    for idx, tri in enumerate(mapping_desc.get("angle_triplets", [])):
        name = str(tri.get("name", f"angle_{idx}")).lower()
        if "knee" in name:
            knee_triplet_indices[name] = idx
    knee_rows: List[Dict[str, Any]] = []
    plot_curves: Dict[str, List[float]] = {}

    for i, row in enumerate(train_rows[: int(max(1, args.max_samples))]):
        p = Path(str(row.get("path", "")))
        if not p.exists():
            missing_path += 1
            continue
        seq = np.load(str(p))
        shape_counter[str(tuple(seq.shape))] += 1
        schema = ((row.get("meta") or {}).get("joint_schema", "unknown"))
        schema_counter[str(schema)] += 1
        checked += 1
        if seq.ndim != 3 or int(seq.shape[1]) != joints or int(seq.shape[2]) != input_dim:
            bad_shape += 1
            continue

        if not knee_triplet_indices:
            continue
        x = torch.from_numpy(seq).float().unsqueeze(0)
        angles = builder.extract_angle_degrees(x).squeeze(0).cpu().numpy()  # [T,A]
        sample_id = str(row.get("sample_id", f"sample_{i}"))
        for knee_name, k_idx in knee_triplet_indices.items():
            if k_idx >= angles.shape[1]:
                continue
            curve = angles[:, k_idx].tolist()
            low_ratio = float(np.mean(np.asarray(curve) < 20.0))
            high_ratio = float(np.mean(np.asarray(curve) > 190.0))
            knee_rows.append(
                {
                    "sample_id": sample_id,
                    "knee_name": knee_name,
                    "num_frames": len(curve),
                    "min_deg": float(np.min(curve)),
                    "max_deg": float(np.max(curve)),
                    "mean_deg": float(np.mean(curve)),
                    "p05_deg": float(np.percentile(curve, 5)),
                    "p95_deg": float(np.percentile(curve, 95)),
                    "ratio_lt20": low_ratio,
                    "ratio_gt190": high_ratio,
                }
            )
            if len(plot_curves) < int(max(1, args.curve_samples)):
                plot_curves[f"{sample_id}:{knee_name}"] = curve

    csv_path = out_dir / "p05_knee_angle_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "knee_name",
                "num_frames",
                "min_deg",
                "max_deg",
                "mean_deg",
                "p05_deg",
                "p95_deg",
                "ratio_lt20",
                "ratio_gt190",
            ],
        )
        writer.writeheader()
        for row in knee_rows:
            writer.writerow(row)

    knee_stats = defaultdict(list)
    for r in knee_rows:
        knee_stats["ratio_lt20"].append(float(r["ratio_lt20"]))
        knee_stats["ratio_gt190"].append(float(r["ratio_gt190"]))
        knee_stats["mean_deg"].append(float(r["mean_deg"]))

    knee_summary = {
        "num_rows": int(len(knee_rows)),
        "ratio_lt20_mean": float(np.mean(knee_stats["ratio_lt20"])) if knee_stats["ratio_lt20"] else 0.0,
        "ratio_gt190_mean": float(np.mean(knee_stats["ratio_gt190"])) if knee_stats["ratio_gt190"] else 0.0,
        "mean_deg_mean": float(np.mean(knee_stats["mean_deg"])) if knee_stats["mean_deg"] else 0.0,
    }

    plot_written = _maybe_plot(plot_curves, out_dir / "p05_knee_curves.png")
    report = {
        "manifest": str(Path(args.manifest).resolve()),
        "config": str(Path(args.config).resolve()),
        "checked_samples": int(checked),
        "missing_path": int(missing_path),
        "shape_counts": dict(shape_counter),
        "joint_schema_counts": dict(schema_counter),
        "bad_shape_count": int(bad_shape),
        "joint_mapping": mapping_desc,
        "index_error_count": int(len(index_errors)),
        "index_errors": index_errors,
        "knee_summary": knee_summary,
        "curve_plot_written": bool(plot_written),
        "pass_shape": bool(bad_shape == 0),
        "pass_index": bool(len(index_errors) == 0),
        "pass_angle_sanity": bool(
            knee_summary["ratio_lt20_mean"] < 0.20 and knee_summary["ratio_gt190_mean"] < 0.01
        ),
    }
    report["pass_all"] = bool(report["pass_shape"] and report["pass_index"] and report["pass_angle_sanity"])

    report_path = out_dir / "p05_joint_mapping_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
