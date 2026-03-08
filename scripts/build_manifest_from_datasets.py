import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.adapters.fitness_aqa import build_fitness_aqa_manifest_rows
from fusionaqa.data.adapters.uiprmd import build_uiprmd_manifest_rows
from fusionaqa.utils.io import save_jsonl


def _normalize_output_path(raw_path: str, output_parent: Path, data_root: Path = None) -> str:
    p = Path(raw_path)
    if not p.is_absolute() and data_root is not None:
        p = (data_root / p).resolve()
    else:
        p = p.resolve()
    try:
        return str(p.relative_to(output_parent)).replace("\\", "/")
    except Exception:
        return str(p)


def _default_target_mask(targets: Dict[str, Any]) -> Dict[str, float]:
    score_mask = 1.0 if "score" in targets else 0.0
    quality_mask = 1.0 if "quality_bin" in targets else score_mask
    subgrade_mask = 1.0 if "subgrade_bin" in targets else score_mask
    violations_mask = 1.0 if "violations" in targets else 0.0
    return {
        "score": score_mask,
        "quality_bin": quality_mask,
        "subgrade_bin": subgrade_mask,
        "violations": violations_mask,
        "rank": score_mask,
    }


def _to_manifest_v2_row(row: Dict[str, Any]) -> Dict[str, Any]:
    dataset_id = str(row.get("dataset_id", row.get("dataset", "unknown")))
    action = int(row.get("action", 0))
    split = row.get("split", "train")
    if split not in {"train", "val", "test"}:
        split = "train"

    targets = dict(row.get("targets", {}))
    if "score" not in targets and "score" in row:
        targets["score"] = float(row.get("score", 0.0))
    if "quality_bin" not in targets and "quality_bin" in row:
        targets["quality_bin"] = int(row.get("quality_bin", 0))
    if "subgrade_bin" not in targets and "subgrade_bin" in row:
        targets["subgrade_bin"] = int(row.get("subgrade_bin", 0))
    if "violations" not in targets and "violations" in row:
        targets["violations"] = row.get("violations", [])

    target_mask = dict(row.get("target_mask", {}))
    if not target_mask:
        target_mask = _default_target_mask(targets)
    else:
        merged_mask = _default_target_mask(targets)
        merged_mask.update({k: float(v) for k, v in target_mask.items()})
        target_mask = merged_mask

    out = {
        "manifest_version": 2,
        "sample_id": row["sample_id"],
        "path": row["path"],
        "action": action,
        "action_uid": str(row.get("action_uid", f"{dataset_id}:{action}")),
        "split": split,
        "dataset": dataset_id,
        "dataset_id": dataset_id,
        "targets": targets,
        "target_mask": target_mask,
        "meta": dict(row.get("meta", {})),
        # Keep legacy keys for backward compatibility in external tools.
        "score": float(targets.get("score", row.get("score", 0.0))),
        "quality_bin": int(targets.get("quality_bin", row.get("quality_bin", 0))),
        "violations": targets.get("violations", row.get("violations", [])),
    }
    if "subgrade_bin" in targets:
        out["subgrade_bin"] = int(targets["subgrade_bin"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build merged AQA manifest from available datasets")
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--uiprmd_root", default="", type=str)
    parser.add_argument("--fitness_root", default="", type=str)
    parser.add_argument("--fitness_pose_root", default="", type=str)
    parser.add_argument("--num_bins", default=5, type=int)
    parser.add_argument("--manifest_version", default="v2", choices=["v1", "v2"], type=str)
    args = parser.parse_args()

    rows = []
    output_parent = Path(args.output).resolve().parent

    adapters: List[Dict[str, Any]] = []
    if args.uiprmd_root:
        adapters.append(
            {
                "name": "uiprmd",
                "root": Path(args.uiprmd_root).resolve(),
                "build_fn": lambda: build_uiprmd_manifest_rows(args.uiprmd_root, num_bins=args.num_bins),
            }
        )
    if args.fitness_root and args.fitness_pose_root:
        adapters.append(
            {
                "name": "fitness_aqa",
                "root": Path(args.fitness_pose_root).resolve(),
                "build_fn": lambda: build_fitness_aqa_manifest_rows(args.fitness_root, args.fitness_pose_root),
            }
        )

    for adapter in adapters:
        name = adapter["name"]
        root = adapter["root"]
        build_fn: Callable[[], List[Dict[str, Any]]] = adapter["build_fn"]
        adapter_rows = build_fn()
        for row in adapter_rows:
            row["dataset"] = str(row.get("dataset", name))
            row["dataset_id"] = str(row.get("dataset_id", row["dataset"]))
            row["path"] = _normalize_output_path(row["path"], output_parent=output_parent, data_root=root)
            if args.manifest_version == "v2":
                row = _to_manifest_v2_row(row)
            rows.append(row)
        print(f"Loaded {name} rows: {len(adapter_rows)}")

    if not rows:
        raise RuntimeError("No rows built. Provide at least one valid dataset root.")

    save_jsonl(args.output, rows)
    print(f"Saved merged manifest to: {args.output}")
    print(f"Total rows: {len(rows)}")


if __name__ == "__main__":
    main()
