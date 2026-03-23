import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.adapters import (
    AdapterSpec,
    get_adapter_registry,
    resolve_enabled_adapters,
    resolve_root,
)
from fusionaqa.data.schema import (
    MANIFEST_VERSION_V2,
    build_action_uid,
    merge_targets_from_row,
    normalize_split,
    sanitize_target_mask,
)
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


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _to_manifest_v2_row(row: Dict[str, Any]) -> Dict[str, Any]:
    dataset_id = str(row.get("dataset_id", row.get("dataset", "unknown")))
    action = _as_int(row.get("action"), default=0)
    split = normalize_split(row.get("split", "train"))

    targets = merge_targets_from_row(row)
    target_mask = sanitize_target_mask(row.get("target_mask", {}), targets)
    meta = row.get("meta", {})
    if not isinstance(meta, dict):
        meta = {}

    out = {
        "manifest_version": MANIFEST_VERSION_V2,
        "sample_id": row["sample_id"],
        "path": row["path"],
        "action": action,
        "action_uid": str(row.get("action_uid", build_action_uid(dataset_id, action))),
        "split": split,
        "dataset": dataset_id,
        "dataset_id": dataset_id,
        "targets": targets,
        "target_mask": target_mask,
        "meta": meta,
        # Legacy compatibility fields for external tooling.
        "score": _as_float(targets.get("score", row.get("score", 0.0)), default=0.0),
        "quality_bin": _as_int(targets.get("quality_bin", row.get("quality_bin", 0)), default=0),
        "violations": targets.get("violations", row.get("violations", [])),
    }
    if "subgrade_bin" in targets:
        out["subgrade_bin"] = _as_int(targets["subgrade_bin"], default=0)
    return out


def _validate_partial_adapter_args(options: Dict[str, Any]) -> None:
    for spec in get_adapter_registry().values():
        provided = [arg for arg in spec.required_args if str(options.get(arg, "")).strip()]
        if not provided:
            continue
        if len(provided) == len(spec.required_args):
            continue
        missing = [arg for arg in spec.required_args if arg not in provided]
        raise ValueError(
            f"Incomplete args for adapter '{spec.name}': provided={provided}, missing={missing}. "
            f"Please pass all required args together."
        )


def _run_adapter(
    spec: AdapterSpec,
    options: Dict[str, Any],
    output_parent: Path,
    manifest_version: str,
) -> List[Dict[str, Any]]:
    data_root = resolve_root(spec, options)
    adapter_rows = spec.build_rows(options)
    rows: List[Dict[str, Any]] = []

    for row in adapter_rows:
        row["dataset"] = str(row.get("dataset", spec.name))
        row["dataset_id"] = str(row.get("dataset_id", row["dataset"]))
        row["path"] = _normalize_output_path(row["path"], output_parent=output_parent, data_root=data_root)
        if manifest_version == "v2":
            row = _to_manifest_v2_row(row)
        rows.append(row)
    print(f"Loaded {spec.name} rows: {len(adapter_rows)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build merged AQA manifest from available datasets")
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--uiprmd_root", default="", type=str)
    parser.add_argument("--fitness_root", default="", type=str)
    parser.add_argument("--fitness_pose_root", default="", type=str)
    parser.add_argument("--kimore_root", default="", type=str)
    parser.add_argument(
        "--kimore_score_source",
        default="ts",
        choices=["ts", "po", "cf"],
        type=str,
        help="Primary KiMoRe score source mapped to targets.score.",
    )
    parser.add_argument(
        "--kimore_score_max",
        default=0.0,
        type=float,
        help="If >0, use this max value for KiMoRe quality_bin binning (source-specific by default).",
    )
    parser.add_argument("--num_bins", default=5, type=int)
    parser.add_argument("--manifest_version", default="v2", choices=["v1", "v2"], type=str)
    args = parser.parse_args()

    options = vars(args)
    _validate_partial_adapter_args(options)

    selected = resolve_enabled_adapters(options)
    if not selected:
        registry = get_adapter_registry()
        help_lines = [f"  - {name}: requires {spec.required_args}" for name, spec in registry.items()]
        raise RuntimeError(
            "No adapter enabled. Provide one complete adapter arg group.\n"
            + "\n".join(help_lines)
        )

    output_parent = Path(args.output).resolve().parent
    rows: List[Dict[str, Any]] = []
    for spec in selected:
        rows.extend(
            _run_adapter(
                spec=spec,
                options=options,
                output_parent=output_parent,
                manifest_version=args.manifest_version,
            )
        )

    if not rows:
        raise RuntimeError("No rows built. Check adapter roots and input data availability.")

    save_jsonl(args.output, rows)
    print(f"Saved merged manifest to: {args.output}")
    print(f"Total rows: {len(rows)}")


if __name__ == "__main__":
    main()

