import argparse
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.schema import (
    LEGACY_FIELDS,
    MANIFEST_VERSION_V2,
    REQUIRED_BASE_FIELDS,
    REQUIRED_V2_FIELDS,
    TARGET_KEYS,
    TARGET_MASK_KEYS,
    VALID_SPLITS,
    is_manifest_v2,
)
from fusionaqa.utils.io import load_jsonl, load_yaml


_JOINT_COUNT_RE = re.compile(r"(?P<count>\d+)\s*j", re.IGNORECASE)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _resolve_path(raw_path: Any, manifest_dir: Path) -> Path:
    p = Path(str(raw_path))
    if p.is_absolute():
        return p
    return (manifest_dir / p).resolve()


def _dataset_id(row: Dict[str, Any]) -> str:
    return str(row.get("dataset_id", row.get("dataset", "unknown")))


def _infer_joint_count(joint_schema: str) -> Optional[int]:
    m = _JOINT_COUNT_RE.search(str(joint_schema))
    if m is None:
        return None
    try:
        return int(m.group("count"))
    except (TypeError, ValueError):
        return None


def _expected_joints_from_cfg(config_path: str) -> Optional[int]:
    cfg = load_yaml(config_path)
    if not isinstance(cfg, dict):
        return None
    data = cfg.get("data", {})
    if not isinstance(data, dict):
        return None
    joints = data.get("joints")
    try:
        if joints is None:
            return None
        return int(joints)
    except (TypeError, ValueError):
        return None


def _validate_row(row: Dict[str, Any], idx: int, manifest_dir: Path, check_files: bool) -> Tuple[List[str], List[str]]:
    issues: List[str] = []
    warnings: List[str] = []

    for key in REQUIRED_BASE_FIELDS:
        if key not in row:
            issues.append(f"row[{idx}] missing required key: {key}")

    split = str(row.get("split", "")).strip().lower()
    if split not in VALID_SPLITS:
        issues.append(f"row[{idx}] invalid split: {split}")

    if check_files and "path" in row:
        p = _resolve_path(row.get("path"), manifest_dir=manifest_dir)
        if not p.exists():
            issues.append(f"row[{idx}] file not found: {p}")

    if is_manifest_v2(row):
        for key in REQUIRED_V2_FIELDS:
            if key not in row:
                issues.append(f"row[{idx}] v2 row missing required key: {key}")

        version = _as_int(row.get("manifest_version"), default=-1)
        if version != MANIFEST_VERSION_V2:
            issues.append(f"row[{idx}] manifest_version must be {MANIFEST_VERSION_V2}, got: {row.get('manifest_version')}")

        ds = _dataset_id(row)
        if not ds:
            issues.append(f"row[{idx}] empty dataset_id")
        action_uid = str(row.get("action_uid", "")).strip()
        if not action_uid:
            issues.append(f"row[{idx}] empty action_uid")

        targets = row.get("targets", {})
        target_mask = row.get("target_mask", {})
        if not isinstance(targets, dict):
            issues.append(f"row[{idx}] targets must be dict")
            targets = {}
        if not isinstance(target_mask, dict):
            issues.append(f"row[{idx}] target_mask must be dict")
            target_mask = {}

        meta = row.get("meta", {})
        if not isinstance(meta, dict):
            issues.append(f"row[{idx}] meta must be dict")

        unknown_target_keys = sorted([k for k in targets.keys() if k not in TARGET_KEYS])
        for key in unknown_target_keys:
            warnings.append(f"row[{idx}] unknown target key: {key}")
        unknown_mask_keys = sorted([k for k in target_mask.keys() if k not in TARGET_MASK_KEYS])
        for key in unknown_mask_keys:
            warnings.append(f"row[{idx}] unknown target_mask key: {key}")

        for key in TARGET_MASK_KEYS:
            if key not in target_mask:
                issues.append(f"row[{idx}] missing target_mask.{key}")

        for k in TARGET_MASK_KEYS:
            v = target_mask.get(k)
            m = _as_float(v, default=-1.0)
            if not math.isfinite(m):
                issues.append(f"row[{idx}] target_mask.{k} is not finite: {v}")
            elif m < 0.0 or m > 1.0:
                issues.append(f"row[{idx}] target_mask.{k} out of [0,1]: {v}")

        score_mask = _as_float(target_mask.get("score"), default=0.0)
        quality_mask = _as_float(target_mask.get("quality_bin"), default=0.0)
        subgrade_mask = _as_float(target_mask.get("subgrade_bin"), default=0.0)
        violations_mask = _as_float(target_mask.get("violations"), default=0.0)
        rank_mask = _as_float(target_mask.get("rank"), default=0.0)

        if score_mask > 0.0 and "score" not in targets:
            issues.append(f"row[{idx}] score mask > 0 but targets.score missing")
        if quality_mask > 0.0 and "quality_bin" not in targets and "score" not in targets:
            issues.append(f"row[{idx}] quality_bin mask > 0 but targets.quality_bin missing")
        if subgrade_mask > 0.0 and "subgrade_bin" not in targets and "score" not in targets:
            issues.append(f"row[{idx}] subgrade_bin mask > 0 but targets.subgrade_bin missing")
        if violations_mask > 0.0 and "violations" not in targets:
            issues.append(f"row[{idx}] violations mask > 0 but targets.violations missing")
        if rank_mask > 0.0 and "score" not in targets:
            issues.append(f"row[{idx}] rank mask > 0 but targets.score missing")

        if score_mask > 0.0 and "score" in targets:
            try:
                score_value = float(targets["score"])
                if not math.isfinite(score_value):
                    issues.append(f"row[{idx}] targets.score is not finite")
            except (TypeError, ValueError):
                issues.append(f"row[{idx}] targets.score is not numeric")
        if quality_mask > 0.0 and "quality_bin" in targets:
            try:
                int(targets["quality_bin"])
            except (TypeError, ValueError):
                issues.append(f"row[{idx}] targets.quality_bin is not int-like")
        if subgrade_mask > 0.0 and "subgrade_bin" in targets:
            try:
                int(targets["subgrade_bin"])
            except (TypeError, ValueError):
                issues.append(f"row[{idx}] targets.subgrade_bin is not int-like")
        if violations_mask > 0.0 and "violations" in targets:
            if not isinstance(targets["violations"], (list, tuple)):
                issues.append(f"row[{idx}] targets.violations must be list/tuple when mask>0")
    else:
        for key in LEGACY_FIELDS:
            if key not in row:
                issues.append(f"row[{idx}] v1 row missing legacy key: {key}")

    return issues, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate FusionAQA manifest quality")
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--strict", action="store_true", help="Print full issue/warning list (no truncation)")
    parser.add_argument("--check_files", action="store_true", help="Check if sample files in manifest exist")
    parser.add_argument(
        "--dataset_required",
        nargs="*",
        default=[],
        help="Required dataset ids, e.g. --dataset_required uiprmd kimore",
    )
    parser.add_argument(
        "--config",
        default="",
        type=str,
        help="Optional YAML config path. If provided, warn on joint_schema vs cfg.data.joints mismatch.",
    )
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)
    if not rows:
        raise RuntimeError("Empty manifest")

    manifest_dir = Path(args.manifest).resolve().parent
    issues: List[str] = []
    warnings: List[str] = []
    dataset_counter = Counter()
    split_counter = Counter()
    dataset_split_counter = defaultdict(Counter)
    mask_coverage = defaultdict(float)
    mask_coverage_by_dataset = defaultdict(lambda: defaultdict(float))
    dataset_v2_counter = Counter()
    joint_schema_counter = Counter()
    joint_schema_to_count: Dict[str, Optional[int]] = {}
    missing_joint_schema = 0
    v2_count = 0

    for idx, row in enumerate(rows):
        row_issues, row_warnings = _validate_row(
            row=row,
            idx=idx,
            manifest_dir=manifest_dir,
            check_files=bool(args.check_files),
        )
        issues.extend(row_issues)
        warnings.extend(row_warnings)

        dataset = _dataset_id(row)
        dataset_counter[dataset] += 1
        split = str(row.get("split", "unknown"))
        split_counter[split] += 1
        dataset_split_counter[dataset][split] += 1

        if is_manifest_v2(row):
            v2_count += 1
            dataset_v2_counter[dataset] += 1
            tm = row.get("target_mask", {})
            if isinstance(tm, dict):
                for key in TARGET_MASK_KEYS:
                    value = _as_float(tm.get(key, 0.0), 0.0)
                    mask_coverage[key] += value
                    mask_coverage_by_dataset[dataset][key] += value

            meta = row.get("meta", {})
            if isinstance(meta, dict):
                js = str(meta.get("joint_schema", "")).strip()
                if js:
                    joint_schema_counter[js] += 1
                    joint_count = _infer_joint_count(js)
                    joint_schema_to_count[js] = joint_count
                else:
                    missing_joint_schema += 1
            else:
                missing_joint_schema += 1

    required = [str(x).strip() for x in args.dataset_required if str(x).strip()]
    missing_datasets = [x for x in required if dataset_counter.get(x, 0) == 0]
    if missing_datasets:
        issues.append(f"missing required datasets: {', '.join(missing_datasets)}")

    expected_joints: Optional[int] = None
    if str(args.config).strip():
        cfg_path = Path(args.config).resolve()
        if not cfg_path.exists():
            issues.append(f"config file not found: {cfg_path}")
        else:
            expected_joints = _expected_joints_from_cfg(str(cfg_path))
            if expected_joints is None:
                warnings.append(f"cfg.data.joints not found or invalid in: {cfg_path}")

    print(f"Manifest: {args.manifest}")
    print(f"Rows: {len(rows)}")
    print(f"V2-like rows: {v2_count}")
    print("Datasets:")
    for k, v in sorted(dataset_counter.items()):
        print(f"  {k}: {v}")
    print("Splits:")
    for k, v in sorted(split_counter.items()):
        print(f"  {k}: {v}")

    if v2_count > 0:
        print("Target-mask coverage (mean, global):")
        for key in TARGET_MASK_KEYS:
            print(f"  {key}: {mask_coverage[key] / float(v2_count):.4f}")

        print("Target-mask coverage (mean, by dataset):")
        for ds in sorted(dataset_v2_counter.keys()):
            denom = float(max(1, dataset_v2_counter[ds]))
            print(f"  {ds}:")
            for key in TARGET_MASK_KEYS:
                print(f"    {key}: {mask_coverage_by_dataset[ds][key] / denom:.4f}")

        print("Split distribution (by dataset):")
        for ds in sorted(dataset_split_counter.keys()):
            stats = dataset_split_counter[ds]
            detail = " ".join([f"{sp}={stats.get(sp, 0)}" for sp in sorted(VALID_SPLITS)])
            print(f"  {ds}: {detail}")

        print("Joint schema distribution (v2 rows):")
        if joint_schema_counter:
            for key, value in sorted(joint_schema_counter.items()):
                print(f"  {key}: {value}")
        else:
            print("  <none>")
        print(f"Missing joint_schema rows: {missing_joint_schema}")

        if expected_joints is not None:
            matched_rows = 0
            mismatched_rows = 0
            unknown_rows = 0
            mismatched_details: List[str] = []
            for schema, count in sorted(joint_schema_counter.items()):
                inferred = joint_schema_to_count.get(schema)
                if inferred is None:
                    unknown_rows += count
                    continue
                if inferred == expected_joints:
                    matched_rows += count
                else:
                    mismatched_rows += count
                    mismatched_details.append(f"{schema}({inferred}j): {count}")

            print(f"Config expected joints: {expected_joints}")
            print(f"Joint-schema rows matched cfg: {matched_rows}")
            print(f"Joint-schema rows mismatched cfg: {mismatched_rows}")
            print(f"Joint-schema rows unknown-count: {unknown_rows}")
            if mismatched_details:
                print("Joint-schema mismatch details:")
                for detail in mismatched_details:
                    print(f"  {detail}")

            if mismatched_rows > 0:
                warnings.append(
                    f"joint_schema mismatch with cfg.data.joints={expected_joints}: {mismatched_rows} rows"
                )
            if unknown_rows > 0:
                warnings.append(f"unable to infer joint count from joint_schema: {unknown_rows} rows")

    if warnings:
        print(f"Warnings: {len(warnings)}")
        preview_w = warnings if args.strict else warnings[:20]
        for item in preview_w:
            print(f"  - {item}")
        if len(warnings) > len(preview_w):
            print(f"  ... and {len(warnings) - len(preview_w)} more")

    if issues:
        print(f"Issues: {len(issues)}")
        preview = issues if args.strict else issues[:30]
        for issue in preview:
            print(f"  - {issue}")
        if len(issues) > len(preview):
            print(f"  ... and {len(issues) - len(preview)} more")
        raise SystemExit(1)
    print("Manifest health check passed.")


if __name__ == "__main__":
    main()
