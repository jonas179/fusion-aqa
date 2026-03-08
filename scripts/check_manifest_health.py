import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.utils.io import load_jsonl


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _validate_row(row: Dict[str, Any], idx: int) -> List[str]:
    issues: List[str] = []
    required = ("sample_id", "path", "action", "split")
    for key in required:
        if key not in row:
            issues.append(f"row[{idx}] missing required key: {key}")

    split = row.get("split")
    if split not in {"train", "val", "test"}:
        issues.append(f"row[{idx}] invalid split: {split}")

    is_v2 = bool(row.get("manifest_version") == 2 or "targets" in row or "target_mask" in row)
    if is_v2:
        if "targets" not in row:
            issues.append(f"row[{idx}] v2 row missing targets")
        if "target_mask" not in row:
            issues.append(f"row[{idx}] v2 row missing target_mask")
        targets = row.get("targets", {})
        target_mask = row.get("target_mask", {})
        if not isinstance(targets, dict):
            issues.append(f"row[{idx}] targets must be dict")
            targets = {}
        if not isinstance(target_mask, dict):
            issues.append(f"row[{idx}] target_mask must be dict")
            target_mask = {}
        for k, v in target_mask.items():
            m = _as_float(v, default=-1.0)
            if m < 0.0 or m > 1.0:
                issues.append(f"row[{idx}] target_mask.{k} out of [0,1]: {v}")
        if "score" in targets and "score" in target_mask and _as_float(target_mask["score"], 0.0) > 0.0:
            try:
                float(targets["score"])
            except (TypeError, ValueError):
                issues.append(f"row[{idx}] targets.score is not numeric")
    else:
        for key in ("score", "quality_bin", "violations"):
            if key not in row:
                issues.append(f"row[{idx}] v1 row missing legacy key: {key}")

    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate FusionAQA manifest quality")
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--strict", action="store_true", help="Fail when warning-like issues exist")
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)
    if not rows:
        raise RuntimeError("Empty manifest")

    issues: List[str] = []
    dataset_counter = Counter()
    split_counter = Counter()
    mask_coverage = defaultdict(float)
    v2_count = 0

    for idx, row in enumerate(rows):
        issues.extend(_validate_row(row, idx))
        dataset = str(row.get("dataset_id", row.get("dataset", "unknown")))
        dataset_counter[dataset] += 1
        split_counter[str(row.get("split", "unknown"))] += 1
        if row.get("manifest_version") == 2 or "target_mask" in row:
            v2_count += 1
            tm = row.get("target_mask", {})
            if isinstance(tm, dict):
                for key, value in tm.items():
                    mask_coverage[key] += _as_float(value, 0.0)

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
        print("Target-mask coverage (mean):")
        for k, total in sorted(mask_coverage.items()):
            print(f"  {k}: {total / float(v2_count):.4f}")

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
