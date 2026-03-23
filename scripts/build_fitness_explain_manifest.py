import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.utils.io import load_jsonl, save_jsonl


DEFAULT_VIOLATION_CLASSES = [
    "error_knees_inward",
    "error_knees_forward",
    "error_elbows",
    "error_knees",
    "labels_lumbar_error",
    "labels_torso_angle_error",
]


def _normalize_flag_key(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    s = s.replace("\\", "/").split("/")[-1]
    if s.lower().endswith(".json"):
        s = s[:-5]
    return s


def _extract_targets(row: Dict[str, Any]) -> Dict[str, Any]:
    targets = row.get("targets", {})
    if not isinstance(targets, dict):
        targets = {}
    out = dict(targets)
    for k in ("score", "quality_bin", "subgrade_bin", "violations"):
        if k not in out and k in row:
            out[k] = row.get(k)
    return out


def _extract_target_mask(row: Dict[str, Any]) -> Dict[str, float]:
    raw = row.get("target_mask", {})
    if not isinstance(raw, dict):
        raw = {}
    out = {}
    for k in ("score", "quality_bin", "subgrade_bin", "violations", "rank"):
        try:
            out[k] = float(raw.get(k, 0.0))
        except Exception:
            out[k] = 0.0
    return out


def _parse_violation_classes(raw: str) -> List[str]:
    classes = [x.strip() for x in str(raw).split(",") if str(x).strip()]
    if not classes:
        return list(DEFAULT_VIOLATION_CLASSES)
    dedup: List[str] = []
    seen = set()
    for c in classes:
        if c in seen:
            continue
        seen.add(c)
        dedup.append(c)
    return dedup


def _normalize_video_key(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    s = s.replace("\\", "/").split("/")[-1]
    return Path(s).stem.strip()


def _resolve_label_path(raw_path: Any, manifest_base: Path) -> Optional[Path]:
    s = str(raw_path or "").strip()
    if not s:
        return None
    p = Path(s)
    candidates: List[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append((manifest_base / p).resolve())
        candidates.append((ROOT / p).resolve())
        candidates.append((ROOT.parent / p).resolve())
    for c in candidates:
        if c.exists():
            return c
    return None


def _find_fitness_root_from_skeleton_path(path_str: Any) -> Optional[Path]:
    s = str(path_str or "").strip()
    if not s:
        return None
    p = Path(s).resolve()
    for parent in [p] + list(p.parents):
        if parent.name == "FitnessAQA":
            return parent
    return None


def _fallback_label_path(meta: Dict[str, Any], violation_name: str) -> Optional[Path]:
    action_name = str(meta.get("action_name", "")).strip()
    if not action_name:
        return None
    fitness_root = _find_fitness_root_from_skeleton_path(meta.get("source_skeleton_path"))
    if fitness_root is None:
        return None
    cand = (fitness_root / "annotation" / action_name / f"{violation_name}.json").resolve()
    if cand.exists():
        return cand
    return None


def _read_intervals_from_label_file(
    label_path: Path,
    video_key: str,
    cache: Dict[str, Dict[str, Any]],
) -> List[List[float]]:
    key = str(label_path.resolve())
    payload = cache.get(key)
    if payload is None:
        try:
            import json

            payload = json.loads(label_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        cache[key] = payload

    raw = payload.get(video_key, [])
    if not isinstance(raw, list):
        return []
    out: List[List[float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        s = _safe_to_float(item[0])
        e = _safe_to_float(item[1])
        if not np.isfinite(s) or not np.isfinite(e):
            continue
        if e < s:
            s, e = e, s
        if s < 0.0 or e < 0.0:
            continue
        out.append([float(s), float(e)])
    return out


def _safe_to_float(raw: Any) -> float:
    try:
        return float(raw)
    except Exception:
        return float("nan")


def _build_multilabel_from_meta(meta: Dict[str, Any], violation_classes: List[str]) -> np.ndarray:
    vec = np.zeros((len(violation_classes),), dtype=np.float32)
    flags = meta.get("error_flags", {})
    if not isinstance(flags, dict):
        return vec
    idx_map = {name: i for i, name in enumerate(violation_classes)}
    for raw_key, raw_val in flags.items():
        key = _normalize_flag_key(raw_key)
        if key in idx_map and bool(raw_val):
            vec[idx_map[key]] = 1.0
    return vec


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean Fitness-only manifest for error attribution.")
    parser.add_argument("--input_manifest", required=True, type=str)
    parser.add_argument("--output_manifest", required=True, type=str)
    parser.add_argument(
        "--include_missing_annotation",
        action="store_true",
        help="Keep samples with meta.missing_annotation=true (default: drop).",
    )
    parser.add_argument(
        "--keep_score_targets",
        action="store_true",
        help="Keep score/quality/rank supervision (default: disable for clean error-classification focus).",
    )
    parser.add_argument(
        "--violation_classes",
        default=",".join(DEFAULT_VIOLATION_CLASSES),
        type=str,
        help="Comma-separated violation label order for output vector.",
    )
    parser.add_argument(
        "--drop_zero_support_labels",
        action="store_true",
        help="Drop labels with zero positive samples in kept rows.",
    )
    parser.add_argument(
        "--no_attach_intervals",
        action="store_true",
        help="Do not attach second-level error intervals into meta.violation_intervals_sec.",
    )
    parser.add_argument(
        "--source_fps",
        default=30.0,
        type=float,
        help="Fallback FPS used later to map second-level intervals to frame-level weak supervision.",
    )
    args = parser.parse_args()

    rows = load_jsonl(args.input_manifest)
    manifest_base = Path(args.input_manifest).resolve().parent
    violation_classes = _parse_violation_classes(args.violation_classes)
    attach_intervals = not bool(args.no_attach_intervals)
    interval_payload_cache: Dict[str, Dict[str, Any]] = {}
    kept_rows: List[Dict[str, Any]] = []
    dropped_missing = 0

    # First pass: dataset filter + missing annotation filter.
    for row in rows:
        ds = str(row.get("dataset_id", row.get("dataset", ""))).strip().lower()
        if ds != "fitness_aqa":
            continue
        meta = row.get("meta", {})
        if not isinstance(meta, dict):
            meta = {}
        missing_ann = bool(meta.get("missing_annotation", False))
        if missing_ann and not args.include_missing_annotation:
            dropped_missing += 1
            continue
        kept_rows.append(row)

    if not kept_rows:
        raise RuntimeError("No fitness rows found after filtering. Check input manifest and options.")

    # Compute support on kept rows and optionally drop zero-support labels.
    support_counter: Counter = Counter()
    for row in kept_rows:
        meta = row.get("meta", {})
        if not isinstance(meta, dict):
            meta = {}
        multi = _build_multilabel_from_meta(meta, violation_classes)
        for i, cls in enumerate(violation_classes):
            if float(multi[i]) > 0.5:
                support_counter[cls] += 1
    if args.drop_zero_support_labels:
        filtered_classes = [cls for cls in violation_classes if int(support_counter.get(cls, 0)) > 0]
        if not filtered_classes:
            raise RuntimeError("All violation classes are zero-support after filtering.")
        violation_classes = filtered_classes

    out_rows: List[Dict[str, Any]] = []
    split_counter: Counter = Counter()
    pos_counter: Counter = Counter()
    interval_pos_counter: Counter = Counter()
    interval_nonempty_rows = 0

    for row in kept_rows:
        meta = row.get("meta", {})
        if not isinstance(meta, dict):
            meta = {}
        missing_ann = bool(meta.get("missing_annotation", False))

        targets = _extract_targets(row)
        target_mask = _extract_target_mask(row)
        multi = _build_multilabel_from_meta(meta, violation_classes)

        for i, cls in enumerate(violation_classes):
            if float(multi[i]) > 0.5:
                pos_counter[cls] += 1

        targets["violations"] = multi.tolist()
        target_mask["violations"] = 1.0 if (not missing_ann) else 0.0

        if attach_intervals:
            video_key = _normalize_video_key(meta.get("video_id", row.get("sample_id", "")))
            raw_sources = meta.get("source_label_files", [])
            source_by_stem: Dict[str, Path] = {}
            if isinstance(raw_sources, (list, tuple)):
                for raw_path in raw_sources:
                    resolved = _resolve_label_path(raw_path, manifest_base=manifest_base)
                    if resolved is None:
                        continue
                    source_by_stem[resolved.stem] = resolved

            violation_intervals_sec: Dict[str, List[List[float]]] = {}
            for cls in violation_classes:
                label_path = source_by_stem.get(cls)
                if label_path is None:
                    label_path = _fallback_label_path(meta=meta, violation_name=cls)
                if label_path is None:
                    violation_intervals_sec[cls] = []
                    continue
                intervals = _read_intervals_from_label_file(
                    label_path=label_path,
                    video_key=video_key,
                    cache=interval_payload_cache,
                )
                violation_intervals_sec[cls] = intervals
                if len(intervals) > 0:
                    interval_pos_counter[cls] += 1
            if any(len(v) > 0 for v in violation_intervals_sec.values()):
                interval_nonempty_rows += 1
            meta["violation_intervals_sec"] = violation_intervals_sec
            meta["source_fps"] = float(max(1e-3, float(args.source_fps)))
            meta["interval_annotation_attached"] = True

        if not args.keep_score_targets:
            for key in ("score", "quality_bin", "subgrade_bin"):
                targets.pop(key, None)
                row.pop(key, None)
            target_mask["score"] = 0.0
            target_mask["quality_bin"] = 0.0
            target_mask["subgrade_bin"] = 0.0
            target_mask["rank"] = 0.0

        row["targets"] = targets
        row["target_mask"] = target_mask
        row["violations"] = targets["violations"]
        if "dataset_id" not in row:
            row["dataset_id"] = "fitness_aqa"
        if "dataset" not in row:
            row["dataset"] = "fitness_aqa"

        meta["violation_label_order"] = list(violation_classes)
        meta["fitness_missing_annotation"] = bool(missing_ann)
        row["meta"] = meta

        split = str(row.get("split", "train"))
        split_counter[split] += 1
        out_rows.append(row)

    save_jsonl(args.output_manifest, out_rows)

    print(f"Saved: {args.output_manifest}")
    print(f"Total rows: {len(out_rows)}")
    print(f"Dropped missing-annotation rows: {dropped_missing}")
    print(f"Violation classes used ({len(violation_classes)}):")
    for cls in violation_classes:
        print(f"  {cls}")
    if args.drop_zero_support_labels:
        dropped = [cls for cls in _parse_violation_classes(args.violation_classes) if cls not in set(violation_classes)]
        if dropped:
            print("Dropped zero-support classes:")
            for cls in dropped:
                print(f"  {cls}")
    print("Split counts:")
    for k in sorted(split_counter.keys()):
        print(f"  {k}: {split_counter[k]}")
    print("Violation positive counts:")
    for cls in violation_classes:
        print(f"  {cls}: {int(pos_counter.get(cls, 0))}")
    if attach_intervals:
        print(f"Rows with non-empty intervals: {interval_nonempty_rows}/{len(out_rows)}")
        print("Interval non-empty counts by class:")
        for cls in violation_classes:
            print(f"  {cls}: {int(interval_pos_counter.get(cls, 0))}")


if __name__ == "__main__":
    main()
