import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _resolve_source_path(raw_path: str, manifest_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    return (manifest_dir / p).resolve()


def _to_converted_path(src_path: Path, kimore_root: Path, converted_root: Path) -> Path:
    src_abs = src_path.resolve()
    root_abs = kimore_root.resolve()
    try:
        rel = src_abs.relative_to(root_abs)
    except Exception as e:
        raise ValueError(f"Source path is not under kimore_root: src={src_abs}, kimore_root={root_abs}") from e
    return (converted_root.resolve() / rel).with_suffix(".npy")


def _rewrite_row(
    row: Dict[str, Any],
    manifest_dir: Path,
    kimore_root: Path,
    converted_root: Path,
    joint_schema: str,
    kimore_score_max: float,
) -> Tuple[Dict[str, Any], bool, str]:
    dataset = str(row.get("dataset_id", row.get("dataset", "")))
    if dataset != "kimore":
        return row, False, ""

    src_path = _resolve_source_path(str(row.get("path", "")), manifest_dir=manifest_dir)
    if src_path.suffix.lower() != ".csv":
        return row, False, ""

    dst_path = _to_converted_path(src_path=src_path, kimore_root=kimore_root, converted_root=converted_root)
    if not dst_path.exists():
        return row, True, f"converted file missing: {dst_path}"

    out = dict(row)
    out["path"] = str(dst_path)
    meta = out.get("meta", {})
    if not isinstance(meta, dict):
        meta = {}
    meta["joint_schema"] = joint_schema
    meta["source_skeleton_path"] = str(src_path)
    meta["skeleton_format"] = "npy"
    meta["converted_from"] = "kimore_csv"

    if kimore_score_max > 0.0:
        targets = out.get("targets", {})
        if isinstance(targets, dict) and ("score" in targets):
            try:
                raw_score = float(targets.get("score"))
                if raw_score == raw_score and raw_score not in (float("inf"), float("-inf")):
                    norm_score = max(0.0, min(1.0, raw_score / kimore_score_max))
                    targets["score"] = norm_score
                    out["targets"] = targets
                    if "score" in out:
                        out["score"] = norm_score
                    meta["score_scale"] = "normalized_0_1_from_kimore"
                    meta["score_raw"] = raw_score
                    meta["score_norm_divisor"] = kimore_score_max
            except Exception:
                pass

    out["meta"] = meta
    return out, True, ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite KiMoRe CSV paths in manifest to converted NPY paths")
    parser.add_argument("--input_manifest", required=True, type=str)
    parser.add_argument("--output_manifest", required=True, type=str)
    parser.add_argument("--kimore_root", required=True, type=str)
    parser.add_argument("--converted_root", required=True, type=str)
    parser.add_argument("--joint_schema", default="kimore_converted_22j_xyz", type=str)
    parser.add_argument(
        "--kimore_score_max",
        default=0.0,
        type=float,
        help="If >0, normalize KiMoRe targets.score to [0,1] by dividing this value.",
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    input_manifest = Path(args.input_manifest).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    kimore_root = Path(args.kimore_root).resolve()
    converted_root = Path(args.converted_root).resolve()
    manifest_dir = input_manifest.parent

    rows_out: List[Dict[str, Any]] = []
    total = 0
    touched = 0
    missing = 0
    missing_examples: List[str] = []

    with input_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            new_row, was_kimore_candidate, err = _rewrite_row(
                row=row,
                manifest_dir=manifest_dir,
                kimore_root=kimore_root,
                converted_root=converted_root,
                joint_schema=args.joint_schema,
                kimore_score_max=float(args.kimore_score_max),
            )
            if was_kimore_candidate:
                if err:
                    missing += 1
                    if len(missing_examples) < 10:
                        missing_examples.append(err)
                    if args.strict:
                        raise FileNotFoundError(err)
                else:
                    touched += 1
            rows_out.append(new_row)

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8") as g:
        for row in rows_out:
            g.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("Manifest rewrite finished:")
    print(f"  input_manifest: {input_manifest}")
    print(f"  output_manifest: {output_manifest}")
    print(f"  total_rows: {total}")
    print(f"  kimore_rows_rewritten: {touched}")
    print(f"  missing_converted_rows: {missing}")
    if missing_examples:
        print("  missing_examples:")
        for x in missing_examples:
            print(f"    - {x}")
    if missing > 0 and not args.strict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
