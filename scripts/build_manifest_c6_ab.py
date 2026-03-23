import argparse
import json
import os
from pathlib import Path
from typing import Dict

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Fitness-AQA manifest on C6 export by keeping only A/B grades."
    )
    parser.add_argument("--base_manifest", required=True, type=str, help="Source jsonl manifest with labels")
    parser.add_argument("--quality_csv", required=True, type=str, help="C6 export quality_report_keep_noD_export.csv")
    parser.add_argument("--export_root", required=True, type=str, help="C6 export root containing npy/conf/mask")
    parser.add_argument("--output_manifest", required=True, type=str, help="Output jsonl path")
    parser.add_argument(
        "--keep_grades",
        default="A,B",
        type=str,
        help="Comma-separated grade list to keep (default: A,B)",
    )
    args = parser.parse_args()

    base_manifest = Path(args.base_manifest).resolve()
    quality_csv = Path(args.quality_csv).resolve()
    export_root = Path(args.export_root).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    keep_grades = {x.strip() for x in str(args.keep_grades).split(",") if x.strip()}

    q = pd.read_csv(quality_csv)
    q = q[q["grade"].isin(sorted(keep_grades))].copy()
    if q.empty:
        raise RuntimeError(f"No rows kept from quality csv by grades={sorted(keep_grades)}")

    path_map: Dict[str, str] = {}
    grade_map: Dict[str, str] = {}
    for _, r in q.iterrows():
        name = str(r["npy_name"])
        export_skel = str(r["export_skel"])
        path_map[name] = str((export_root / export_skel).resolve())
        grade_map[name] = str(r["grade"])

    total_rows = 0
    kept_rows = 0
    dropped_not_in_ab = 0
    dropped_non_fitness = 0

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with base_manifest.open("r", encoding="utf-8") as f, output_manifest.open("w", encoding="utf-8") as g:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_rows += 1
            row = json.loads(line)
            if str(row.get("dataset_id", "")).lower() != "fitness_aqa":
                dropped_non_fitness += 1
                continue

            old_path = str(row.get("path", ""))
            name = os.path.basename(old_path)
            if name not in path_map:
                dropped_not_in_ab += 1
                continue

            row["path"] = path_map[name]
            meta = row.get("meta", {})
            if not isinstance(meta, dict):
                meta = {}
            meta["joint_schema"] = "fitness_mediapipe_33j_xyz_c6_ab"
            meta["source_skeleton_path"] = path_map[name]
            meta["c6_grade"] = grade_map[name]
            row["meta"] = meta

            g.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept_rows += 1

    print("C6 A/B manifest build done")
    print(f"base_manifest: {base_manifest}")
    print(f"quality_csv: {quality_csv}")
    print(f"export_root: {export_root}")
    print(f"output_manifest: {output_manifest}")
    print(f"keep_grades: {sorted(keep_grades)}")
    print(f"total_rows: {total_rows}")
    print(f"kept_rows: {kept_rows}")
    print(f"dropped_non_fitness: {dropped_non_fitness}")
    print(f"dropped_not_in_ab: {dropped_not_in_ab}")


if __name__ == "__main__":
    main()
