#!/usr/bin/env python3
import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List, Tuple


ROUTES: Tuple[Dict, ...] = (
    {
        "name": "squat_kie",
        "action_id": 0,
        "src_idx": 0,
        "class_name": "error_knees_inward",
        "out_file": "fitness_squat_kie_1label.jsonl",
    },
    {
        "name": "squat_kfe",
        "action_id": 0,
        "src_idx": 1,
        "class_name": "error_knees_forward",
        "out_file": "fitness_squat_kfe_1label.jsonl",
    },
    {
        "name": "ohp_elbows",
        "action_id": 1,
        "src_idx": 2,
        "class_name": "error_elbows",
        "out_file": "fitness_ohp_elbows_1label.jsonl",
    },
    {
        "name": "ohp_knees",
        "action_id": 1,
        "src_idx": 3,
        "class_name": "error_knees",
        "out_file": "fitness_ohp_knees_1label.jsonl",
    },
)


def _to_list4(v) -> List[float]:
    if isinstance(v, (list, tuple)):
        arr = [float(x) for x in v]
    else:
        arr = []
    if len(arr) < 4:
        arr = arr + [0.0] * (4 - len(arr))
    return arr[:4]


def _to_mask(target_mask: Dict, default: float) -> float:
    if not isinstance(target_mask, dict):
        return float(default)
    if "violations" in target_mask:
        try:
            return float(target_mask["violations"])
        except Exception:
            return float(default)
    if "violation" in target_mask:
        try:
            return float(target_mask["violation"])
        except Exception:
            return float(default)
    return float(default)


def _split_counts(rows: List[Dict]) -> Dict[str, int]:
    c = {"train": 0, "val": 0, "test": 0}
    for r in rows:
        s = str(r.get("split", "train"))
        if s in c:
            c[s] += 1
    return c


def _positive_counts(rows: List[Dict]) -> Dict[str, int]:
    c = {"train": 0, "val": 0, "test": 0}
    for r in rows:
        s = str(r.get("split", "train"))
        if s not in c:
            continue
        raw = r.get("violations", r.get("targets", {}).get("violations", []))
        v = 0.0
        if isinstance(raw, (list, tuple)) and len(raw) > 0:
            try:
                v = float(raw[0])
            except Exception:
                v = 0.0
        if v > 0.5:
            c[s] += 1
    return c


def _rewrite_row(row: Dict, route: Dict) -> Dict:
    out = copy.deepcopy(row)
    targets = out.get("targets", {})
    if not isinstance(targets, dict):
        targets = {}

    raw_viol = targets.get("violations", out.get("violations", []))
    full_viol = _to_list4(raw_viol)
    new_viol = [float(full_viol[int(route["src_idx"])])]
    targets["violations"] = new_viol
    out["targets"] = targets
    out["violations"] = new_viol

    tm = out.get("target_mask", {})
    vmask = _to_mask(tm, default=1.0)
    if not isinstance(tm, dict):
        tm = {}
    tm["violations"] = float(vmask)
    tm["violation"] = float(vmask)
    out["target_mask"] = tm

    # Route-local action id so each route can train a 1-action model.
    out["action"] = 0
    ds = str(out.get("dataset_id", out.get("dataset", "fitness_aqa")))
    out["action_uid"] = f"{ds}:{route['name']}"
    return out


def _write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 4 one-error manifests from fitness 4-label manifest.")
    parser.add_argument("--input_manifest", required=True, type=str)
    parser.add_argument("--out_dir", required=True, type=str)
    args = parser.parse_args()

    in_path = Path(args.input_manifest).resolve()
    out_dir = Path(args.out_dir).resolve()
    rows: List[Dict] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    print(f"input: {in_path}")
    for route in ROUTES:
        out_rows: List[Dict] = []
        aid = int(route["action_id"])
        for row in rows:
            try:
                a = int(row.get("action", -1))
            except Exception:
                a = -1
            if a != aid:
                continue
            out_rows.append(_rewrite_row(row=row, route=route))

        out_path = out_dir / str(route["out_file"])
        _write_jsonl(out_path, out_rows)
        split_c = _split_counts(out_rows)
        pos_c = _positive_counts(out_rows)
        print(
            f"{route['name']}: {out_path} "
            f"count={len(out_rows)} splits={split_c} positives={pos_c} "
            f"class={route['class_name']}"
        )


if __name__ == "__main__":
    main()
