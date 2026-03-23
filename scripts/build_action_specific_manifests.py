import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def _to_list4(v) -> List[float]:
    if isinstance(v, (list, tuple)):
        arr = [float(x) for x in v]
    else:
        arr = []
    if len(arr) < 4:
        arr = arr + [0.0] * (4 - len(arr))
    return arr[:4]


def _to_mask(target_mask: Dict, key: str, default: float) -> float:
    if not isinstance(target_mask, dict):
        return float(default)
    if key in target_mask:
        try:
            return float(target_mask[key])
        except Exception:
            return float(default)
    if key == "violations" and "violation" in target_mask:
        try:
            return float(target_mask["violation"])
        except Exception:
            return float(default)
    return float(default)


def _rewrite_row(row: Dict, keep_idxs: Sequence[int], action_name: str) -> Dict:
    out = copy.deepcopy(row)
    targets = out.get("targets", {})
    if not isinstance(targets, dict):
        targets = {}
    raw_viol = targets.get("violations", out.get("violations", []))
    full_viol = _to_list4(raw_viol)
    new_viol = [float(full_viol[i]) for i in keep_idxs]
    targets["violations"] = new_viol
    out["targets"] = targets
    out["violations"] = new_viol

    tm = out.get("target_mask", {})
    vmask = _to_mask(tm, key="violations", default=1.0 if len(new_viol) > 0 else 0.0)
    if not isinstance(tm, dict):
        tm = {}
    tm["violations"] = float(vmask)
    tm["violation"] = float(vmask)
    out["target_mask"] = tm

    out["action"] = 0
    ds = str(out.get("dataset_id", out.get("dataset", "fitness_aqa")))
    out["action_uid"] = f"{ds}:{action_name}"
    return out


def _build_split(
    rows: List[Dict],
    action_id: int,
    keep_idxs: Sequence[int],
    action_name: str,
) -> List[Dict]:
    out = []
    for row in rows:
        try:
            a = int(row.get("action", -1))
        except Exception:
            a = -1
        if a != int(action_id):
            continue
        out.append(_rewrite_row(row=row, keep_idxs=keep_idxs, action_name=action_name))
    return out


def _write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _split_counts(rows: List[Dict]) -> Dict[str, int]:
    c = {"train": 0, "val": 0, "test": 0}
    for r in rows:
        s = str(r.get("split", "train"))
        if s in c:
            c[s] += 1
    return c


def main() -> None:
    parser = argparse.ArgumentParser(description="Build action-specific 2-label manifests from fitness 4-label manifest.")
    parser.add_argument("--input_manifest", required=True, type=str)
    parser.add_argument("--out_dir", required=True, type=str)
    args = parser.parse_args()

    in_path = Path(args.input_manifest).resolve()
    out_dir = Path(args.out_dir).resolve()
    rows = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    # Action mapping from current manifest:
    # action=0 -> Squat (indices 0,1)
    # action=1 -> OHP   (indices 2,3)
    squat_rows = _build_split(rows=rows, action_id=0, keep_idxs=(0, 1), action_name="squat")
    ohp_rows = _build_split(rows=rows, action_id=1, keep_idxs=(2, 3), action_name="ohp")

    squat_path = out_dir / "fitness_squat_2label.jsonl"
    ohp_path = out_dir / "fitness_ohp_2label.jsonl"
    _write_jsonl(squat_path, squat_rows)
    _write_jsonl(ohp_path, ohp_rows)

    print(f"input: {in_path}")
    print(f"squat: {squat_path} count={len(squat_rows)} splits={_split_counts(squat_rows)}")
    print(f"ohp:   {ohp_path} count={len(ohp_rows)} splits={_split_counts(ohp_rows)}")


if __name__ == "__main__":
    main()

