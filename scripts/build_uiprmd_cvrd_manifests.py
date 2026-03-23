import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def _subject_from_entry(obj: Dict) -> int:
    meta = obj.get("meta", {}) if isinstance(obj.get("meta", {}), dict) else {}
    sub = meta.get("subject")
    try:
        sub_i = int(sub)
        if sub_i > 0:
            return sub_i
    except Exception:
        pass

    sample_id = str(obj.get("sample_id", ""))
    m = re.search(r"_s(\d+)_", sample_id, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))

    path = str(obj.get("path", ""))
    m = re.search(r"_s(\d+)_", path, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    raise ValueError(f"Cannot parse subject id from entry: sample_id={sample_id}, path={path}")


def _label_from_entry(obj: Dict) -> int:
    targets = obj.get("targets", {}) if isinstance(obj.get("targets", {}), dict) else {}
    meta = obj.get("meta", {}) if isinstance(obj.get("meta", {}), dict) else {}
    v = targets.get("violations")
    if isinstance(v, (list, tuple)):
        try:
            return int(any(float(x) > 0.5 for x in v))
        except Exception:
            pass
    if "is_incorrect" in meta:
        return int(bool(meta.get("is_incorrect")))
    # Fallback by file suffix.
    sid = str(obj.get("sample_id", "")).lower()
    return 1 if sid.endswith("_inc") else 0


def _fold_from_subject(subject_id: int, num_folds: int) -> int:
    # Match EGCN cv_rd spirit: episode-id modulo fold.
    return int((int(subject_id) - 1) % int(num_folds) + 1)


def _read_manifest(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_manifest(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _split_for_fold(subject_id: int, test_fold: int, val_fold: int, num_folds: int) -> str:
    fold_id = _fold_from_subject(subject_id=subject_id, num_folds=num_folds)
    if int(fold_id) == int(test_fold):
        return "test"
    if int(fold_id) == int(val_fold):
        return "val"
    return "train"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build UI-PRMD cv_rd manifests (5-fold) from existing merged manifest.")
    parser.add_argument("--input_manifest", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--num_folds", default=5, type=int)
    parser.add_argument("--keep_non_uiprmd", action="store_true", help="Keep other datasets unchanged in each fold manifest.")
    args = parser.parse_args()

    in_path = Path(args.input_manifest).resolve()
    out_dir = Path(args.output_dir).resolve()
    rows = _read_manifest(in_path)

    uiprmd_rows: List[Dict] = [x for x in rows if str(x.get("dataset_id", "")).lower() == "uiprmd"]
    other_rows: List[Dict] = [x for x in rows if str(x.get("dataset_id", "")).lower() != "uiprmd"]
    if not uiprmd_rows:
        raise RuntimeError("No UI-PRMD rows found in input manifest.")

    summary: Dict[str, Dict] = {"input_manifest": str(in_path), "num_folds": int(args.num_folds), "folds": {}}

    for test_fold in range(1, int(args.num_folds) + 1):
        val_fold = int(test_fold % int(args.num_folds) + 1)
        out_rows: List[Dict] = []
        split_cnt = Counter()
        split_label_cnt: Dict[str, Counter] = defaultdict(Counter)
        split_action_cnt: Dict[str, Counter] = defaultdict(Counter)

        for obj in uiprmd_rows:
            row = dict(obj)
            sub = _subject_from_entry(row)
            split = _split_for_fold(subject_id=sub, test_fold=test_fold, val_fold=val_fold, num_folds=args.num_folds)
            row["split"] = str(split)
            out_rows.append(row)

            y = _label_from_entry(row)
            split_cnt[split] += 1
            split_label_cnt[split][int(y)] += 1
            split_action_cnt[split][int(row.get("action", -1))] += 1

        if args.keep_non_uiprmd:
            out_rows.extend(other_rows)

        out_path = out_dir / f"uiprmd_cvrd_fold{test_fold}.jsonl"
        _write_manifest(out_path, out_rows)
        summary["folds"][f"fold{test_fold}"] = {
            "test_fold": int(test_fold),
            "val_fold": int(val_fold),
            "manifest": str(out_path),
            "split_count": dict(split_cnt),
            "split_label_count": {k: dict(v) for k, v in split_label_cnt.items()},
            "split_action_count": {k: dict(v) for k, v in split_action_cnt.items()},
        }
        print(f"[fold{test_fold}] saved: {out_path}")
        print(f"  split_count={dict(split_cnt)}")
        print(f"  split_label_count={ {k: dict(v) for k, v in split_label_cnt.items()} }")

    summary_path = out_dir / "uiprmd_cvrd_manifest_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
