import hashlib
import math
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import pandas as pd
except Exception:
    pd = None


_EXERCISE_RE = re.compile(r"^Es(?P<eid>\d+)$", re.IGNORECASE)
_CLINICAL_COL_RE = re.compile(r"clinical\s*(TS|PO|CF)\s*Ex#\s*(\d+)", re.IGNORECASE)
_VALID_EXERCISE_IDS = {1, 2, 3, 4, 5}


def _stable_fraction(text: str) -> float:
    h = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / float(0xFFFFFFFF)


def _subject_split(subject_id: str) -> str:
    f = _stable_fraction(subject_id)
    if f < 0.8:
        return "train"
    if f < 0.9:
        return "val"
    return "test"


def _quality_bin(score: float, num_bins: int, score_max: float) -> int:
    x = max(0.0, min(float(score), score_max)) / max(1e-6, score_max)
    idx = int(x * num_bins)
    return min(num_bins - 1, max(0, idx))


def _parse_context(root: Path, csv_path: Path) -> Optional[Tuple[str, str, str, str]]:
    """
    Return tuple: (cohort, subgroup, subject_id, exercise_name).
    Expected path examples:
    - CG/Expert/E_ID1/Es4/Raw/JointPosition*.csv
    - GPP/BackPain/B_ID2/Es1/Raw/JointPosition*.csv
    """
    try:
        rel_parts = csv_path.relative_to(root).parts
    except Exception:
        return None

    ex_idx = -1
    for i, part in enumerate(rel_parts):
        if _EXERCISE_RE.match(part):
            ex_idx = i
            break
    if ex_idx < 2:
        return None

    cohort = rel_parts[0]
    subgroup = rel_parts[1]
    subject_id = rel_parts[ex_idx - 1]
    exercise = rel_parts[ex_idx]
    return cohort, subgroup, subject_id, exercise


def _find_label_file(exercise_dir: Path, subject_id: str) -> Optional[Path]:
    label_dir = exercise_dir / "Label"
    if not label_dir.exists():
        label_dir = None

    if label_dir is not None:
        exact = label_dir / f"ClinicalAssessment_{subject_id}.xlsx"
        if exact.exists():
            return exact

        candidates = sorted(label_dir.glob("ClinicalAssessment_*.xlsx"))
        if candidates:
            return candidates[0]

    # Fallback: some exercises miss Label/ files for this subject, but
    # neighboring exercise folders contain a ClinicalAssessment file with
    # scores for Ex#1-Ex#5.
    subject_dir = exercise_dir.parent
    recursive_exact = sorted(subject_dir.rglob(f"ClinicalAssessment_{subject_id}.xlsx"))
    if recursive_exact:
        return recursive_exact[0]
    recursive_any = sorted(subject_dir.rglob("ClinicalAssessment_*.xlsx"))
    if recursive_any:
        return recursive_any[0]
    return None


def _read_scores_from_clinical_xlsx(
    xlsx_path: Path,
    cache: Dict[str, Dict[str, Dict[int, float]]],
) -> Dict[str, Dict[int, float]]:
    key = str(xlsx_path.resolve())
    if key in cache:
        return cache[key]
    if pd is None:
        cache[key] = {"ts": {}, "po": {}, "cf": {}}
        return cache[key]

    out: Dict[str, Dict[int, float]] = {"ts": {}, "po": {}, "cf": {}}
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unknown extension is not supported and will be removed",
            )
            df = pd.read_excel(xlsx_path)
    except Exception:
        cache[key] = {"ts": {}, "po": {}, "cf": {}}
        return cache[key]
    if df.empty:
        cache[key] = {"ts": {}, "po": {}, "cf": {}}
        return cache[key]

    row = df.iloc[0]
    for col in df.columns:
        m = _CLINICAL_COL_RE.search(str(col))
        if not m:
            continue
        score_name = str(m.group(1)).strip().lower()
        ex_num = int(m.group(2))
        val = row.get(col)
        try:
            score = float(val)
        except (TypeError, ValueError):
            continue
        if score_name in out:
            out[score_name][ex_num] = score

    cache[key] = out
    return out


def _safe_optional_float(value: object) -> Optional[float]:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return x


def build_kimore_manifest_rows(
    kimore_root: str,
    num_bins: int = 5,
    score_source: str = "ts",
    score_max: float = 0.0,
) -> List[Dict]:
    root = Path(kimore_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"KiMoRe root not found: {kimore_root}")
    score_source = str(score_source).strip().lower()
    if score_source not in {"ts", "po", "cf"}:
        raise ValueError(f"Unsupported score_source={score_source}, expected one of: ts, po, cf")
    if float(score_max) > 0.0:
        active_score_max = float(score_max)
    else:
        active_score_max = {"ts": 50.0, "po": 15.0, "cf": 35.0}[score_source]

    csv_paths = sorted(root.rglob("JointPosition*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No JointPosition*.csv found under: {kimore_root}")

    rows: List[Dict] = []
    xlsx_cache: Dict[str, Dict[str, Dict[int, float]]] = {}

    for csv_path in csv_paths:
        context = _parse_context(root=root, csv_path=csv_path)
        if context is None:
            continue
        cohort, subgroup, subject_id, exercise = context
        m = _EXERCISE_RE.match(exercise)
        if m is None:
            continue
        exercise_id = int(m.group("eid"))
        if exercise_id not in _VALID_EXERCISE_IDS:
            # KiMoRe clinical sheets contain Ex#1..Ex#5 only.
            continue
        action = max(0, exercise_id - 1)

        exercise_dir = csv_path.parents[1]
        label_file = _find_label_file(exercise_dir=exercise_dir, subject_id=subject_id)

        score_ts = None
        score_po = None
        score_cf = None
        score = None
        if label_file is not None:
            score_map = _read_scores_from_clinical_xlsx(label_file, cache=xlsx_cache)
            score_ts = _safe_optional_float(score_map.get("ts", {}).get(exercise_id))
            score_po = _safe_optional_float(score_map.get("po", {}).get(exercise_id))
            score_cf = _safe_optional_float(score_map.get("cf", {}).get(exercise_id))
            score_lookup = {"ts": score_ts, "po": score_po, "cf": score_cf}
            score = score_lookup.get(score_source)

        targets: Dict[str, object] = {}
        if score is not None:
            targets["score"] = float(score)
            targets["quality_bin"] = _quality_bin(float(score), num_bins=num_bins, score_max=active_score_max)

        score_mask = 1.0 if "score" in targets else 0.0
        quality_mask = 1.0 if "quality_bin" in targets else score_mask
        target_mask = {
            "score": score_mask,
            "quality_bin": quality_mask,
            "subgrade_bin": 0.0,
            "violations": 0.0,
            "rank": score_mask,
        }

        rel_path = str(csv_path.relative_to(root)).replace("\\", "/")
        sample_id = f"kimore_{subject_id}_{exercise}_{csv_path.stem}"

        rows.append(
            {
                "sample_id": sample_id,
                "path": rel_path,
                "action": action,
                "action_uid": f"kimore:es{exercise_id}",
                "split": _subject_split(subject_id),
                "dataset": "kimore",
                "dataset_id": "kimore",
                "targets": targets,
                "target_mask": target_mask,
                "meta": {
                    "cohort": cohort,
                    "group_id": f"{cohort}/{subgroup}",
                    "subject_id": subject_id,
                    "exercise_id": exercise_id,
                    "raw_file": csv_path.name,
                    "label_file": str(label_file.relative_to(root)).replace("\\", "/") if label_file else "",
                    "joint_schema": "kimore_jointposition_25j_xyzt",
                    "score_source": f"clinical_{score_source}" if score is not None else "none",
                    "score_source_type": score_source,
                    "score_source_max": active_score_max,
                    "score_ts": score_ts,
                    "score_po": score_po,
                    "score_cf": score_cf,
                },
            }
        )

    if not rows:
        raise RuntimeError("No valid KiMoRe rows parsed from JointPosition csv files.")
    return rows
