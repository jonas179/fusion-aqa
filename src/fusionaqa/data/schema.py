from typing import Any, Dict, Mapping


MANIFEST_VERSION_V2 = 2

VALID_SPLITS = ("train", "val", "test")

TARGET_KEYS = ("score", "quality_bin", "subgrade_bin", "violations")
TARGET_MASK_KEYS = ("score", "quality_bin", "subgrade_bin", "violations", "rank")

LEGACY_FIELDS = ("score", "quality_bin", "violations")

REQUIRED_BASE_FIELDS = ("sample_id", "path", "action", "split")
REQUIRED_V2_FIELDS = (
    "manifest_version",
    "sample_id",
    "path",
    "action",
    "action_uid",
    "split",
    "dataset_id",
    "targets",
    "target_mask",
    "meta",
)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def is_manifest_v2(row: Dict[str, Any]) -> bool:
    version = row.get("manifest_version")
    try:
        if int(version) == MANIFEST_VERSION_V2:
            return True
    except (TypeError, ValueError):
        pass
    return ("targets" in row) or ("target_mask" in row)


def normalize_split(split: Any) -> str:
    split_str = str(split).strip().lower()
    if split_str in VALID_SPLITS:
        return split_str
    return "train"


def build_action_uid(dataset_id: Any, action: Any) -> str:
    ds = str(dataset_id or "unknown")
    try:
        action_id = int(action)
    except (TypeError, ValueError):
        action_id = 0
    return f"{ds}:{action_id}"


def merge_targets_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    targets = row.get("targets", {})
    if not isinstance(targets, dict):
        targets = {}
    merged = dict(targets)
    for key in TARGET_KEYS:
        if key in merged:
            continue
        if key in row and row.get(key) is not None:
            merged[key] = row.get(key)
    return merged


def build_default_target_mask(targets: Dict[str, Any]) -> Dict[str, float]:
    score_mask = 1.0 if "score" in targets else 0.0
    quality_mask = 1.0 if "quality_bin" in targets else score_mask
    subgrade_mask = 1.0 if "subgrade_bin" in targets else score_mask
    violations_mask = 1.0 if "violations" in targets else 0.0
    return {
        "score": score_mask,
        "quality_bin": quality_mask,
        "subgrade_bin": subgrade_mask,
        "violations": violations_mask,
        "rank": score_mask,
    }


def sanitize_target_mask(raw_mask: Any, targets: Dict[str, Any]) -> Dict[str, float]:
    defaults = build_default_target_mask(targets)
    if not isinstance(raw_mask, Mapping):
        return defaults

    alias_map = {
        "score": ("fine",),
        "quality_bin": ("coarse",),
        "subgrade_bin": ("subgrade",),
        "violations": ("violation",),
        "rank": (),
    }

    out = dict(defaults)
    for key in TARGET_MASK_KEYS:
        if key in raw_mask:
            out[key] = _clip01(_as_float(raw_mask.get(key), default=defaults[key]))
            continue
        for alias in alias_map.get(key, ()):
            if alias in raw_mask:
                out[key] = _clip01(_as_float(raw_mask.get(alias), default=defaults[key]))
                break
    return out

