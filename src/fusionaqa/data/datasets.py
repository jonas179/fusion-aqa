import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from fusionaqa.data.manifest import AQASample
from fusionaqa.data.skeleton_io import load_skeleton, normalize_skeleton, temporal_resample
from fusionaqa.data.transforms import build_augment
from fusionaqa.utils.io import load_jsonl


class AQADataset(Dataset):
    def __init__(
        self,
        samples: List[AQASample],
        sequence_length: int,
        split: str,
        num_violations: int,
        num_bins: int,
        num_subgrades: int,
        score_range: Tuple[float, float],
        augment_cfg: Optional[Dict] = None,
    ) -> None:
        self.samples = samples
        self.sequence_length = int(sequence_length)
        self.split = split
        self.num_violations = int(max(1, num_violations))
        self.num_bins = int(max(1, num_bins))
        self.num_subgrades = int(max(2, num_subgrades))
        self.score_min = float(score_range[0])
        self.score_max = float(score_range[1])
        self.score_den = max(1e-6, self.score_max - self.score_min)
        self.augment = build_augment(augment_cfg or {}) if split == "train" else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        seq = load_skeleton(s.path)
        seq = normalize_skeleton(seq)
        if self.augment is not None:
            seq = self.augment(seq)
        seq = temporal_resample(seq, self.sequence_length)

        targets = s.targets or {}
        target_mask = s.target_mask or {}

        score_raw = _to_float(targets.get("score", s.score), default=float(s.score))
        score_norm = float((score_raw - self.score_min) / self.score_den)
        score_norm = float(np.clip(score_norm, 0.0, 1.0))
        quality_bin = _to_int(targets.get("quality_bin", s.quality_bin), default=int(score_norm * self.num_bins))
        quality_bin = int(np.clip(quality_bin, 0, self.num_bins - 1))
        if "subgrade_bin" in targets:
            subgrade_bin = _to_int(targets.get("subgrade_bin"), default=0)
            subgrade_bin = int(np.clip(subgrade_bin, 0, self.num_subgrades - 1))
        else:
            subgrade_bin = int(np.clip(round(score_norm * (self.num_subgrades - 1)), 0, self.num_subgrades - 1))

        violation_vec = np.zeros(self.num_violations, dtype=np.float32)
        violations = targets.get("violations", s.violations)
        if violations:
            src = np.asarray(violations, dtype=np.float32).reshape(-1)
            n = min(self.num_violations, src.shape[0])
            violation_vec[:n] = src[:n]

        score_mask = _mask_value(
            target_mask=target_mask,
            key="score",
            aliases=("fine",),
            default=1.0 if "score" in targets else 0.0,
        )
        coarse_mask = _mask_value(
            target_mask=target_mask,
            key="quality_bin",
            aliases=("coarse",),
            default=1.0 if "quality_bin" in targets else score_mask,
        )
        subgrade_mask = _mask_value(
            target_mask=target_mask,
            key="subgrade_bin",
            aliases=("subgrade",),
            default=1.0 if "subgrade_bin" in targets else score_mask,
        )
        violations_mask = _mask_value(
            target_mask=target_mask,
            key="violations",
            aliases=("violation",),
            default=1.0 if "violations" in targets else 0.0,
        )
        rank_mask = _mask_value(
            target_mask=target_mask,
            key="rank",
            aliases=(),
            default=score_mask,
        )

        x = torch.from_numpy(seq).float()  # [T, J, C]
        out: Dict[str, torch.Tensor] = {
            "x": x,
            "action": torch.tensor(s.action, dtype=torch.long),
            "score": torch.tensor(score_norm, dtype=torch.float32),
            "score_raw": torch.tensor(score_raw, dtype=torch.float32),
            "quality_bin": torch.tensor(quality_bin, dtype=torch.long),
            "subgrade_bin": torch.tensor(subgrade_bin, dtype=torch.long),
            "violations": torch.from_numpy(violation_vec),
            "target_mask": {
                "score": torch.tensor(score_mask, dtype=torch.float32),
                "quality_bin": torch.tensor(coarse_mask, dtype=torch.float32),
                "subgrade_bin": torch.tensor(subgrade_mask, dtype=torch.float32),
                "violations": torch.tensor(violations_mask, dtype=torch.float32),
                "rank": torch.tensor(rank_mask, dtype=torch.float32),
            },
        }
        out["dataset_id"] = s.dataset_id
        out["action_uid"] = s.action_uid
        out["sample_id"] = s.sample_id
        return out


def _resolve_path(raw_path: str, base_dir: Path) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def _to_samples(rows: List[Dict], base_dir: Path) -> List[AQASample]:
    samples: List[AQASample] = []
    for row in rows:
        split = row.get("split", "train")
        if split not in {"train", "val", "test"}:
            split = "train"
        targets = _merge_targets(row)
        target_mask = _merge_target_mask(row, targets)
        action = _to_int(row.get("action"), default=0)
        dataset = str(row.get("dataset_id", row.get("dataset", "unknown")))
        score = _to_float(targets.get("score", row.get("score", 0.0)), default=0.0)
        quality_bin = _to_int(targets.get("quality_bin", row.get("quality_bin", 0)), default=0)
        violations = _to_violation_list(targets.get("violations", row.get("violations", [])))
        samples.append(
            AQASample(
                sample_id=row["sample_id"],
                path=_resolve_path(row["path"], base_dir),
                action=action,
                score=score,
                split=split,
                quality_bin=quality_bin,
                violations=violations,
                dataset=dataset,
                action_uid=str(row.get("action_uid", f"{dataset}:{action}")),
                dataset_id=dataset,
                targets=targets,
                target_mask=target_mask,
                meta=row.get("meta", {}),
            )
        )
    return samples


def load_manifest_splits(manifest_path: str) -> Tuple[List[AQASample], List[AQASample], List[AQASample]]:
    rows = load_jsonl(manifest_path)
    base_dir = Path(manifest_path).resolve().parent
    samples = _to_samples(rows, base_dir)
    train = [s for s in samples if s.split == "train"]
    val = [s for s in samples if s.split == "val"]
    test = [s for s in samples if s.split == "test"]
    return train, val, test


def _stable_fraction(text: str) -> float:
    h = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / float(0xFFFFFFFF)


def _rebuild_splits(samples: List[AQASample]) -> Tuple[List[AQASample], List[AQASample], List[AQASample]]:
    train: List[AQASample] = []
    val: List[AQASample] = []
    test: List[AQASample] = []
    for s in samples:
        f = _stable_fraction(s.sample_id)
        if f < 0.8:
            s.split = "train"
            train.append(s)
        elif f < 0.9:
            s.split = "val"
            val.append(s)
        else:
            s.split = "test"
            test.append(s)
    return train, val, test


def create_dataloaders(cfg: Dict, manifest_path: str) -> Dict[str, DataLoader]:
    train, val, test = load_manifest_splits(manifest_path)
    all_samples = train + val + test
    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        train, val, test = _rebuild_splits(all_samples)
        print(
            f"[create_dataloaders] split fallback activated -> "
            f"train={len(train)} val={len(val)} test={len(test)}"
        )

    batch_size = int(cfg["data"]["batch_size"])
    num_workers = int(cfg["data"].get("num_workers", 0))
    num_violations = len(cfg["data"].get("violation_classes", ["generic_incorrect"]))
    num_bins = int(cfg["data"]["num_quality_bins"])
    num_subgrades = int(cfg["model"].get("num_subgrades", 21))
    score_range = tuple(cfg["data"].get("score_range", [0.0, 1.0]))
    num_actions = int(cfg["model"]["num_actions"])

    if all_samples:
        action_max = max(s.action for s in all_samples)
        if action_max >= num_actions:
            raise ValueError(
                f"Manifest action id {action_max} exceeds model.num_actions={num_actions}. "
                "Please increase config model.num_actions or remap action ids."
            )

    train_set = AQADataset(
        samples=train,
        sequence_length=cfg["data"]["sequence_length"],
        split="train",
        num_violations=num_violations,
        num_bins=num_bins,
        num_subgrades=num_subgrades,
        score_range=score_range,
        augment_cfg=cfg["data"].get("augment", {}),
    )
    val_set = AQADataset(
        samples=val,
        sequence_length=cfg["data"]["sequence_length"],
        split="val",
        num_violations=num_violations,
        num_bins=num_bins,
        num_subgrades=num_subgrades,
        score_range=score_range,
    )
    test_set = AQADataset(
        samples=test,
        sequence_length=cfg["data"]["sequence_length"],
        split="test",
        num_violations=num_violations,
        num_bins=num_bins,
        num_subgrades=num_subgrades,
        score_range=score_range,
    )

    return {
        "train": DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=False),
        "val": DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False),
        "test": DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False),
    }


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _to_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _to_mask(value: Any, default: float) -> float:
    v = _to_float(value, default=default)
    return float(np.clip(v, 0.0, 1.0))


def _to_violation_list(value: Any) -> List[float]:
    if value is None:
        return []
    if isinstance(value, list):
        return [float(v) for v in value]
    if isinstance(value, tuple):
        return [float(v) for v in value]
    if isinstance(value, np.ndarray):
        return [float(v) for v in value.reshape(-1)]
    if isinstance(value, (int, float)):
        return [float(value)]
    return []


def _merge_targets(row: Dict[str, Any]) -> Dict[str, Any]:
    targets = dict(row.get("targets", {}))
    if "score" not in targets and "score" in row:
        targets["score"] = row.get("score")
    if "quality_bin" not in targets and "quality_bin" in row:
        targets["quality_bin"] = row.get("quality_bin")
    if "subgrade_bin" not in targets and "subgrade_bin" in row:
        targets["subgrade_bin"] = row.get("subgrade_bin")
    if "violations" not in targets and "violations" in row:
        targets["violations"] = row.get("violations")
    return targets


def _merge_target_mask(row: Dict[str, Any], targets: Dict[str, Any]) -> Dict[str, float]:
    raw = row.get("target_mask", {})
    score_default = 1.0 if "score" in targets else 0.0
    quality_default = 1.0 if "quality_bin" in targets else score_default
    subgrade_default = 1.0 if "subgrade_bin" in targets else score_default
    violations_default = 1.0 if "violations" in targets else 0.0
    rank_default = score_default
    return {
        "score": _to_mask(raw.get("score", raw.get("fine", score_default)), default=score_default),
        "quality_bin": _to_mask(raw.get("quality_bin", raw.get("coarse", quality_default)), default=quality_default),
        "subgrade_bin": _to_mask(raw.get("subgrade_bin", raw.get("subgrade", subgrade_default)), default=subgrade_default),
        "violations": _to_mask(raw.get("violations", raw.get("violation", violations_default)), default=violations_default),
        "rank": _to_mask(raw.get("rank", rank_default), default=rank_default),
    }


def _mask_value(target_mask: Dict[str, Any], key: str, aliases: Tuple[str, ...], default: float) -> float:
    if key in target_mask:
        return _to_mask(target_mask.get(key), default=default)
    for alias in aliases:
        if alias in target_mask:
            return _to_mask(target_mask.get(alias), default=default)
    return _to_mask(default, default=default)
