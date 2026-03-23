import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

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
        coord_mode: str = "keep",
        violation_classes: Optional[List[str]] = None,
        default_fps: float = 30.0,
        enable_interval_supervision: bool = False,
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
        self.coord_mode = str(coord_mode).strip().lower()
        self.default_fps = float(max(1e-3, float(default_fps)))
        self.enable_interval_supervision = bool(enable_interval_supervision)
        if isinstance(violation_classes, (list, tuple)) and len(violation_classes) > 0:
            cls = [str(x) for x in violation_classes]
            if len(cls) < self.num_violations:
                cls.extend([f"violation_{i}" for i in range(len(cls), self.num_violations)])
            self.violation_classes = cls[: self.num_violations]
        else:
            self.violation_classes = [f"violation_{i}" for i in range(self.num_violations)]

    @staticmethod
    def _parse_time_intervals(raw: Any) -> List[Tuple[float, float]]:
        if not isinstance(raw, (list, tuple)):
            return []
        out: List[Tuple[float, float]] = []
        for item in raw:
            start_sec = None
            end_sec = None
            if isinstance(item, dict):
                start_sec = item.get("start", item.get("start_sec", item.get("begin", item.get("s"))))
                end_sec = item.get("end", item.get("end_sec", item.get("finish", item.get("e"))))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                start_sec = item[0]
                end_sec = item[1]
            if start_sec is None or end_sec is None:
                continue
            s = _to_float(start_sec, default=-1.0)
            e = _to_float(end_sec, default=-1.0)
            if s < 0.0 or e < 0.0:
                continue
            if e < s:
                s, e = e, s
            out.append((float(s), float(e)))
        return out

    def _build_interval_supervision(
        self,
        sample: AQASample,
        violation_vec: np.ndarray,
        source_frames: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        mask = np.zeros((self.num_violations, self.sequence_length), dtype=np.float32)
        valid = np.zeros((self.num_violations,), dtype=np.float32)
        if not self.enable_interval_supervision:
            return mask, valid
        if int(source_frames) <= 0:
            return mask, valid
        meta = sample.meta if isinstance(sample.meta, dict) else {}
        raw_map = meta.get("violation_intervals_sec", {})
        if not isinstance(raw_map, dict) or not raw_map:
            return mask, valid

        normalized_map: Dict[str, Any] = {}
        for k, v in raw_map.items():
            normalized_map[str(k).strip().lower()] = v

        fps = _to_float(meta.get("source_fps", meta.get("fps", self.default_fps)), default=self.default_fps)
        fps = float(max(1e-3, fps))
        src_t = max(1, int(source_frames))
        dst_t = max(1, int(self.sequence_length))
        ratio = float(dst_t - 1) / float(max(1, src_t - 1))

        for vidx, vname in enumerate(self.violation_classes):
            if vidx >= int(violation_vec.shape[0]):
                break
            if float(violation_vec[vidx]) <= 0.5:
                continue
            raw_intervals = normalized_map.get(str(vname).strip().lower())
            parsed = self._parse_time_intervals(raw_intervals)
            if not parsed:
                continue
            valid[vidx] = 1.0
            for start_sec, end_sec in parsed:
                start_src = int(round(start_sec * fps))
                end_src = int(round(end_sec * fps))
                start_src = int(np.clip(start_src, 0, src_t - 1))
                end_src = int(np.clip(end_src, start_src, src_t - 1))
                start_dst = int(np.floor(start_src * ratio))
                end_dst = int(np.ceil(end_src * ratio))
                start_dst = int(np.clip(start_dst, 0, dst_t - 1))
                end_dst = int(np.clip(end_dst, start_dst, dst_t - 1))
                mask[vidx, start_dst : end_dst + 1] = 1.0
        return mask, valid

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        seq = load_skeleton(s.path)
        seq = normalize_skeleton(seq)
        if self.augment is not None:
            seq = self.augment(seq)
        source_frames = int(seq.shape[0])
        seq = temporal_resample(seq, self.sequence_length)
        if self.coord_mode in {"zero_z", "xy_zero_z"} and seq.shape[-1] >= 3:
            seq = seq.copy()
            seq[..., 2] = 0.0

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
        interval_mask, interval_valid = self._build_interval_supervision(
            sample=s,
            violation_vec=violation_vec,
            source_frames=source_frames,
        )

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
            "violation_interval_mask": torch.from_numpy(interval_mask),
            "violation_interval_valid": torch.from_numpy(interval_valid),
            "target_mask": {
                "score": torch.tensor(score_mask, dtype=torch.float32),
                "quality_bin": torch.tensor(coarse_mask, dtype=torch.float32),
                "subgrade_bin": torch.tensor(subgrade_mask, dtype=torch.float32),
                "violations": torch.tensor(violations_mask, dtype=torch.float32),
                "rank": torch.tensor(rank_mask, dtype=torch.float32),
            },
        }
        is_pseudo = bool((s.meta or {}).get("is_pseudo", False))
        out["is_pseudo"] = torch.tensor(1.0 if is_pseudo else 0.0, dtype=torch.float32)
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


def _canonical_action_uid(sample: AQASample) -> str:
    uid = str(sample.action_uid or "").strip()
    if uid:
        return uid
    ds = str(sample.dataset_id or sample.dataset or "unknown").strip() or "unknown"
    return f"{ds}:{int(sample.action)}"


def _remap_actions_by_action_uid(samples: List[AQASample], cfg: Dict) -> None:
    if not samples:
        return

    unique_uids = sorted({_canonical_action_uid(s) for s in samples})
    uid_to_idx = {uid: idx for idx, uid in enumerate(unique_uids)}
    changed = 0

    for s in samples:
        uid = _canonical_action_uid(s)
        new_action = int(uid_to_idx[uid])
        if int(s.action) != new_action:
            if not isinstance(s.meta, dict):
                s.meta = {}
            s.meta["raw_action_id"] = int(s.action)
            changed += 1
        s.action = new_action
        s.action_uid = uid

    need_actions = int(len(unique_uids))
    cur_actions = int(cfg["model"].get("num_actions", need_actions))
    if cur_actions < need_actions:
        cfg["model"]["num_actions"] = need_actions
        print(
            f"[create_dataloaders] model.num_actions auto-updated: "
            f"{cur_actions} -> {need_actions} (from action_uid mapping)"
        )
    else:
        cfg["model"]["num_actions"] = cur_actions

    print(
        f"[create_dataloaders] action_uid remap: unique={need_actions}, "
        f"changed_samples={changed}, model.num_actions={cfg['model']['num_actions']}"
    )


def _sample_violation_vector(sample: AQASample, num_violations: int) -> np.ndarray:
    vec = np.zeros(int(num_violations), dtype=np.float32)
    targets = sample.targets if isinstance(sample.targets, dict) else {}
    raw = targets.get("violations", sample.violations)
    if raw is None:
        return vec
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    n = min(int(num_violations), int(arr.shape[0]))
    if n > 0:
        vec[:n] = arr[:n]
    return vec


def _infer_action_violation_mask(
    train_samples: List[AQASample],
    num_actions: int,
    num_violations: int,
) -> List[List[float]]:
    mask = np.zeros((int(num_actions), int(num_violations)), dtype=np.float32)
    for s in train_samples:
        a = int(s.action)
        if a < 0 or a >= int(num_actions):
            continue
        vec = _sample_violation_vector(s, num_violations=num_violations)
        mask[a] = np.maximum(mask[a], (vec > 0.5).astype(np.float32))

    # Keep unseen actions safe: do not mask out any class.
    for a in range(int(num_actions)):
        if float(mask[a].sum()) <= 0.0:
            mask[a, :] = 1.0
    return mask.tolist()


def _inject_action_violation_mask_cfg(cfg: Dict, action_mask: List[List[float]]) -> None:
    cfg.setdefault("data", {})
    cfg.setdefault("model", {})
    cfg["data"]["action_violation_mask"] = action_mask
    if "action_violation_mask" not in cfg["model"]:
        cfg["model"]["action_violation_mask"] = action_mask
    print(
        "[create_dataloaders] action_violation_mask inferred: "
        f"actions={len(action_mask)}, classes={len(action_mask[0]) if action_mask else 0}"
    )


def _build_balanced_sampler_weights(
    train_samples: List[AQASample],
    action_mask: List[List[float]],
    num_violations: int,
    power: float = 0.5,
    max_scale: float = 6.0,
) -> List[float]:
    if not train_samples:
        return []
    c = int(max(1, num_violations))
    mask_arr = np.asarray(action_mask, dtype=np.float32) if action_mask else None
    keys: List[str] = []
    for s in train_samples:
        a = int(s.action)
        vec = (_sample_violation_vector(s, num_violations=c) > 0.5).astype(np.int32)
        if isinstance(mask_arr, np.ndarray) and mask_arr.ndim == 2 and 0 <= a < mask_arr.shape[0]:
            active = (mask_arr[a] > 0.5).astype(np.int32)
            vec = vec * active
        key = f"{a}:" + "".join(str(int(x)) for x in vec.tolist())
        keys.append(key)
    counts: Dict[str, int] = {}
    for k in keys:
        counts[k] = int(counts.get(k, 0) + 1)
    max_count = float(max(counts.values())) if counts else 1.0
    p = float(max(0.0, power))
    clip_max = float(max(1.0, max_scale))
    weights: List[float] = []
    for k in keys:
        cnt = float(max(1, counts.get(k, 1)))
        w = (max_count / cnt) ** p
        w = float(min(clip_max, max(1.0, w)))
        weights.append(w)
    return weights


def _infer_auto_violation_pos_weight(
    train_samples: List[AQASample],
    action_mask: List[List[float]],
    num_violations: int,
    clip_max: float = 12.0,
) -> List[float]:
    c = int(num_violations)
    totals = np.zeros(c, dtype=np.float64)
    positives = np.zeros(c, dtype=np.float64)
    mask_arr = np.asarray(action_mask, dtype=np.float32) if action_mask else None

    for s in train_samples:
        a = int(s.action)
        vec = _sample_violation_vector(s, num_violations=c)
        if isinstance(mask_arr, np.ndarray) and mask_arr.ndim == 2 and 0 <= a < mask_arr.shape[0]:
            active = mask_arr[a] > 0.5
        else:
            active = np.ones(c, dtype=np.bool_)
        totals += active.astype(np.float64)
        positives += ((vec > 0.5) & active).astype(np.float64)

    weights = np.ones(c, dtype=np.float64)
    cap = float(max(1.0, clip_max))
    for i in range(c):
        if totals[i] <= 1e-6:
            weights[i] = 1.0
            continue
        neg = max(0.0, totals[i] - positives[i])
        pos = max(1e-6, positives[i])
        w = neg / pos
        weights[i] = float(min(cap, max(1.0, w)))
    return weights.astype(np.float32).tolist()


def _infer_violation_class_prior(
    train_samples: List[AQASample],
    action_mask: List[List[float]],
    num_violations: int,
    eps: float = 1e-4,
) -> List[float]:
    c = int(num_violations)
    totals = np.zeros(c, dtype=np.float64)
    positives = np.zeros(c, dtype=np.float64)
    mask_arr = np.asarray(action_mask, dtype=np.float32) if action_mask else None

    for s in train_samples:
        a = int(s.action)
        vec = _sample_violation_vector(s, num_violations=c)
        if isinstance(mask_arr, np.ndarray) and mask_arr.ndim == 2 and 0 <= a < mask_arr.shape[0]:
            active = mask_arr[a] > 0.5
        else:
            active = np.ones(c, dtype=np.bool_)
        totals += active.astype(np.float64)
        positives += ((vec > 0.5) & active).astype(np.float64)

    out = np.full(c, 0.5, dtype=np.float64)
    eps_v = float(max(1e-8, eps))
    for i in range(c):
        if totals[i] <= 1e-6:
            out[i] = 0.5
            continue
        p = float(positives[i] / max(1e-6, totals[i]))
        out[i] = float(np.clip(p, eps_v, 1.0 - eps_v))
    return out.astype(np.float32).tolist()


def create_dataloaders(cfg: Dict, manifest_path: str) -> Dict[str, DataLoader]:
    train, val, test = load_manifest_splits(manifest_path)
    all_samples = train + val + test
    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        train, val, test = _rebuild_splits(all_samples)
        print(
            f"[create_dataloaders] split fallback activated -> "
            f"train={len(train)} val={len(val)} test={len(test)}"
        )
    all_samples = train + val + test

    batch_size = int(cfg["data"]["batch_size"])
    num_workers = int(cfg["data"].get("num_workers", 0))
    num_violations = len(cfg["data"].get("violation_classes", ["generic_incorrect"]))
    num_bins = int(cfg["data"]["num_quality_bins"])
    num_subgrades = int(cfg["model"].get("num_subgrades", 21))
    score_range = tuple(cfg["data"].get("score_range", [0.0, 1.0]))
    if bool(cfg["data"].get("remap_action_by_action_uid", True)):
        _remap_actions_by_action_uid(all_samples, cfg)

    num_actions = int(cfg["model"]["num_actions"])

    if all_samples:
        action_max = max(s.action for s in all_samples)
        if action_max >= num_actions:
            raise ValueError(
                f"Manifest action id {action_max} exceeds model.num_actions={num_actions}. "
                "Please increase config model.num_actions or remap action ids."
            )

    action_mask: List[List[float]] = []
    infer_action_mask = bool(cfg.get("data", {}).get("infer_action_violation_mask", False))
    enable_action_mask = bool(cfg.get("model", {}).get("enable_action_violation_mask", False))
    auto_pos_weight = bool(cfg.get("loss", {}).get("auto_violation_pos_weight", False))
    auto_class_prior = bool(cfg.get("loss", {}).get("auto_violation_class_prior", False))
    if infer_action_mask or enable_action_mask or auto_pos_weight:
        action_mask = _infer_action_violation_mask(
            train_samples=train,
            num_actions=num_actions,
            num_violations=num_violations,
        )
        _inject_action_violation_mask_cfg(cfg, action_mask=action_mask)

    if auto_pos_weight:
        clip_max = float(cfg.get("loss", {}).get("violation_pos_weight_max", 12.0))
        pos_weight = _infer_auto_violation_pos_weight(
            train_samples=train,
            action_mask=action_mask,
            num_violations=num_violations,
            clip_max=clip_max,
        )
        cfg.setdefault("loss", {})
        cfg["loss"]["violation_pos_weight"] = [float(x) for x in pos_weight]
        print(f"[create_dataloaders] auto violation_pos_weight={cfg['loss']['violation_pos_weight']}")

    if auto_class_prior:
        priors = _infer_violation_class_prior(
            train_samples=train,
            action_mask=action_mask,
            num_violations=num_violations,
        )
        cfg.setdefault("loss", {})
        cfg["loss"]["violation_class_prior"] = [float(x) for x in priors]
        print(f"[create_dataloaders] auto violation_class_prior={cfg['loss']['violation_class_prior']}")

    train_set = AQADataset(
        samples=train,
        sequence_length=cfg["data"]["sequence_length"],
        split="train",
        num_violations=num_violations,
        num_bins=num_bins,
        num_subgrades=num_subgrades,
        score_range=score_range,
        augment_cfg=cfg["data"].get("augment", {}),
        coord_mode=str(cfg.get("data", {}).get("coord_mode", "keep")),
        violation_classes=cfg.get("data", {}).get("violation_classes", []),
        default_fps=float(cfg.get("data", {}).get("source_fps", 30.0)),
        enable_interval_supervision=bool(cfg.get("data", {}).get("enable_interval_supervision", False)),
    )
    val_set = AQADataset(
        samples=val,
        sequence_length=cfg["data"]["sequence_length"],
        split="val",
        num_violations=num_violations,
        num_bins=num_bins,
        num_subgrades=num_subgrades,
        score_range=score_range,
        coord_mode=str(cfg.get("data", {}).get("coord_mode", "keep")),
        violation_classes=cfg.get("data", {}).get("violation_classes", []),
        default_fps=float(cfg.get("data", {}).get("source_fps", 30.0)),
        enable_interval_supervision=bool(cfg.get("data", {}).get("enable_interval_supervision", False)),
    )
    test_set = AQADataset(
        samples=test,
        sequence_length=cfg["data"]["sequence_length"],
        split="test",
        num_violations=num_violations,
        num_bins=num_bins,
        num_subgrades=num_subgrades,
        score_range=score_range,
        coord_mode=str(cfg.get("data", {}).get("coord_mode", "keep")),
        violation_classes=cfg.get("data", {}).get("violation_classes", []),
        default_fps=float(cfg.get("data", {}).get("source_fps", 30.0)),
        enable_interval_supervision=bool(cfg.get("data", {}).get("enable_interval_supervision", False)),
    )

    sampler = None
    if bool(cfg.get("data", {}).get("use_weighted_sampler", False)):
        sampler_power = float(cfg.get("data", {}).get("weighted_sampler_power", 0.5))
        sampler_max_scale = float(cfg.get("data", {}).get("weighted_sampler_max_scale", 6.0))
        sampler_weights = _build_balanced_sampler_weights(
            train_samples=train,
            action_mask=action_mask,
            num_violations=num_violations,
            power=sampler_power,
            max_scale=sampler_max_scale,
        )
        if len(sampler_weights) == len(train_set) and len(sampler_weights) > 0:
            w = torch.tensor(sampler_weights, dtype=torch.double)
            sampler = WeightedRandomSampler(weights=w, num_samples=len(w), replacement=True)
            print(
                "[create_dataloaders] weighted sampler enabled: "
                f"n={len(sampler_weights)} power={sampler_power} max_scale={sampler_max_scale} "
                f"w_min={float(np.min(sampler_weights)):.3f} w_max={float(np.max(sampler_weights)):.3f}"
            )
        else:
            print("[create_dataloaders] weighted sampler skipped: invalid weights length.")

    return {
        "train": DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            drop_last=False,
        ),
        "val": DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False),
        "test": DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False),
    }


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        out = float(value)
        if not np.isfinite(out):
            return float(default)
        return out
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
    # Drop invalid numeric targets early so downstream masks cannot accidentally
    # supervise with fallback values (e.g., NaN score -> 0 with mask=1).
    if "score" in targets:
        score_value = _to_float(targets.get("score"), default=float("nan"))
        if np.isfinite(score_value):
            targets["score"] = float(score_value)
        else:
            targets.pop("score", None)
    if "quality_bin" in targets:
        try:
            targets["quality_bin"] = int(targets.get("quality_bin"))
        except (TypeError, ValueError):
            targets.pop("quality_bin", None)
    if "subgrade_bin" in targets:
        try:
            targets["subgrade_bin"] = int(targets.get("subgrade_bin"))
        except (TypeError, ValueError):
            targets.pop("subgrade_bin", None)
    if "violations" in targets:
        violation_list = _to_violation_list(targets.get("violations"))
        if violation_list:
            targets["violations"] = violation_list
        else:
            targets.pop("violations", None)
    return targets


def _merge_target_mask(row: Dict[str, Any], targets: Dict[str, Any]) -> Dict[str, float]:
    raw = row.get("target_mask", {})
    if not isinstance(raw, dict):
        raw = {}

    has_score = "score" in targets
    has_quality = "quality_bin" in targets
    has_subgrade = "subgrade_bin" in targets
    has_violations = "violations" in targets

    score_default = 1.0 if has_score else 0.0
    quality_default = 1.0 if has_quality else score_default
    subgrade_default = 1.0 if has_subgrade else score_default
    violations_default = 1.0 if has_violations else 0.0
    rank_default = score_default

    score_mask = _to_mask(raw.get("score", raw.get("fine", score_default)), default=score_default)
    if not has_score:
        score_mask = 0.0

    quality_mask = _to_mask(raw.get("quality_bin", raw.get("coarse", quality_default)), default=quality_default)
    if not has_quality:
        quality_mask = score_mask

    subgrade_mask = _to_mask(raw.get("subgrade_bin", raw.get("subgrade", subgrade_default)), default=subgrade_default)
    if not has_subgrade:
        subgrade_mask = score_mask

    violations_mask = _to_mask(raw.get("violations", raw.get("violation", violations_default)), default=violations_default)
    if not has_violations:
        violations_mask = 0.0

    rank_mask = _to_mask(raw.get("rank", rank_default), default=rank_default)
    if not has_score:
        rank_mask = 0.0

    return {
        "score": float(score_mask),
        "quality_bin": float(quality_mask),
        "subgrade_bin": float(subgrade_mask),
        "violations": float(violations_mask),
        "rank": float(rank_mask),
    }


def _mask_value(target_mask: Dict[str, Any], key: str, aliases: Tuple[str, ...], default: float) -> float:
    if key in target_mask:
        return _to_mask(target_mask.get(key), default=default)
    for alias in aliases:
        if alias in target_mask:
            return _to_mask(target_mask.get(alias), default=default)
    return _to_mask(default, default=default)
