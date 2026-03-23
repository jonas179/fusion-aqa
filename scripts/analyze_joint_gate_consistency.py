#!/usr/bin/env python3
import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.datasets import create_dataloaders
from fusionaqa.modeling.model import FusionAQAModel
from fusionaqa.utils.io import load_yaml, save_json


JOINT_NAMES_22 = [
    "nose",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "left_index",
    "left_thumb",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "right_index",
    "right_thumb",
    "left_hip",
    "left_knee",
    "left_ankle",
    "left_heel",
    "left_foot_index",
    "right_hip",
    "right_knee",
    "right_ankle",
    "right_heel",
    "right_foot_index",
    "right_ear",
]


def _to_dataset_list(raw: Any, size: int) -> List[str]:
    if isinstance(raw, (list, tuple)):
        vals = [str(x) for x in raw]
        if len(vals) < size:
            vals.extend(["unknown"] * (size - len(vals)))
        return vals[:size]
    if isinstance(raw, str):
        return [raw] * size
    return ["unknown"] * size


def _to_action_uid_list(raw: Any, action_ids: torch.Tensor, dataset_ids: List[str], size: int) -> List[str]:
    if isinstance(raw, (list, tuple)):
        vals = [str(x) for x in raw]
        if len(vals) < size:
            vals.extend([""] * (size - len(vals)))
    else:
        vals = [""] * size
    aid = action_ids.detach().cpu().view(-1).tolist()
    out: List[str] = []
    for i in range(size):
        uid = vals[i].strip()
        if uid:
            out.append(uid)
        else:
            ds = dataset_ids[i] if i < len(dataset_ids) else "unknown"
            a = int(aid[i]) if i < len(aid) else -1
            out.append(f"{ds}:{a}")
    return out


def _violation_mask(batch: Dict[str, Any], size: int, device: torch.device) -> torch.Tensor:
    target_mask = batch.get("target_mask")
    if not isinstance(target_mask, dict):
        return torch.ones(size, device=device, dtype=torch.float32)
    value = target_mask.get("violations", target_mask.get("violation"))
    if value is None:
        return torch.ones(size, device=device, dtype=torch.float32)
    return value.float().to(device).view(-1)[:size]


def _joint_features(seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # seq: [T,J,3]
    if seq.ndim != 3:
        return np.zeros((1,), dtype=np.float32), np.zeros((1,), dtype=np.float32)
    disp = seq.max(axis=0) - seq.min(axis=0)  # [J,3]
    rom = np.linalg.norm(disp, axis=-1).astype(np.float32)  # [J]
    vel = np.diff(seq, axis=0, prepend=seq[:1])  # [T,J,3]
    speed = np.linalg.norm(vel, axis=-1).mean(axis=0).astype(np.float32)  # [J]
    return rom, speed


def _topk_indices(x: np.ndarray, k: int) -> List[int]:
    if x.size <= 0:
        return []
    k = int(max(1, min(k, x.size)))
    idx = np.argpartition(-x, kth=k - 1)[:k]
    idx = idx[np.argsort(-x[idx])]
    return [int(i) for i in idx.tolist()]


def _set_metrics(a: List[int], b: List[int]) -> Dict[str, float]:
    sa, sb = set(a), set(b)
    inter = len(sa.intersection(sb))
    union = len(sa.union(sb))
    k = max(1, len(a))
    return {
        "intersect": float(inter),
        "jaccard": float(inter / max(1, union)),
        "precision_at_k": float(inter / k),
        "hit": float(1.0 if inter > 0 else 0.0),
    }


def _agg(items: List[Dict[str, float]]) -> Dict[str, float]:
    if not items:
        return {"num_samples": 0, "jaccard_mean": 0.0, "precision_at_k_mean": 0.0, "hit_rate": 0.0}
    return {
        "num_samples": int(len(items)),
        "jaccard_mean": float(np.mean([x["jaccard"] for x in items])),
        "precision_at_k_mean": float(np.mean([x["precision_at_k"] for x in items])),
        "hit_rate": float(np.mean([x["hit"] for x in items])),
    }


def build_normal_stats(
    loader: torch.utils.data.DataLoader,
    dataset_filter: str,
) -> Dict[str, Dict[str, np.ndarray]]:
    by_action_rom: Dict[str, List[np.ndarray]] = {}
    by_action_speed: Dict[str, List[np.ndarray]] = {}

    for batch in tqdm(loader, ncols=100, desc="build_normals"):
        x = batch["x"]  # CPU tensor [B,T,J,C]
        action = batch["action"]
        violations = batch["violations"]
        bsz = int(x.shape[0])
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=bsz)
        action_uids = _to_action_uid_list(batch.get("action_uid"), action_ids=action, dataset_ids=dataset_ids, size=bsz)
        mask = _violation_mask(batch=batch, size=bsz, device=x.device)

        for i in range(bsz):
            if float(mask[i].item()) <= 0.5:
                continue
            ds = str(dataset_ids[i]).strip().lower()
            if dataset_filter and ds != dataset_filter:
                continue
            true_multi = (violations[i].detach().cpu().numpy() > 0.5).astype(np.int64)
            if int(true_multi.sum()) > 0:
                continue  # only correct samples as normal reference
            seq = x[i].detach().cpu().numpy().astype(np.float32)
            rom, speed = _joint_features(seq)
            uid = action_uids[i]
            by_action_rom.setdefault(uid, []).append(rom)
            by_action_speed.setdefault(uid, []).append(speed)

    stats: Dict[str, Dict[str, np.ndarray]] = {}
    for uid in sorted(by_action_rom.keys()):
        rom_arr = np.stack(by_action_rom[uid], axis=0)
        spd_arr = np.stack(by_action_speed[uid], axis=0)
        stats[uid] = {
            "rom_mean": rom_arr.mean(axis=0).astype(np.float32),
            "rom_std": np.clip(rom_arr.std(axis=0), 1e-4, None).astype(np.float32),
            "speed_mean": spd_arr.mean(axis=0).astype(np.float32),
            "speed_std": np.clip(spd_arr.std(axis=0), 1e-4, None).astype(np.float32),
            "num_normals": np.array([rom_arr.shape[0]], dtype=np.int64),
        }
    return stats


@torch.no_grad()
def analyze(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    stats: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
    dataset_filter: str,
    topk: int,
    max_records: int,
) -> Dict[str, Any]:
    per_action: Dict[str, List[Dict[str, float]]] = {}
    all_scores: List[Dict[str, float]] = []
    records: List[Dict[str, Any]] = []

    for batch in tqdm(loader, ncols=100, desc="analyze_consistency"):
        x = batch["x"].to(device)
        action = batch["action"].to(device)
        bsz = int(x.shape[0])
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=bsz)
        action_uids = _to_action_uid_list(batch.get("action_uid"), action_ids=action, dataset_ids=dataset_ids, size=bsz)
        mask = _violation_mask(batch=batch, size=bsz, device=device)
        sid_batch = batch.get("sample_id")

        out = model(x, action, dataset_ids=dataset_ids)
        joint_gate = out.get("joint_gate")
        if not isinstance(joint_gate, torch.Tensor):
            raise RuntimeError("Model output does not contain joint_gate. Set model.joint_attention_mode to static/dynamic.")
        gate_np = joint_gate.detach().cpu().numpy().astype(np.float32)
        seq_np = x.detach().cpu().numpy().astype(np.float32)

        for i in range(bsz):
            if float(mask[i].item()) <= 0.5:
                continue
            ds = str(dataset_ids[i]).strip().lower()
            if dataset_filter and ds != dataset_filter:
                continue
            uid = action_uids[i]
            if uid not in stats:
                continue

            rom, speed = _joint_features(seq_np[i])
            st = stats[uid]
            z_rom = np.abs((rom - st["rom_mean"]) / st["rom_std"])
            z_speed = np.abs((speed - st["speed_mean"]) / st["speed_std"])
            evidence_score = z_rom + z_speed

            gate_topk = _topk_indices(gate_np[i], k=topk)
            evidence_topk = _topk_indices(evidence_score, k=topk)
            sm = _set_metrics(gate_topk, evidence_topk)
            per_action.setdefault(uid, []).append(sm)
            all_scores.append(sm)

            if len(records) < max_records:
                sid = str(sid_batch[i]) if isinstance(sid_batch, (list, tuple)) and i < len(sid_batch) else f"sample_{len(records)}"
                records.append(
                    {
                        "sample_id": sid,
                        "action_uid": uid,
                        "gate_topk": gate_topk,
                        "gate_topk_names": [JOINT_NAMES_22[j] if 0 <= j < len(JOINT_NAMES_22) else str(j) for j in gate_topk],
                        "evidence_topk": evidence_topk,
                        "evidence_topk_names": [JOINT_NAMES_22[j] if 0 <= j < len(JOINT_NAMES_22) else str(j) for j in evidence_topk],
                        "jaccard": sm["jaccard"],
                        "precision_at_k": sm["precision_at_k"],
                        "hit": sm["hit"],
                    }
                )

    by_action = {k: _agg(v) for k, v in sorted(per_action.items())}
    return {
        "overall": _agg(all_scores),
        "by_action": by_action,
        "records_preview": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze consistency between joint gate top-k and kinematic evidence top-k.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], type=str)
    parser.add_argument("--dataset_filter", default="fitness_aqa", type=str)
    parser.add_argument("--topk", default=5, type=int)
    parser.add_argument("--max_records", default=200, type=int)
    parser.add_argument("--output_json", required=True, type=str)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    cfg_no_aug = copy.deepcopy(cfg)
    if isinstance(cfg_no_aug.get("data"), dict):
        cfg_no_aug["data"]["augment"] = {}

    device_name = cfg_no_aug.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")

    loaders = create_dataloaders(cfg=cfg_no_aug, manifest_path=args.manifest)
    model = FusionAQAModel(cfg_no_aug).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    dataset_filter = str(args.dataset_filter).strip().lower()
    stats = build_normal_stats(loader=loaders["train"], dataset_filter=dataset_filter)
    result = analyze(
        model=model,
        loader=loaders[args.split],
        stats=stats,
        device=device,
        dataset_filter=dataset_filter,
        topk=int(args.topk),
        max_records=int(args.max_records),
    )

    payload = {
        "config": str(Path(args.config).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "split": args.split,
        "dataset_filter": dataset_filter,
        "topk": int(args.topk),
        "num_actions_with_normals": int(len(stats)),
        "normal_stats_counts": {k: int(v["num_normals"][0]) for k, v in stats.items()},
        "consistency": result,
    }
    save_json(args.output_json, payload)
    print(f"Saved consistency report: {args.output_json}")
    ov = payload["consistency"]["overall"]
    print(
        "overall:",
        f"n={ov['num_samples']}",
        f"jaccard={ov['jaccard_mean']:.4f}",
        f"p@k={ov['precision_at_k_mean']:.4f}",
        f"hit={ov['hit_rate']:.4f}",
    )


if __name__ == "__main__":
    main()

