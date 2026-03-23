#!/usr/bin/env python3
import argparse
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
from fusionaqa.utils.metrics import binary_metrics, multilabel_metrics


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


def _load_thresholds(path: str, expected: int) -> np.ndarray:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    vals = payload.get("thresholds", [])
    if not isinstance(vals, list):
        vals = []
    out: List[float] = []
    for x in vals[:expected]:
        try:
            out.append(float(x))
        except Exception:
            out.append(0.5)
    if len(out) < expected:
        out.extend([0.5] * (expected - len(out)))
    return np.asarray(out, dtype=np.float32)


def _load_model(cfg_path: str, ckpt_path: str, device: torch.device) -> torch.nn.Module:
    cfg = load_yaml(cfg_path)
    model = FusionAQAModel(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    c = int(min(y_true.shape[1], y_pred.shape[1], len(class_names)))
    for j in range(c):
        t = (y_true[:, j] > 0).astype(np.int64)
        p = (y_pred[:, j] > 0).astype(np.int64)
        tp = float(np.sum((p == 1) & (t == 1)))
        fp = float(np.sum((p == 1) & (t == 0)))
        fn = float(np.sum((p == 0) & (t == 1)))
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-6)
        out[class_names[j]] = {
            "support_pos": float(np.sum(t)),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
    return out


def _metrics_block(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    if y_true.size == 0 or y_pred.size == 0:
        return {
            "num_samples": 0,
            "num_classes": int(len(class_names)),
            "violation_subset_acc": 0.0,
            "violation_micro_f1": 0.0,
            "violation_macro_f1": 0.0,
            "violation_precision": 0.0,
            "violation_recall": 0.0,
            "violation_f1": 0.0,
            "violation_acc": 0.0,
            "per_class": {},
        }

    ml = multilabel_metrics(y_true.astype(np.int64), y_pred.astype(np.int64))
    y_true_any = y_true.any(axis=1).astype(np.int64)
    y_pred_any = y_pred.any(axis=1).astype(np.int64)
    bi = binary_metrics(y_true_any, y_pred_any)
    return {
        "num_samples": int(ml["num_samples"]),
        "num_classes": int(ml["num_classes"]),
        "violation_subset_acc": float(ml["subset_accuracy"]),
        "violation_micro_f1": float(ml["micro_f1"]),
        "violation_macro_f1": float(ml["macro_f1"]),
        "violation_precision": float(bi["precision"]),
        "violation_recall": float(bi["recall"]),
        "violation_f1": float(bi["f1"]),
        "violation_acc": float(bi["accuracy"]),
        "per_class": _per_class_metrics(y_true, y_pred, class_names=class_names),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Merge action-split models into global 4-label evaluation.")
    parser.add_argument("--base_config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--dataset_filter", default="fitness_aqa", type=str)
    parser.add_argument("--squat_config", required=True, type=str)
    parser.add_argument("--squat_checkpoint", required=True, type=str)
    parser.add_argument("--squat_threshold_json", required=True, type=str)
    parser.add_argument("--ohp_config", required=True, type=str)
    parser.add_argument("--ohp_checkpoint", required=True, type=str)
    parser.add_argument("--ohp_threshold_json", required=True, type=str)
    parser.add_argument("--squat_action_uid", default="fitness_aqa:0", type=str)
    parser.add_argument("--ohp_action_uid", default="fitness_aqa:1", type=str)
    parser.add_argument("--output_json", required=True, type=str)
    args = parser.parse_args()

    base_cfg = load_yaml(args.base_config)
    device_name = base_cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")

    loaders = create_dataloaders(cfg=base_cfg, manifest_path=args.manifest)
    loader = loaders[args.split]
    class_names = [str(x) for x in base_cfg.get("data", {}).get("violation_classes", [])]
    if len(class_names) < 4:
        class_names = ["error_knees_inward", "error_knees_forward", "error_elbows", "error_knees"]

    squat_model = _load_model(args.squat_config, args.squat_checkpoint, device=device)
    ohp_model = _load_model(args.ohp_config, args.ohp_checkpoint, device=device)
    th_sq = _load_thresholds(args.squat_threshold_json, expected=2)
    th_ohp = _load_thresholds(args.ohp_threshold_json, expected=2)

    y_true_all: List[np.ndarray] = []
    y_pred_all: List[np.ndarray] = []
    action_group_all: List[str] = []
    unknown_action_count = 0

    for batch in tqdm(loader, ncols=100, desc="merge_eval"):
        x = batch["x"].to(device)
        action = batch["action"].to(device)
        bsz = int(x.shape[0])
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=bsz)
        action_uids = _to_action_uid_list(batch.get("action_uid"), action_ids=action, dataset_ids=dataset_ids, size=bsz)
        mask = _violation_mask(batch=batch, size=bsz, device=device).detach().cpu().numpy().reshape(-1)
        y_true = (batch["violations"].detach().cpu().numpy() > 0.5).astype(np.int64)

        probs = np.zeros((bsz, 4), dtype=np.float32)
        pred = np.zeros((bsz, 4), dtype=np.int64)

        idx_sq = [i for i, uid in enumerate(action_uids) if uid == args.squat_action_uid]
        idx_ohp = [i for i, uid in enumerate(action_uids) if uid == args.ohp_action_uid]

        if idx_sq:
            idx = torch.tensor(idx_sq, dtype=torch.long, device=device)
            x_sq = torch.index_select(x, 0, idx)
            a_sq = torch.zeros(len(idx_sq), dtype=torch.long, device=device)
            ds_sq = [dataset_ids[i] for i in idx_sq]
            out_sq = squat_model(x_sq, a_sq, dataset_ids=ds_sq)
            p_sq = torch.sigmoid(out_sq["violation_logits"]).detach().cpu().numpy().astype(np.float32)
            probs[np.asarray(idx_sq), 0] = p_sq[:, 0]
            probs[np.asarray(idx_sq), 1] = p_sq[:, 1]
            pred[np.asarray(idx_sq), 0] = (p_sq[:, 0] >= th_sq[0]).astype(np.int64)
            pred[np.asarray(idx_sq), 1] = (p_sq[:, 1] >= th_sq[1]).astype(np.int64)

        if idx_ohp:
            idx = torch.tensor(idx_ohp, dtype=torch.long, device=device)
            x_ohp = torch.index_select(x, 0, idx)
            a_ohp = torch.zeros(len(idx_ohp), dtype=torch.long, device=device)
            ds_ohp = [dataset_ids[i] for i in idx_ohp]
            out_ohp = ohp_model(x_ohp, a_ohp, dataset_ids=ds_ohp)
            p_ohp = torch.sigmoid(out_ohp["violation_logits"]).detach().cpu().numpy().astype(np.float32)
            probs[np.asarray(idx_ohp), 2] = p_ohp[:, 0]
            probs[np.asarray(idx_ohp), 3] = p_ohp[:, 1]
            pred[np.asarray(idx_ohp), 2] = (p_ohp[:, 0] >= th_ohp[0]).astype(np.int64)
            pred[np.asarray(idx_ohp), 3] = (p_ohp[:, 1] >= th_ohp[1]).astype(np.int64)

        covered = set(idx_sq) | set(idx_ohp)
        unknown_action_count += int(bsz - len(covered))

        for i in range(bsz):
            if float(mask[i]) <= 0.5:
                continue
            ds = str(dataset_ids[i]).strip().lower()
            if args.dataset_filter and ds != args.dataset_filter:
                continue
            y_true_all.append(y_true[i, :4].astype(np.int64))
            y_pred_all.append(pred[i, :4].astype(np.int64))
            action_group_all.append(action_uids[i])

    if not y_true_all:
        raise RuntimeError("No valid samples collected for merged evaluation.")

    y_true_arr = np.stack(y_true_all, axis=0)
    y_pred_arr = np.stack(y_pred_all, axis=0)

    overall = _metrics_block(y_true_arr, y_pred_arr, class_names=class_names[:4])
    by_action: Dict[str, Dict[str, Any]] = {}
    for uid in sorted(set(action_group_all)):
        idx = np.asarray([i for i, g in enumerate(action_group_all) if g == uid], dtype=np.int64)
        by_action[uid] = _metrics_block(y_true_arr[idx], y_pred_arr[idx], class_names=class_names[:4])

    payload = {
        "base_config": str(Path(args.base_config).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "split": args.split,
        "dataset_filter": args.dataset_filter,
        "device": str(device),
        "routes": {
            "squat_action_uid": args.squat_action_uid,
            "ohp_action_uid": args.ohp_action_uid,
            "squat_thresholds": [float(x) for x in th_sq.tolist()],
            "ohp_thresholds": [float(x) for x in th_ohp.tolist()],
        },
        "num_samples": int(y_true_arr.shape[0]),
        "unknown_action_count": int(unknown_action_count),
        "overall": overall,
        "by_action": by_action,
    }
    save_json(args.output_json, payload)
    print(f"Saved merged report: {args.output_json}")
    print(
        "overall detect: "
        f"acc={overall['violation_acc']:.4f} f1={overall['violation_f1']:.4f} "
        f"macro={overall['violation_macro_f1']:.4f} micro={overall['violation_micro_f1']:.4f} "
        f"subset={overall['violation_subset_acc']:.4f}"
    )


if __name__ == "__main__":
    main()

