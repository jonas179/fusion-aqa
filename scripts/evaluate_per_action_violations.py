#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict[str, Dict[str, float]]:
    if y_true.ndim != 2 or y_pred.ndim != 2:
        return {}
    c = int(min(y_true.shape[1], y_pred.shape[1], len(class_names)))
    out: Dict[str, Dict[str, float]] = {}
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


def _eval_multilabel(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    if y_true.ndim != 2 or y_prob.ndim != 2:
        return {
            "num_samples": 0,
            "num_classes": 0,
            "violation_subset_acc": 0.0,
            "violation_micro_f1": 0.0,
            "violation_macro_f1": 0.0,
            "violation_precision": 0.0,
            "violation_recall": 0.0,
            "violation_f1": 0.0,
            "violation_acc": 0.0,
            "per_class": {},
        }

    c = int(min(y_true.shape[1], y_prob.shape[1], thresholds.shape[0]))
    if c <= 0:
        return {
            "num_samples": int(y_true.shape[0]),
            "num_classes": 0,
            "violation_subset_acc": 0.0,
            "violation_micro_f1": 0.0,
            "violation_macro_f1": 0.0,
            "violation_precision": 0.0,
            "violation_recall": 0.0,
            "violation_f1": 0.0,
            "violation_acc": 0.0,
            "per_class": {},
        }

    y_true_c = y_true[:, :c].astype(np.int64)
    y_prob_c = y_prob[:, :c].astype(np.float32)
    y_pred_c = (y_prob_c >= thresholds[:c].reshape(1, c)).astype(np.int64)

    ml = multilabel_metrics(y_true_c, y_pred_c)
    any_true = y_true_c.any(axis=1).astype(np.int64)
    any_pred = y_pred_c.any(axis=1).astype(np.int64)
    bi = binary_metrics(any_true, any_pred)
    per_class = _per_class_metrics(y_true_c, y_pred_c, class_names=class_names[:c])
    if per_class:
        macro_all = float(np.mean([v["f1"] for v in per_class.values()]))
    else:
        macro_all = 0.0
    return {
        "num_samples": int(ml["num_samples"]),
        "num_classes": int(ml["num_classes"]),
        "violation_subset_acc": float(ml["subset_accuracy"]),
        "violation_micro_f1": float(ml["micro_f1"]),
        "violation_macro_f1": float(ml["macro_f1"]),
        "violation_macro_f1_all_classes": macro_all,
        "violation_precision": float(bi["precision"]),
        "violation_recall": float(bi["recall"]),
        "violation_f1": float(bi["f1"]),
        "violation_acc": float(bi["accuracy"]),
        "per_class": per_class,
    }


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    dataset_filter: str,
    action_valid_map: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    ys_true: List[np.ndarray] = []
    ys_prob: List[np.ndarray] = []
    groups: List[str] = []
    sample_ids: List[str] = []

    for batch in tqdm(loader, ncols=100, desc="collect"):
        x = batch["x"].to(device)
        action = batch["action"].to(device)
        bsz = int(x.shape[0])
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=bsz)
        action_uids = _to_action_uid_list(batch.get("action_uid"), action_ids=action, dataset_ids=dataset_ids, size=bsz)
        mask = _violation_mask(batch=batch, size=bsz, device=device)
        out = model(x, action, dataset_ids=dataset_ids)
        probs = torch.sigmoid(out["violation_logits"]).detach().cpu().numpy().astype(np.float32)
        true_multi = (batch["violations"].detach().cpu().numpy() > 0.5).astype(np.int64)
        sid_batch = batch.get("sample_id")

        for i in range(bsz):
            if float(mask[i].item()) <= 0.5:
                continue
            ds = str(dataset_ids[i]).strip().lower()
            if dataset_filter and ds != dataset_filter:
                continue
            prob_i = probs[i]
            if action_valid_map is not None:
                valid = action_valid_map.get(action_uids[i])
                if valid is not None and valid.ndim == 1 and valid.size > 0:
                    prob_i = prob_i.copy()
                    m = int(min(valid.size, prob_i.shape[0]))
                    invalid = ~valid[:m]
                    prob_i[:m][invalid] = 0.0

            ys_true.append(true_multi[i])
            ys_prob.append(prob_i)
            groups.append(action_uids[i])
            if isinstance(sid_batch, (list, tuple)) and i < len(sid_batch):
                sample_ids.append(str(sid_batch[i]))
            else:
                sample_ids.append(f"sample_{len(sample_ids)}")

    if not ys_true:
        return np.zeros((0, 1), dtype=np.int64), np.zeros((0, 1), dtype=np.float32), groups, sample_ids
    y_true = np.stack(ys_true, axis=0)
    y_prob = np.stack(ys_prob, axis=0)
    c = int(min(y_true.shape[1], y_prob.shape[1]))
    return y_true[:, :c], y_prob[:, :c], groups, sample_ids


@torch.no_grad()
def build_action_valid_map(
    loader: torch.utils.data.DataLoader,
    dataset_filter: str,
) -> Dict[str, np.ndarray]:
    """Build per-action valid violation classes from positive labels in train split."""
    supports: Dict[str, np.ndarray] = {}
    for batch in tqdm(loader, ncols=100, desc="build_action_mask"):
        action = batch["action"]
        bsz = int(action.shape[0])
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=bsz)
        action_uids = _to_action_uid_list(batch.get("action_uid"), action_ids=action, dataset_ids=dataset_ids, size=bsz)
        mask = _violation_mask(batch=batch, size=bsz, device=torch.device("cpu")).detach().cpu().numpy().reshape(-1)
        true_multi = (batch["violations"].detach().cpu().numpy() > 0.5).astype(np.int64)

        for i in range(bsz):
            if float(mask[i]) <= 0.5:
                continue
            ds = str(dataset_ids[i]).strip().lower()
            if dataset_filter and ds != dataset_filter:
                continue
            key = str(action_uids[i])
            yi = true_multi[i]
            if key not in supports:
                supports[key] = yi.astype(np.int64, copy=True)
            else:
                m = int(min(supports[key].shape[0], yi.shape[0]))
                supports[key][:m] += yi[:m]

    out: Dict[str, np.ndarray] = {}
    for key, sup in supports.items():
        out[key] = (sup > 0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate per-action multi-label metrics for violation detection.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], type=str)
    parser.add_argument("--threshold_json", default="", type=str, help="Optional threshold tune report JSON")
    parser.add_argument("--dataset_filter", default="fitness_aqa", type=str)
    parser.add_argument(
        "--action_mask_mode",
        default="none",
        choices=["none", "train_gt"],
        type=str,
        help="Mask impossible violation classes by action (inferred from train positives).",
    )
    parser.add_argument("--output_json", required=True, type=str)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    violation_classes = list(cfg.get("data", {}).get("violation_classes", []))
    if not violation_classes:
        violation_classes = ["class_0"]

    device_name = cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")

    loaders = create_dataloaders(cfg=cfg, manifest_path=args.manifest)
    model = FusionAQAModel(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    dataset_filter = str(args.dataset_filter).strip().lower()
    action_valid_map: Optional[Dict[str, np.ndarray]] = None
    if args.action_mask_mode == "train_gt":
        action_valid_map = build_action_valid_map(loader=loaders["train"], dataset_filter=dataset_filter)
        print(f"Built action mask from train: actions={len(action_valid_map)}")

    y_true, y_prob, groups, sample_ids = collect_predictions(
        model=model,
        loader=loaders[args.split],
        device=device,
        dataset_filter=dataset_filter,
        action_valid_map=action_valid_map,
    )

    c = int(min(y_true.shape[1], y_prob.shape[1], len(violation_classes))) if y_true.ndim == 2 else 0
    default_thr = np.full((c,), 0.5, dtype=np.float32)
    tuned_thr = default_thr.copy()
    threshold_source = "default_0.5"
    if args.threshold_json:
        payload = json.loads(Path(args.threshold_json).read_text(encoding="utf-8"))
        cand = payload.get("thresholds", [])
        if isinstance(cand, list) and len(cand) >= c and c > 0:
            tuned_thr = np.asarray([float(x) for x in cand[:c]], dtype=np.float32)
            threshold_source = str(Path(args.threshold_json).resolve())

    overall = {
        "stable": _eval_multilabel(y_true=y_true, y_prob=y_prob, thresholds=default_thr, class_names=violation_classes),
        "detect": _eval_multilabel(y_true=y_true, y_prob=y_prob, thresholds=tuned_thr, class_names=violation_classes),
    }

    by_action: Dict[str, Dict[str, Any]] = {}
    if groups and y_true.ndim == 2:
        group_to_idx: Dict[str, List[int]] = {}
        for i, g in enumerate(groups):
            group_to_idx.setdefault(str(g), []).append(i)
        for g, idxs in sorted(group_to_idx.items()):
            idx = np.asarray(idxs, dtype=np.int64)
            yt = y_true[idx]
            yp = y_prob[idx]
            by_action[g] = {
                "num_samples": int(len(idxs)),
                "stable": _eval_multilabel(y_true=yt, y_prob=yp, thresholds=default_thr, class_names=violation_classes),
                "detect": _eval_multilabel(y_true=yt, y_prob=yp, thresholds=tuned_thr, class_names=violation_classes),
            }

    out = {
        "config": str(Path(args.config).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "split": args.split,
        "dataset_filter": dataset_filter,
        "action_mask": {
            "mode": args.action_mask_mode,
            "num_actions": int(len(action_valid_map)) if action_valid_map is not None else 0,
            "valid_counts": {k: int(v.sum()) for k, v in (action_valid_map or {}).items()},
        },
        "num_samples": int(y_true.shape[0]) if y_true.ndim == 2 else 0,
        "num_classes": int(c),
        "violation_classes": violation_classes[:c],
        "thresholds": {
            "stable": default_thr.tolist(),
            "detect": tuned_thr.tolist(),
            "detect_source": threshold_source,
        },
        "overall": overall,
        "by_action": by_action,
    }
    save_json(args.output_json, out)
    print(f"Saved per-action report: {args.output_json}")
    print(
        "overall detect:",
        f"macro={overall['detect']['violation_macro_f1']:.4f}",
        f"micro={overall['detect']['violation_micro_f1']:.4f}",
        f"f1={overall['detect']['violation_f1']:.4f}",
    )


if __name__ == "__main__":
    main()
