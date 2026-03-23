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
        if len(vals) >= size:
            return vals[:size]
        return vals + [vals[-1] if vals else "unknown"] * max(0, size - len(vals))
    if isinstance(raw, str):
        return [raw] * size
    return ["unknown"] * size


def _violation_mask(batch: Dict[str, Any], size: int, device: torch.device) -> torch.Tensor:
    target_mask = batch.get("target_mask")
    if target_mask is None:
        return torch.ones(size, device=device, dtype=torch.float32)
    if not isinstance(target_mask, dict):
        return torch.ones(size, device=device, dtype=torch.float32)
    value = target_mask.get("violations", target_mask.get("violation"))
    if value is None:
        return torch.ones(size, device=device, dtype=torch.float32)
    return value.float().to(device).view(-1)[:size]


@torch.no_grad()
def collect_multilabel(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    model2: torch.nn.Module = None,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    if model2 is not None:
        model2.eval()
    ys_true: List[np.ndarray] = []
    ys_prob: List[np.ndarray] = []
    for batch in tqdm(loader, ncols=100, desc="collect"):
        x = batch["x"].to(device)
        action = batch["action"].to(device)
        violations = batch["violations"].to(device)
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=int(x.shape[0]))
        mask = _violation_mask(batch=batch, size=int(x.shape[0]), device=device)

        out = model(x, action, dataset_ids=dataset_ids)
        probs = torch.sigmoid(out["violation_logits"])
        if model2 is not None:
            out2 = model2(x, action, dataset_ids=dataset_ids)
            probs2 = torch.sigmoid(out2["violation_logits"])
            a = float(alpha)
            probs = a * probs + (1.0 - a) * probs2
        valid = mask > 0.5
        if int(valid.sum().item()) <= 0:
            continue
        ys_true.append((violations[valid] > 0.5).detach().cpu().numpy().astype(np.int64))
        ys_prob.append(probs[valid].detach().cpu().numpy().astype(np.float32))

    if not ys_true:
        return np.zeros((0, 1), dtype=np.int64), np.zeros((0, 1), dtype=np.float32)
    y_true = np.concatenate(ys_true, axis=0)
    y_prob = np.concatenate(ys_prob, axis=0)
    c = int(min(y_true.shape[1], y_prob.shape[1]))
    return y_true[:, :c], y_prob[:, :c]


def tune_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray,
) -> Dict[str, Any]:
    c = int(min(y_true.shape[1], y_prob.shape[1])) if y_true.ndim == 2 and y_prob.ndim == 2 else 0
    if c <= 0:
        return {"thresholds": [], "per_class": []}
    thresholds = []
    per_class = []
    for j in range(c):
        t = y_true[:, j].astype(np.int64)
        p = y_prob[:, j].astype(np.float32)
        if int(np.sum(t)) <= 0:
            thresholds.append(0.5)
            per_class.append(
                {
                    "class_index": j,
                    "best_threshold": 0.5,
                    "best_f1": 0.0,
                    "support_pos": int(np.sum(t)),
                    "note": "no_positive_support_in_val",
                }
            )
            continue

        best_thr = 0.5
        best_f1 = -1.0
        for thr in grid:
            pred = (p >= float(thr)).astype(np.int64)
            m = binary_metrics(t, pred)
            f1 = float(m["f1"])
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)

        thresholds.append(best_thr)
        per_class.append(
            {
                "class_index": j,
                "best_threshold": best_thr,
                "best_f1": best_f1,
                "support_pos": int(np.sum(t)),
            }
        )
    return {"thresholds": thresholds, "per_class": per_class}


def evaluate_with_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: List[float],
) -> Dict[str, float]:
    if y_true.ndim != 2 or y_prob.ndim != 2:
        return {
            "violation_macro_f1": 0.0,
            "violation_micro_f1": 0.0,
            "violation_subset_acc": 0.0,
            "violation_f1": 0.0,
            "violation_precision": 0.0,
            "violation_recall": 0.0,
            "violation_acc": 0.0,
            "num_samples": 0,
            "num_classes": 0,
        }
    c = int(min(y_true.shape[1], y_prob.shape[1], len(thresholds)))
    if c <= 0:
        return {
            "violation_macro_f1": 0.0,
            "violation_micro_f1": 0.0,
            "violation_subset_acc": 0.0,
            "violation_f1": 0.0,
            "violation_precision": 0.0,
            "violation_recall": 0.0,
            "violation_acc": 0.0,
            "num_samples": 0,
            "num_classes": 0,
        }
    y_true_c = y_true[:, :c].astype(np.int64)
    y_prob_c = y_prob[:, :c].astype(np.float32)
    th = np.asarray(thresholds[:c], dtype=np.float32).reshape(1, c)
    y_pred_c = (y_prob_c >= th).astype(np.int64)

    ml = multilabel_metrics(y_true_c, y_pred_c)
    y_true_any = y_true_c.any(axis=1).astype(np.int64)
    y_pred_any = y_pred_c.any(axis=1).astype(np.int64)
    bi = binary_metrics(y_true_any, y_pred_any)

    return {
        "violation_macro_f1": float(ml["macro_f1"]),
        "violation_micro_f1": float(ml["micro_f1"]),
        "violation_subset_acc": float(ml["subset_accuracy"]),
        "violation_f1": float(bi["f1"]),
        "violation_precision": float(bi["precision"]),
        "violation_recall": float(bi["recall"]),
        "violation_acc": float(bi["accuracy"]),
        "num_samples": int(ml["num_samples"]),
        "num_classes": int(ml["num_classes"]),
    }


def tune_thresholds_by_objective(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray,
    objective: str,
    max_rounds: int = 4,
) -> Dict[str, Any]:
    c = int(min(y_true.shape[1], y_prob.shape[1])) if y_true.ndim == 2 and y_prob.ndim == 2 else 0
    if c <= 0:
        return {"thresholds": [], "per_class": [], "objective": objective, "objective_val_score": 0.0}

    base = tune_thresholds(y_true=y_true, y_prob=y_prob, grid=grid)
    thresholds = [float(x) for x in base["thresholds"][:c]]
    best_metrics = evaluate_with_thresholds(y_true=y_true, y_prob=y_prob, thresholds=thresholds)
    best_score = float(best_metrics.get(objective, 0.0))

    for _ in range(int(max_rounds)):
        changed = False
        for j in range(c):
            local_best_score = best_score
            local_best_thr = thresholds[j]
            local_best_metrics = best_metrics
            for thr in grid:
                cand = list(thresholds)
                cand[j] = float(thr)
                m = evaluate_with_thresholds(y_true=y_true, y_prob=y_prob, thresholds=cand)
                s = float(m.get(objective, 0.0))
                if s > local_best_score + 1e-12:
                    local_best_score = s
                    local_best_thr = float(thr)
                    local_best_metrics = m
            if abs(local_best_thr - thresholds[j]) > 1e-12:
                thresholds[j] = local_best_thr
                best_score = local_best_score
                best_metrics = local_best_metrics
                changed = True
        if not changed:
            break

    per_class = []
    for j in range(c):
        t = y_true[:, j].astype(np.int64)
        p = y_prob[:, j].astype(np.float32)
        pred = (p >= float(thresholds[j])).astype(np.int64)
        m = binary_metrics(t, pred)
        per_class.append(
            {
                "class_index": j,
                "best_threshold": float(thresholds[j]),
                "best_f1": float(m["f1"]),
                "support_pos": int(np.sum(t)),
            }
        )

    return {
        "thresholds": thresholds,
        "per_class": per_class,
        "objective": objective,
        "objective_val_score": float(best_score),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune per-class violation thresholds on val and evaluate on test.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--config2", default="", type=str, help="Optional second model config for probability blending.")
    parser.add_argument("--checkpoint2", default="", type=str, help="Optional second model checkpoint for probability blending.")
    parser.add_argument(
        "--blend_alpha",
        default=0.5,
        type=float,
        help="Blend ratio for model1 probability when model2 is provided: prob = alpha*prob1 + (1-alpha)*prob2.",
    )
    parser.add_argument("--output_json", required=True, type=str)
    parser.add_argument("--grid_start", default=0.05, type=float)
    parser.add_argument("--grid_end", default=0.95, type=float)
    parser.add_argument("--grid_step", default=0.05, type=float)
    parser.add_argument(
        "--objective",
        default="per_class_f1",
        choices=[
            "per_class_f1",
            "violation_acc",
            "violation_f1",
            "violation_macro_f1",
            "violation_micro_f1",
            "violation_subset_acc",
        ],
        help="Threshold tuning objective on val.",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device_name = cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")

    loaders = create_dataloaders(cfg=cfg, manifest_path=args.manifest)
    model = FusionAQAModel(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model2 = None
    config2_path = str(args.config2).strip()
    checkpoint2_path = str(args.checkpoint2).strip()
    use_blend = bool(config2_path and checkpoint2_path)
    if use_blend:
        cfg2 = load_yaml(config2_path)
        model2 = FusionAQAModel(cfg2).to(device)
        ckpt2 = torch.load(checkpoint2_path, map_location=device)
        model2.load_state_dict(ckpt2["model"])

    y_true_val, y_prob_val = collect_multilabel(
        model=model,
        loader=loaders["val"],
        device=device,
        model2=model2,
        alpha=float(args.blend_alpha),
    )
    y_true_test, y_prob_test = collect_multilabel(
        model=model,
        loader=loaders["test"],
        device=device,
        model2=model2,
        alpha=float(args.blend_alpha),
    )

    grid = np.arange(float(args.grid_start), float(args.grid_end) + 1e-8, float(args.grid_step), dtype=np.float32)
    if args.objective == "per_class_f1":
        tuned = tune_thresholds(y_true=y_true_val, y_prob=y_prob_val, grid=grid)
        tuned["objective"] = "per_class_f1"
        tuned["objective_val_score"] = float("nan")
    else:
        tuned = tune_thresholds_by_objective(
            y_true=y_true_val,
            y_prob=y_prob_val,
            grid=grid,
            objective=str(args.objective),
        )
    thresholds = tuned["thresholds"]

    val_default = evaluate_with_thresholds(y_true_val, y_prob_val, [0.5] * len(thresholds))
    test_default = evaluate_with_thresholds(y_true_test, y_prob_test, [0.5] * len(thresholds))
    val_tuned = evaluate_with_thresholds(y_true_val, y_prob_val, thresholds)
    test_tuned = evaluate_with_thresholds(y_true_test, y_prob_test, thresholds)

    payload = {
        "config": str(Path(args.config).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "blend": {
            "enabled": bool(use_blend),
            "alpha": float(args.blend_alpha),
            "config2": str(Path(config2_path).resolve()) if use_blend else "",
            "checkpoint2": str(Path(checkpoint2_path).resolve()) if use_blend else "",
        },
        "device": str(device),
        "grid": [float(x) for x in grid.tolist()],
        "objective": tuned.get("objective", args.objective),
        "objective_val_score": tuned.get("objective_val_score", float("nan")),
        "thresholds": [float(x) for x in thresholds],
        "per_class": tuned["per_class"],
        "metrics": {
            "val_default": val_default,
            "val_tuned": val_tuned,
            "test_default": test_default,
            "test_tuned": test_tuned,
        },
    }
    save_json(args.output_json, payload)
    print(f"Saved threshold report: {args.output_json}")
    print(
        "objective:",
        f"{payload.get('objective')}",
        f"val_score={payload.get('objective_val_score')}",
    )
    print(
        "test tuned:",
        f"macro={payload['metrics']['test_tuned']['violation_macro_f1']:.4f}",
        f"micro={payload['metrics']['test_tuned']['violation_micro_f1']:.4f}",
        f"subset={payload['metrics']['test_tuned']['violation_subset_acc']:.4f}",
        f"f1={payload['metrics']['test_tuned']['violation_f1']:.4f}",
    )


if __name__ == "__main__":
    main()
