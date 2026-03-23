import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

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
from fusionaqa.utils.metrics import binary_metrics, multiclass_metrics, multilabel_metrics, regression_metrics
from fusionaqa.utils.seed import seed_everything


def _score_stats(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if y_true.size == 0 or y_pred.size == 0:
        return {
            "score_true_mean": 0.0,
            "score_true_std": 0.0,
            "score_true_min": 0.0,
            "score_true_max": 0.0,
            "score_pred_mean": 0.0,
            "score_pred_std": 0.0,
            "score_pred_min": 0.0,
            "score_pred_max": 0.0,
            "score_pred_std_ratio": 0.0,
        }
    true_std = float(np.std(y_true))
    pred_std = float(np.std(y_pred))
    return {
        "score_true_mean": float(np.mean(y_true)),
        "score_true_std": true_std,
        "score_true_min": float(np.min(y_true)),
        "score_true_max": float(np.max(y_true)),
        "score_pred_mean": float(np.mean(y_pred)),
        "score_pred_std": pred_std,
        "score_pred_min": float(np.min(y_pred)),
        "score_pred_max": float(np.max(y_pred)),
        "score_pred_std_ratio": float(pred_std / max(1e-8, true_std)),
    }


def _collect_intermediate_stats(outputs: Dict[str, torch.Tensor]) -> Dict[str, float]:
    stats: Dict[str, float] = {}
    phase_logits = outputs.get("phase_logits")
    if isinstance(phase_logits, torch.Tensor) and phase_logits.ndim >= 2 and phase_logits.numel() > 0:
        probs = torch.softmax(phase_logits, dim=-1)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
        stats["phase_entropy"] = float(entropy.mean().item())

    factor_scores = outputs.get("factor_scores")
    if isinstance(factor_scores, torch.Tensor) and factor_scores.ndim >= 2 and factor_scores.numel() > 0:
        l2_norm = torch.linalg.vector_norm(factor_scores, ord=2, dim=-1)
        stats["factor_l2_mean"] = float(l2_norm.mean().item())

    dataset_delta = outputs.get("dataset_score_delta")
    if isinstance(dataset_delta, torch.Tensor) and dataset_delta.numel() > 0:
        delta = dataset_delta.view(dataset_delta.shape[0], -1)
        stats["dataset_delta_mean"] = float(delta.mean().item())
        stats["dataset_delta_abs_mean"] = float(delta.abs().mean().item())
    align_distance = outputs.get("align_distance")
    if isinstance(align_distance, torch.Tensor) and align_distance.numel() > 0:
        stats["align_distance_mean"] = float(align_distance.float().mean().item())
    align_distance_neg = outputs.get("align_distance_neg")
    if isinstance(align_distance_neg, torch.Tensor) and align_distance_neg.numel() > 0:
        stats["align_distance_neg_mean"] = float(align_distance_neg.float().mean().item())
    align_gate = outputs.get("align_gate")
    if isinstance(align_gate, torch.Tensor) and align_gate.numel() > 0:
        g = align_gate.float()
        stats["align_gate_mean"] = float(g.mean().item())
        stats["align_gate_std"] = float(g.std(unbiased=False).item())
    sim_dev_match = outputs.get("sim_dev_argmax_match")
    if isinstance(sim_dev_match, torch.Tensor) and sim_dev_match.numel() > 0:
        stats["sim_dev_argmax_match"] = float(sim_dev_match.float().mean().item())
    sim_dev_l1 = outputs.get("sim_dev_l1")
    if isinstance(sim_dev_l1, torch.Tensor) and sim_dev_l1.numel() > 0:
        stats["sim_dev_l1"] = float(sim_dev_l1.float().mean().item())
    joint_gate = outputs.get("joint_gate")
    if isinstance(joint_gate, torch.Tensor) and joint_gate.numel() > 0:
        g = joint_gate.float()
        stats["joint_gate_mean"] = float(g.mean().item())
        stats["joint_gate_std"] = float(g.std(unbiased=False).item())
        g_norm = (g / g.sum(dim=1, keepdim=True).clamp_min(1e-6)).clamp_min(1e-8)
        entropy = -(g_norm * g_norm.log()).sum(dim=1)
        stats["joint_gate_entropy"] = float(entropy.mean().item())
    return stats


def _aggregate_intermediate_stats(stat_sums: Dict[str, float], stat_counts: Dict[str, int]) -> Dict[str, float]:
    default_keys = (
        "phase_entropy",
        "factor_l2_mean",
        "dataset_delta_mean",
        "dataset_delta_abs_mean",
        "align_distance_mean",
        "align_distance_neg_mean",
        "align_gate_mean",
        "align_gate_std",
        "sim_dev_argmax_match",
        "sim_dev_l1",
        "joint_gate_mean",
        "joint_gate_std",
        "joint_gate_entropy",
    )
    out: Dict[str, float] = {}
    for key in default_keys:
        out[key] = float(stat_sums.get(key, 0.0) / max(1, stat_counts.get(key, 0)))
    return out


def _to_dataset_list(raw_dataset_ids: Any, size: int) -> List[str]:
    if isinstance(raw_dataset_ids, (list, tuple)):
        out = [str(x) for x in raw_dataset_ids]
    else:
        out = []
    if len(out) < size:
        out.extend(["unknown"] * (size - len(out)))
    return out[:size]


def _to_score_metric_mask(target_mask: Any, size: int, device: torch.device) -> torch.Tensor:
    if not isinstance(target_mask, dict):
        return torch.ones(size, device=device, dtype=torch.float32)
    score_mask = target_mask.get("score")
    if score_mask is None:
        score_mask = target_mask.get("fine")
    if score_mask is None:
        return torch.ones(size, device=device, dtype=torch.float32)
    return score_mask.float().to(device).view(-1)[:size]


def _to_metric_mask(
    target_mask: Any,
    key: str,
    aliases: List[str],
    size: int,
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(target_mask, dict):
        return torch.ones(size, device=device, dtype=torch.float32)
    value = target_mask.get(key)
    if value is None:
        for alias in aliases:
            value = target_mask.get(alias)
            if value is not None:
                break
    if value is None:
        return torch.ones(size, device=device, dtype=torch.float32)
    return value.float().to(device).view(-1)[:size]


@torch.no_grad()
def run_eval(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    score_range,
    include_internal_stats: bool = False,
) -> Dict[str, Any]:
    model.eval()
    score_min, score_max = float(score_range[0]), float(score_range[1])
    score_den = max(1e-6, score_max - score_min)
    y_true = []
    y_pred = []
    y_true_by_dataset: Dict[str, List[float]] = {}
    y_pred_by_dataset: Dict[str, List[float]] = {}
    quality_true: List[int] = []
    quality_pred: List[int] = []
    quality_true_by_dataset: Dict[str, List[int]] = {}
    quality_pred_by_dataset: Dict[str, List[int]] = {}
    violation_true: List[int] = []
    violation_pred: List[int] = []
    violation_true_multi: List[List[int]] = []
    violation_pred_multi: List[List[int]] = []
    violation_true_by_dataset: Dict[str, List[int]] = {}
    violation_pred_by_dataset: Dict[str, List[int]] = {}
    violation_true_multi_by_dataset: Dict[str, List[List[int]]] = {}
    violation_pred_multi_by_dataset: Dict[str, List[List[int]]] = {}
    internal_stat_sums: Dict[str, float] = {}
    internal_stat_counts: Dict[str, int] = {}
    for batch in tqdm(loader, ncols=100, desc="eval"):
        x = batch["x"].to(device)
        action = batch["action"].to(device)
        score = batch["score_raw"].to(device) if "score_raw" in batch else batch["score"].to(device)
        quality_bin = batch["quality_bin"].to(device)
        violations = batch["violations"].to(device)
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=int(x.shape[0]))
        target_mask = batch.get("target_mask")
        if target_mask is not None:
            target_mask = {k: v.to(device) for k, v in target_mask.items()}
        metric_score_mask = _to_score_metric_mask(target_mask, size=int(x.shape[0]), device=device)
        metric_quality_mask = _to_metric_mask(
            target_mask=target_mask,
            key="quality_bin",
            aliases=["coarse"],
            size=int(x.shape[0]),
            device=device,
        )
        metric_violation_mask = _to_metric_mask(
            target_mask=target_mask,
            key="violations",
            aliases=["violation"],
            size=int(x.shape[0]),
            device=device,
        )
        out = model(x, action, dataset_ids=dataset_ids)
        if include_internal_stats:
            for k, v in _collect_intermediate_stats(out).items():
                internal_stat_sums[k] = float(internal_stat_sums.get(k, 0.0) + v)
                internal_stat_counts[k] = int(internal_stat_counts.get(k, 0) + 1)
        score_np = score.cpu().numpy().tolist()
        pred_np = (out["score"] * score_den + score_min).cpu().numpy().tolist()
        metric_mask_np = metric_score_mask.detach().cpu().numpy().tolist()
        quality_true_np = quality_bin.detach().cpu().numpy().tolist()
        quality_pred_np = out["coarse_logits"].argmax(dim=-1).detach().cpu().numpy().tolist()
        quality_mask_np = metric_quality_mask.detach().cpu().numpy().tolist()
        violation_true_multi_np = (violations.detach().cpu().numpy() > 0.5).astype(np.int64)
        violation_pred_multi_np = (
            torch.sigmoid(out["violation_logits"]).detach().cpu().numpy() > 0.5
        ).astype(np.int64)
        violation_true_np = violation_true_multi_np.any(axis=1).astype(np.int64).tolist()
        violation_pred_np = violation_pred_multi_np.any(axis=1).astype(np.int64).tolist()
        violation_mask_np = metric_violation_mask.detach().cpu().numpy().tolist()
        for i in range(min(len(score_np), len(pred_np), len(metric_mask_np))):
            if float(metric_mask_np[i]) > 0.5:
                y_true.append(float(score_np[i]))
                y_pred.append(float(pred_np[i]))
        for i in range(min(len(quality_true_np), len(quality_pred_np), len(quality_mask_np))):
            if float(quality_mask_np[i]) > 0.5:
                quality_true.append(int(quality_true_np[i]))
                quality_pred.append(int(quality_pred_np[i]))
        for i in range(min(len(violation_true_np), len(violation_pred_np), len(violation_mask_np))):
            if float(violation_mask_np[i]) > 0.5:
                violation_true.append(int(violation_true_np[i]))
                violation_pred.append(int(violation_pred_np[i]))
                if i < int(violation_true_multi_np.shape[0]) and i < int(violation_pred_multi_np.shape[0]):
                    violation_true_multi.append(violation_true_multi_np[i].astype(np.int64).tolist())
                    violation_pred_multi.append(violation_pred_multi_np[i].astype(np.int64).tolist())
        for i, ds in enumerate(dataset_ids):
            if ds not in y_true_by_dataset:
                y_true_by_dataset[ds] = []
                y_pred_by_dataset[ds] = []
                quality_true_by_dataset[ds] = []
                quality_pred_by_dataset[ds] = []
                violation_true_by_dataset[ds] = []
                violation_pred_by_dataset[ds] = []
                violation_true_multi_by_dataset[ds] = []
                violation_pred_multi_by_dataset[ds] = []
            if i < len(score_np) and i < len(pred_np) and i < len(metric_mask_np) and float(metric_mask_np[i]) > 0.5:
                y_true_by_dataset[ds].append(float(score_np[i]))
                y_pred_by_dataset[ds].append(float(pred_np[i]))
            if i < len(quality_true_np) and i < len(quality_pred_np) and i < len(quality_mask_np) and float(quality_mask_np[i]) > 0.5:
                quality_true_by_dataset[ds].append(int(quality_true_np[i]))
                quality_pred_by_dataset[ds].append(int(quality_pred_np[i]))
            if (
                i < len(violation_true_np)
                and i < len(violation_pred_np)
                and i < len(violation_mask_np)
                and float(violation_mask_np[i]) > 0.5
            ):
                violation_true_by_dataset[ds].append(int(violation_true_np[i]))
                violation_pred_by_dataset[ds].append(int(violation_pred_np[i]))
                if i < int(violation_true_multi_np.shape[0]) and i < int(violation_pred_multi_np.shape[0]):
                    violation_true_multi_by_dataset[ds].append(violation_true_multi_np[i].astype(np.int64).tolist())
                    violation_pred_multi_by_dataset[ds].append(violation_pred_multi_np[i].astype(np.int64).tolist())

    overall = regression_metrics(np.array(y_true), np.array(y_pred))
    overall["num_samples"] = int(len(y_true))
    overall.update(_score_stats(np.array(y_true, dtype=np.float32), np.array(y_pred, dtype=np.float32)))
    overall_q = multiclass_metrics(np.array(quality_true, dtype=np.int64), np.array(quality_pred, dtype=np.int64))
    overall["quality_acc"] = float(overall_q["accuracy"])
    overall["quality_macro_f1"] = float(overall_q["macro_f1"])
    overall["quality_num_samples"] = int(min(len(quality_true), len(quality_pred)))
    overall_v = binary_metrics(np.array(violation_true, dtype=np.int64), np.array(violation_pred, dtype=np.int64))
    overall_vm = multilabel_metrics(
        np.array(violation_true_multi, dtype=np.int64),
        np.array(violation_pred_multi, dtype=np.int64),
    )
    overall["violation_acc"] = float(overall_v["accuracy"])
    overall["violation_f1"] = float(overall_v["f1"])
    overall["violation_precision"] = float(overall_v["precision"])
    overall["violation_recall"] = float(overall_v["recall"])
    overall["violation_num_samples"] = int(min(len(violation_true), len(violation_pred)))
    overall["violation_subset_acc"] = float(overall_vm["subset_accuracy"])
    overall["violation_micro_f1"] = float(overall_vm["micro_f1"])
    overall["violation_macro_f1"] = float(overall_vm["macro_f1"])
    overall["violation_num_classes"] = int(overall_vm["num_classes"])

    by_dataset: Dict[str, Dict[str, Any]] = {}
    for ds in sorted(y_true_by_dataset.keys()):
        yt = np.array(y_true_by_dataset[ds], dtype=np.float32)
        yp = np.array(y_pred_by_dataset[ds], dtype=np.float32)
        m = regression_metrics(yt, yp)
        m["num_samples"] = int(yt.shape[0])
        m["insufficient_for_corr"] = bool(yt.shape[0] < 2)
        m.update(_score_stats(yt, yp))
        yq_t = np.array(quality_true_by_dataset.get(ds, []), dtype=np.int64)
        yq_p = np.array(quality_pred_by_dataset.get(ds, []), dtype=np.int64)
        q_m = multiclass_metrics(yq_t, yq_p)
        m["quality_acc"] = float(q_m["accuracy"])
        m["quality_macro_f1"] = float(q_m["macro_f1"])
        m["quality_num_samples"] = int(min(yq_t.size, yq_p.size))
        yv_t = np.array(violation_true_by_dataset.get(ds, []), dtype=np.int64)
        yv_p = np.array(violation_pred_by_dataset.get(ds, []), dtype=np.int64)
        v_m = binary_metrics(yv_t, yv_p)
        m["violation_acc"] = float(v_m["accuracy"])
        m["violation_f1"] = float(v_m["f1"])
        m["violation_precision"] = float(v_m["precision"])
        m["violation_recall"] = float(v_m["recall"])
        m["violation_num_samples"] = int(min(yv_t.size, yv_p.size))
        yv_tm = np.array(violation_true_multi_by_dataset.get(ds, []), dtype=np.int64)
        yv_pm = np.array(violation_pred_multi_by_dataset.get(ds, []), dtype=np.int64)
        vm_m = multilabel_metrics(yv_tm, yv_pm)
        m["violation_subset_acc"] = float(vm_m["subset_accuracy"])
        m["violation_micro_f1"] = float(vm_m["micro_f1"])
        m["violation_macro_f1"] = float(vm_m["macro_f1"])
        m["violation_num_classes"] = int(vm_m["num_classes"])
        by_dataset[ds] = m

    payload: Dict[str, Any] = {"overall": overall, "by_dataset": by_dataset}
    if include_internal_stats:
        payload["internal_stats"] = _aggregate_intermediate_stats(internal_stat_sums, internal_stat_counts)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FusionAQA checkpoint")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], type=str)
    parser.add_argument("--output_json", default="", type=str)
    parser.add_argument("--export_internal_stats", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    device_name = cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")

    loaders = create_dataloaders(cfg, args.manifest)
    model = FusionAQAModel(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)

    score_range = tuple(cfg["data"].get("score_range", [0.0, 1.0]))
    metrics = run_eval(
        model,
        loaders[args.split],
        device,
        score_range=score_range,
        include_internal_stats=bool(args.export_internal_stats),
    )
    print(f"{args.split} overall metrics:")
    for k, v in metrics["overall"].items():
        if isinstance(v, (float, int)):
            print(f"  {k}: {float(v):.6f}")
        else:
            print(f"  {k}: {v}")

    by_dataset = metrics.get("by_dataset", {})
    if by_dataset:
        print(f"{args.split} by_dataset metrics:")
        for ds, ds_metric in by_dataset.items():
            n = int(ds_metric.get("num_samples", 0))
            print(
                f"  {ds}: "
                f"n={n} "
                f"mae={float(ds_metric.get('mae', 0.0)):.6f} "
                f"rmse={float(ds_metric.get('rmse', 0.0)):.6f} "
                f"pearson={float(ds_metric.get('pearson', 0.0)):.6f} "
                f"spearman={float(ds_metric.get('spearman', 0.0)):.6f} "
                f"q_acc={float(ds_metric.get('quality_acc', 0.0)):.6f} "
                f"v_f1={float(ds_metric.get('violation_f1', 0.0)):.6f} "
                f"v_mf1={float(ds_metric.get('violation_macro_f1', 0.0)):.6f}"
            )
            if bool(ds_metric.get("insufficient_for_corr", False)):
                print(f"    note: {ds} has <2 samples, correlation is not statistically reliable.")

    if args.export_internal_stats:
        internal_stats = metrics.get("internal_stats", {})
        if isinstance(internal_stats, dict) and internal_stats:
            print(f"{args.split} internal stats:")
            for k, v in internal_stats.items():
                print(f"  {k}: {float(v):.6f}")

    if str(args.output_json).strip():
        payload = {
            "split": args.split,
            "manifest": args.manifest,
            "checkpoint": args.checkpoint,
            "metrics": metrics,
        }
        save_json(args.output_json, payload)
        print(f"Saved metrics json: {args.output_json}")
    else:
        # Keep a compact machine-readable line for shell logs.
        print("Metrics JSON:")
        print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
