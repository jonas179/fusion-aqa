import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from fusionaqa.losses.multi_task import MultiTaskLoss
from fusionaqa.losses.supcon import multilabel_action_supcon_loss, parse_supcon_cfg
from fusionaqa.utils.metrics import binary_metrics, multiclass_metrics, multilabel_metrics, regression_metrics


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
    aliases: Tuple[str, ...],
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


def _target_mask_summary(target_mask: Dict[str, torch.Tensor]) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    if not isinstance(target_mask, dict):
        return summary
    for k, v in target_mask.items():
        try:
            summary[k] = float(v.float().mean().item())
        except Exception:
            continue
    return summary


def _filter_batch_by_keep(batch: Dict[str, Any], keep: torch.Tensor) -> Optional[Dict[str, Any]]:
    keep = keep.view(-1).to(dtype=torch.bool, device=keep.device)
    if int(keep.sum().item()) <= 0:
        return None
    keep_idx = torch.nonzero(keep, as_tuple=False).view(-1)
    keep_list = keep_idx.detach().cpu().tolist()

    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.index_select(0, keep_idx.to(v.device))
        elif isinstance(v, dict):
            sub: Dict[str, Any] = {}
            for kk, vv in v.items():
                if isinstance(vv, torch.Tensor):
                    sub[kk] = vv.index_select(0, keep_idx.to(vv.device))
                elif isinstance(vv, (list, tuple)):
                    sub[kk] = [vv[i] for i in keep_list if i < len(vv)]
                else:
                    sub[kk] = vv
            out[k] = sub
        elif isinstance(v, (list, tuple)):
            out[k] = [v[i] for i in keep_list if i < len(v)]
        else:
            out[k] = v
    return out


def _build_by_dataset_metrics(
    y_true_by_dataset: Dict[str, List[float]],
    y_pred_by_dataset: Dict[str, List[float]],
    loss_sum_by_dataset: Dict[str, float],
    loss_count_by_dataset: Dict[str, int],
    batch_count_by_dataset: Dict[str, int],
    quality_true_by_dataset: Dict[str, List[int]],
    quality_pred_by_dataset: Dict[str, List[int]],
    violation_true_by_dataset: Dict[str, List[int]],
    violation_pred_by_dataset: Dict[str, List[int]],
    violation_true_multi_by_dataset: Dict[str, List[List[int]]],
    violation_pred_multi_by_dataset: Dict[str, List[List[int]]],
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    keys = (
        set(y_true_by_dataset.keys())
        | set(loss_count_by_dataset.keys())
        | set(batch_count_by_dataset.keys())
        | set(quality_true_by_dataset.keys())
        | set(violation_true_by_dataset.keys())
    )
    for ds in sorted(keys):
        y_true = np.array(y_true_by_dataset.get(ds, []), dtype=np.float32)
        y_pred = np.array(y_pred_by_dataset.get(ds, []), dtype=np.float32)
        metric = regression_metrics(y_true, y_pred)
        n = int(y_true.shape[0])
        metric["num_samples"] = n
        metric["num_batches"] = int(batch_count_by_dataset.get(ds, 0))
        metric["loss"] = float(loss_sum_by_dataset.get(ds, 0.0) / max(1, loss_count_by_dataset.get(ds, 0)))
        metric["insufficient_for_corr"] = bool(n < 2)

        yq_true = np.array(quality_true_by_dataset.get(ds, []), dtype=np.int64)
        yq_pred = np.array(quality_pred_by_dataset.get(ds, []), dtype=np.int64)
        q_metric = multiclass_metrics(yq_true, yq_pred)
        metric["quality_acc"] = float(q_metric["accuracy"])
        metric["quality_macro_f1"] = float(q_metric["macro_f1"])
        metric["quality_num_samples"] = int(min(yq_true.size, yq_pred.size))

        yv_true = np.array(violation_true_by_dataset.get(ds, []), dtype=np.int64)
        yv_pred = np.array(violation_pred_by_dataset.get(ds, []), dtype=np.int64)
        v_metric = binary_metrics(yv_true, yv_pred)
        metric["violation_acc"] = float(v_metric["accuracy"])
        metric["violation_f1"] = float(v_metric["f1"])
        metric["violation_precision"] = float(v_metric["precision"])
        metric["violation_recall"] = float(v_metric["recall"])
        metric["violation_num_samples"] = int(min(yv_true.size, yv_pred.size))

        yv_true_multi = np.array(violation_true_multi_by_dataset.get(ds, []), dtype=np.int64)
        yv_pred_multi = np.array(violation_pred_multi_by_dataset.get(ds, []), dtype=np.int64)
        vm_metric = multilabel_metrics(yv_true_multi, yv_pred_multi)
        metric["violation_subset_acc"] = float(vm_metric["subset_accuracy"])
        metric["violation_micro_f1"] = float(vm_metric["micro_f1"])
        metric["violation_macro_f1"] = float(vm_metric["macro_f1"])
        metric["violation_num_classes"] = int(vm_metric["num_classes"])
        out[ds] = metric
    return out


def _aggregate_task_logs(log_sums: Dict[str, float], log_counts: Dict[str, int], n_batches: int) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in sorted(log_sums.keys()):
        if key.startswith("valid_count_"):
            out[key] = float(log_sums[key])
        else:
            out[key] = float(log_sums[key] / max(1, log_counts.get(key, n_batches)))
    return out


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
    kin_fuse_gate = outputs.get("kinematic_fuse_gate")
    if isinstance(kin_fuse_gate, torch.Tensor) and kin_fuse_gate.numel() > 0:
        g = kin_fuse_gate.float()
        stats["kinematic_fuse_gate_mean"] = float(g.mean().item())
        stats["kinematic_fuse_gate_std"] = float(g.std(unbiased=False).item())
    explicit_embed_norm = outputs.get("explicit_violation_embed_norm")
    if isinstance(explicit_embed_norm, torch.Tensor) and explicit_embed_norm.numel() > 0:
        stats["explicit_violation_embed_norm"] = float(explicit_embed_norm.float().mean().item())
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
        "kinematic_fuse_gate_mean",
        "kinematic_fuse_gate_std",
        "explicit_violation_embed_norm",
    )
    out: Dict[str, float] = {}
    for key in default_keys:
        out[key] = float(stat_sums.get(key, 0.0) / max(1, stat_counts.get(key, 0)))
    return out


def _safe_float(metric: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(metric.get(key, default))
    except Exception:
        return float(default)


def _select_checkpoint_score(val_metric: Dict[str, Any], eval_cfg: Dict[str, Any]) -> Tuple[float, bool]:
    save_by = str(eval_cfg.get("save_best_by", "spearman"))
    if save_by == "composite":
        weights = eval_cfg.get("composite_weights", {"spearman": 1.0})
        if not isinstance(weights, dict) or not weights:
            weights = {"spearman": 1.0}
        score = 0.0
        for metric_name, weight in weights.items():
            try:
                w = float(weight)
            except Exception:
                continue
            score += w * _safe_float(val_metric, str(metric_name), 0.0)
    else:
        score = _safe_float(val_metric, save_by, -1e9)

    eligible = True
    min_violation_f1 = eval_cfg.get("min_violation_f1_for_best", None)
    if min_violation_f1 is not None:
        try:
            threshold = float(min_violation_f1)
            eligible = _safe_float(val_metric, "violation_f1", 0.0) >= threshold
        except Exception:
            eligible = True
    return float(score), bool(eligible)


def _run_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: MultiTaskLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train: bool,
    score_range: Tuple[float, float],
    grad_clip: float = 0.0,
    pseudo_loss_weight: float = 1.0,
    skip_pseudo_samples: bool = False,
    supcon_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[float, Dict[str, Any]]:
    model.train(train)
    total_loss = 0.0
    n_batches = 0

    y_true: List[float] = []
    y_pred: List[float] = []
    y_true_by_dataset: DefaultDict[str, List[float]] = defaultdict(list)
    y_pred_by_dataset: DefaultDict[str, List[float]] = defaultdict(list)
    quality_true: List[int] = []
    quality_pred: List[int] = []
    quality_true_by_dataset: DefaultDict[str, List[int]] = defaultdict(list)
    quality_pred_by_dataset: DefaultDict[str, List[int]] = defaultdict(list)
    violation_true: List[int] = []
    violation_pred: List[int] = []
    violation_true_multi: List[List[int]] = []
    violation_pred_multi: List[List[int]] = []
    violation_true_by_dataset: DefaultDict[str, List[int]] = defaultdict(list)
    violation_pred_by_dataset: DefaultDict[str, List[int]] = defaultdict(list)
    violation_true_multi_by_dataset: DefaultDict[str, List[List[int]]] = defaultdict(list)
    violation_pred_multi_by_dataset: DefaultDict[str, List[List[int]]] = defaultdict(list)
    loss_sum_by_dataset: DefaultDict[str, float] = defaultdict(float)
    loss_count_by_dataset: DefaultDict[str, int] = defaultdict(int)
    batch_count_by_dataset: DefaultDict[str, int] = defaultdict(int)

    task_log_sums: DefaultDict[str, float] = defaultdict(float)
    task_log_counts: DefaultDict[str, int] = defaultdict(int)
    intermediate_stat_sums: DefaultDict[str, float] = defaultdict(float)
    intermediate_stat_counts: DefaultDict[str, int] = defaultdict(int)

    score_min, score_max = float(score_range[0]), float(score_range[1])
    score_den = max(1e-6, score_max - score_min)
    if not isinstance(supcon_cfg, dict):
        supcon_cfg = {}
    supcon_enabled = bool(supcon_cfg.get("enabled", False))
    supcon_weight = float(max(0.0, float(supcon_cfg.get("weight", 0.1))))
    supcon_temperature = float(max(1e-4, float(supcon_cfg.get("temperature", 0.07))))
    supcon_positive_mode = str(supcon_cfg.get("positive_mode", "shared_any")).strip().lower()
    supcon_positive_weight_mode = str(supcon_cfg.get("positive_weight_mode", "uniform")).strip().lower()
    supcon_jaccard_power = float(max(0.0, float(supcon_cfg.get("jaccard_power", 1.0))))
    supcon_zero_pair_weight = float(max(0.0, float(supcon_cfg.get("zero_pair_weight", 1.0))))
    supcon_apply_in_eval = bool(supcon_cfg.get("apply_in_eval", True))

    pbar = tqdm(loader, ncols=100, desc="train" if train else "eval", leave=False)
    for batch in pbar:
        raw_is_pseudo = batch.get("is_pseudo")
        if isinstance(raw_is_pseudo, torch.Tensor) and train and skip_pseudo_samples:
            keep = raw_is_pseudo.view(-1) <= 0.5
            filtered = _filter_batch_by_keep(batch, keep=keep)
            if filtered is None:
                continue
            batch = filtered

        x = batch["x"].to(device)
        action = batch["action"].to(device)
        score = batch["score"].to(device)
        score_raw = batch["score_raw"].to(device) if "score_raw" in batch else score
        quality_bin = batch["quality_bin"].to(device)
        subgrade_bin = batch["subgrade_bin"].to(device)
        violations = batch["violations"].to(device)
        violation_interval_mask = batch.get("violation_interval_mask")
        if isinstance(violation_interval_mask, torch.Tensor):
            violation_interval_mask = violation_interval_mask.to(device)
        else:
            violation_interval_mask = None
        violation_interval_valid = batch.get("violation_interval_valid")
        if isinstance(violation_interval_valid, torch.Tensor):
            violation_interval_valid = violation_interval_valid.to(device)
        else:
            violation_interval_valid = None
        bsz = int(x.shape[0])
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=bsz)
        batch_is_pseudo = batch.get("is_pseudo")
        if isinstance(batch_is_pseudo, torch.Tensor):
            pseudo_mask = batch_is_pseudo.float().to(device).view(-1)[:bsz]
        else:
            pseudo_mask = torch.zeros(bsz, device=device, dtype=torch.float32)
        violation_sample_weight = torch.ones(bsz, device=device, dtype=torch.float32)
        if train and float(pseudo_loss_weight) < 1.0:
            violation_sample_weight = torch.where(
                pseudo_mask > 0.5,
                torch.full_like(violation_sample_weight, float(max(0.0, pseudo_loss_weight))),
                violation_sample_weight,
            )

        target_mask = batch.get("target_mask")
        if target_mask is not None:
            target_mask = {k: v.to(device) for k, v in target_mask.items()}
        metric_score_mask = _to_score_metric_mask(target_mask, size=bsz, device=device)
        metric_quality_mask = _to_metric_mask(
            target_mask=target_mask,
            key="quality_bin",
            aliases=("coarse",),
            size=bsz,
            device=device,
        )
        metric_violation_mask = _to_metric_mask(
            target_mask=target_mask,
            key="violations",
            aliases=("violation",),
            size=bsz,
            device=device,
        )

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            outputs = model(x, action, dataset_ids=dataset_ids)
            loss, logs = loss_fn(
                outputs,
                {
                    "score": score,
                    "quality_bin": quality_bin,
                    "subgrade_bin": subgrade_bin,
                    "violations": violations,
                    "target_mask": target_mask,
                    "dataset_id": dataset_ids,
                    "action_uid": batch.get("action_uid"),
                    "action": action,
                    "violation_sample_weight": violation_sample_weight,
                    "violation_interval_mask": violation_interval_mask,
                    "violation_interval_valid": violation_interval_valid,
                },
            )

            if supcon_enabled and (train or supcon_apply_in_eval):
                ssl_emb = outputs.get("ssl_emb")
                if isinstance(ssl_emb, torch.Tensor) and ssl_emb.ndim == 2 and int(ssl_emb.shape[0]) == bsz:
                    supcon_loss, supcon_stats = multilabel_action_supcon_loss(
                        embeddings=ssl_emb,
                        action_ids=action,
                        labels=(violations > 0.5).float(),
                        temperature=supcon_temperature,
                        positive_mode=supcon_positive_mode,
                        positive_weight_mode=supcon_positive_weight_mode,
                        jaccard_power=supcon_jaccard_power,
                        zero_pair_weight=supcon_zero_pair_weight,
                        valid_mask=(metric_violation_mask > 0.5),
                    )
                    weighted_supcon = float(supcon_weight) * supcon_loss
                    loss = loss + weighted_supcon
                    logs["loss_supcon"] = float(supcon_loss.item())
                    logs["weighted_loss_supcon"] = float(weighted_supcon.item())
                    for k, v in supcon_stats.items():
                        logs[k] = float(v)
                else:
                    logs["loss_supcon"] = 0.0
                    logs["weighted_loss_supcon"] = 0.0
                    logs["supcon_valid_anchors"] = 0.0
                    logs["supcon_positive_pairs"] = 0.0
                    logs["supcon_positive_weight_mean"] = 0.0
                    logs["supcon_anchor_ratio"] = 0.0

            if not torch.isfinite(loss):
                sample_ids = batch.get("sample_id", [])
                sample_preview = sample_ids[:5] if isinstance(sample_ids, list) else []
                mask_summary = _target_mask_summary(target_mask)
                raise RuntimeError(
                    f"Non-finite loss detected in {'train' if train else 'eval'} epoch. "
                    f"sample_ids={sample_preview} "
                    f"datasets={sorted(set(dataset_ids))} "
                    f"target_mask_mean={mask_summary}"
                )

            if train:
                if loss.requires_grad:
                    loss.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

        internal_stats = _collect_intermediate_stats(outputs)
        for key, value in internal_stats.items():
            intermediate_stat_sums[key] += float(value)
            intermediate_stat_counts[key] += 1

        total_loss += float(loss.item())
        n_batches += 1
        pred_raw = outputs["score"] * score_den + score_min
        score_np = score_raw.detach().cpu().numpy().tolist()
        pred_np = pred_raw.detach().cpu().numpy().tolist()
        metric_mask_np = metric_score_mask.detach().cpu().numpy().tolist()
        quality_true_np = quality_bin.detach().cpu().numpy().tolist()
        quality_pred_np = outputs["coarse_logits"].argmax(dim=-1).detach().cpu().numpy().tolist()
        quality_mask_np = metric_quality_mask.detach().cpu().numpy().tolist()
        violation_true_multi_np = (violations.detach().cpu().numpy() > 0.5).astype(np.int64)
        violation_pred_multi_np = (
            torch.sigmoid(outputs["violation_logits"]).detach().cpu().numpy() > 0.5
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

        for ds in sorted(set(dataset_ids)):
            cnt = dataset_ids.count(ds)
            batch_count_by_dataset[ds] += 1
            loss_sum_by_dataset[ds] += float(loss.item()) * float(cnt)
            loss_count_by_dataset[ds] += int(cnt)

        for key, value in logs.items():
            task_log_sums[key] += float(value)
            if not key.startswith("valid_count_"):
                task_log_counts[key] += 1

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    if n_batches == 0:
        return 0.0, {
            "loss": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "pearson": 0.0,
            "spearman": 0.0,
            "num_samples": 0,
            "quality_acc": 0.0,
            "quality_macro_f1": 0.0,
            "quality_num_samples": 0,
            "violation_acc": 0.0,
            "violation_f1": 0.0,
            "violation_precision": 0.0,
            "violation_recall": 0.0,
            "violation_num_samples": 0,
            "violation_subset_acc": 0.0,
            "violation_micro_f1": 0.0,
            "violation_macro_f1": 0.0,
            "violation_num_classes": 0,
            "by_dataset": {},
            "task_logs": {},
            "internal_stats": _aggregate_intermediate_stats({}, {}),
        }

    metric = regression_metrics(np.array(y_true), np.array(y_pred))
    q_metric = multiclass_metrics(np.array(quality_true, dtype=np.int64), np.array(quality_pred, dtype=np.int64))
    v_metric = binary_metrics(np.array(violation_true, dtype=np.int64), np.array(violation_pred, dtype=np.int64))
    vm_metric = multilabel_metrics(
        np.array(violation_true_multi, dtype=np.int64),
        np.array(violation_pred_multi, dtype=np.int64),
    )
    metric["loss"] = total_loss / max(1, n_batches)
    metric["num_samples"] = int(len(y_true))
    metric["quality_acc"] = float(q_metric["accuracy"])
    metric["quality_macro_f1"] = float(q_metric["macro_f1"])
    metric["quality_num_samples"] = int(min(len(quality_true), len(quality_pred)))
    metric["violation_acc"] = float(v_metric["accuracy"])
    metric["violation_f1"] = float(v_metric["f1"])
    metric["violation_precision"] = float(v_metric["precision"])
    metric["violation_recall"] = float(v_metric["recall"])
    metric["violation_num_samples"] = int(min(len(violation_true), len(violation_pred)))
    metric["violation_subset_acc"] = float(vm_metric["subset_accuracy"])
    metric["violation_micro_f1"] = float(vm_metric["micro_f1"])
    metric["violation_macro_f1"] = float(vm_metric["macro_f1"])
    metric["violation_num_classes"] = int(vm_metric["num_classes"])
    metric["by_dataset"] = _build_by_dataset_metrics(
        y_true_by_dataset=y_true_by_dataset,
        y_pred_by_dataset=y_pred_by_dataset,
        loss_sum_by_dataset=loss_sum_by_dataset,
        loss_count_by_dataset=loss_count_by_dataset,
        batch_count_by_dataset=batch_count_by_dataset,
        quality_true_by_dataset=quality_true_by_dataset,
        quality_pred_by_dataset=quality_pred_by_dataset,
        violation_true_by_dataset=violation_true_by_dataset,
        violation_pred_by_dataset=violation_pred_by_dataset,
        violation_true_multi_by_dataset=violation_true_multi_by_dataset,
        violation_pred_multi_by_dataset=violation_pred_multi_by_dataset,
    )
    metric["task_logs"] = _aggregate_task_logs(task_log_sums, task_log_counts, n_batches=n_batches)
    metric["internal_stats"] = _aggregate_intermediate_stats(intermediate_stat_sums, intermediate_stat_counts)
    return metric["loss"], metric


def _print_dataset_metrics(tag: str, by_dataset: Dict[str, Dict[str, Any]]) -> None:
    if not by_dataset:
        return
    print(f"  {tag} by_dataset:")
    for ds, m in sorted(by_dataset.items()):
        print(
            f"    {ds}: "
            f"n={int(m.get('num_samples', 0))} "
            f"batches={int(m.get('num_batches', 0))} "
            f"loss={float(m.get('loss', 0.0)):.4f} "
            f"spr={float(m.get('spearman', 0.0)):.4f} "
            f"prs={float(m.get('pearson', 0.0)):.4f} "
            f"q_acc={float(m.get('quality_acc', 0.0)):.4f} "
            f"v_f1={float(m.get('violation_f1', 0.0)):.4f} "
            f"v_mf1={float(m.get('violation_macro_f1', 0.0)):.4f}"
        )


def _build_optimizer(
    model: torch.nn.Module,
    loss_fn: MultiTaskLoss,
    cfg: Dict[str, Any],
) -> torch.optim.Optimizer:
    optim_cfg = cfg.get("optim", {})
    base_lr = float(optim_cfg.get("lr", 5e-4))
    weight_decay = float(optim_cfg.get("weight_decay", 1e-4))
    align_lr_scale = float(optim_cfg.get("align_lr_scale", 1.0))

    align_params: List[torch.nn.Parameter] = []
    if hasattr(model, "daca") and isinstance(getattr(model, "daca"), torch.nn.Module):
        align_params = [p for p in model.daca.parameters() if p.requires_grad]  # type: ignore[attr-defined]
    align_param_ids = {id(p) for p in align_params}

    base_model_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in align_param_ids
    ]
    loss_params = [p for p in loss_fn.parameters() if p.requires_grad]

    param_groups: List[Dict[str, Any]] = []
    if base_model_params or loss_params:
        param_groups.append(
            {
                "name": "base",
                "params": base_model_params + loss_params,
                "lr": base_lr,
                "weight_decay": weight_decay,
            }
        )
    if align_params:
        param_groups.append(
            {
                "name": "align",
                "params": align_params,
                "lr": base_lr * align_lr_scale,
                "weight_decay": weight_decay,
            }
        )
    if not param_groups:
        raise RuntimeError("No trainable parameters found for optimizer.")
    return torch.optim.AdamW(param_groups)


def _compute_lr_factor(
    epoch: int,
    total_epochs: int,
    warmup_epochs: int,
    schedule: str,
    min_lr_ratio: float,
) -> float:
    # 1-indexed epoch.
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return float(epoch) / float(max(1, warmup_epochs))

    if schedule != "cosine":
        return 1.0

    if total_epochs <= warmup_epochs:
        return float(max(0.0, min(1.0, min_lr_ratio)))
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    progress = float(max(0.0, min(1.0, progress)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    lo = float(max(0.0, min(1.0, min_lr_ratio)))
    return lo + (1.0 - lo) * cosine


def train_aqa(
    model: torch.nn.Module,
    loaders: Dict[str, torch.utils.data.DataLoader],
    cfg: Dict,
    output_dir: str,
    device: torch.device,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    loss_fn = MultiTaskLoss(cfg).to(device)
    model.to(device)

    optimizer = _build_optimizer(model=model, loss_fn=loss_fn, cfg=cfg)
    base_lrs = [float(g.get("lr", 0.0)) for g in optimizer.param_groups]
    optim_cfg = cfg.get("optim", {})
    lr_schedule = str(optim_cfg.get("lr_schedule", "none")).strip().lower()
    warmup_epochs = int(max(0, int(optim_cfg.get("warmup_epochs", 0))))
    min_lr_ratio = float(optim_cfg.get("min_lr_ratio", 0.1))

    best_score = -1e9
    best_path = output / "best.pt"
    last_path = output / "last.pt"
    metrics_jsonl_path = output / "metrics_epoch.jsonl"

    epochs = int(cfg["optim"]["epochs"])
    eval_cfg = cfg.get("eval", {})
    save_by = eval_cfg.get("save_best_by", "spearman")
    grad_clip = float(cfg["optim"].get("grad_clip", 0.0))
    score_range = tuple(cfg["data"].get("score_range", [0.0, 1.0]))
    training_cfg = cfg.get("training", {})
    if not isinstance(training_cfg, dict):
        training_cfg = {}
    supcon_cfg = parse_supcon_cfg(cfg)
    pseudo_loss_weight = float(training_cfg.get("pseudo_loss_weight", 1.0))
    pseudo_curriculum_cutoff = int(training_cfg.get("pseudo_curriculum_cutoff", 0))
    pseudo_loss_weight = float(max(0.0, min(1.0, pseudo_loss_weight)))
    if pseudo_curriculum_cutoff > 0:
        print(
            f"[Pseudo] loss_weight={pseudo_loss_weight:.3f}, "
            f"curriculum_cutoff={pseudo_curriculum_cutoff} (epoch>{pseudo_curriculum_cutoff} skip pseudo samples)"
        )
    elif pseudo_loss_weight < 1.0:
        print(f"[Pseudo] loss_weight={pseudo_loss_weight:.3f}, curriculum=off")
    if bool(supcon_cfg.get("enabled", False)):
        print(
            f"[SupCon] enabled=True weight={float(supcon_cfg.get('weight', 0.0)):.3f} "
            f"temp={float(supcon_cfg.get('temperature', 0.07)):.3f} "
            f"mode={str(supcon_cfg.get('positive_mode', 'shared_any'))} "
            f"wmode={str(supcon_cfg.get('positive_weight_mode', 'uniform'))} "
            f"jpow={float(supcon_cfg.get('jaccard_power', 1.0)):.2f} "
            f"zpw={float(supcon_cfg.get('zero_pair_weight', 1.0)):.2f}"
        )

    for epoch in range(1, epochs + 1):
        lr_factor = _compute_lr_factor(
            epoch=epoch,
            total_epochs=epochs,
            warmup_epochs=warmup_epochs,
            schedule=lr_schedule,
            min_lr_ratio=min_lr_ratio,
        )
        for g, base_lr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = float(base_lr * lr_factor)
        lr_log = ", ".join(
            [
                f"{str(g.get('name', f'group{i}'))}_lr={float(g.get('lr', 0.0)):.6g}"
                for i, g in enumerate(optimizer.param_groups)
            ]
        )
        print(f"[Epoch {epoch:03d}] lr_factor={lr_factor:.4f} {lr_log}")

        _, train_metric = _run_epoch(
            model=model,
            loader=loaders["train"],
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            train=True,
            score_range=score_range,
            grad_clip=grad_clip,
            pseudo_loss_weight=pseudo_loss_weight,
            skip_pseudo_samples=bool(pseudo_curriculum_cutoff > 0 and epoch > pseudo_curriculum_cutoff),
            supcon_cfg=supcon_cfg,
        )
        _, val_metric = _run_epoch(
            model=model,
            loader=loaders["val"],
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            train=False,
            score_range=score_range,
            pseudo_loss_weight=1.0,
            skip_pseudo_samples=False,
            supcon_cfg=supcon_cfg,
        )

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_metric['loss']:.4f} "
            f"val_loss={val_metric['loss']:.4f} "
            f"val_spr={val_metric['spearman']:.4f} "
            f"val_prs={val_metric['pearson']:.4f} "
            f"val_pred_std_ratio={float(val_metric.get('score_pred_std_ratio', 0.0)):.4f}"
        )
        _print_dataset_metrics("train", train_metric.get("by_dataset", {}))
        _print_dataset_metrics("val", val_metric.get("by_dataset", {}))

        task_logs = val_metric.get("task_logs", {})
        if isinstance(task_logs, dict) and task_logs:
            valid_keys = sorted([k for k in task_logs.keys() if k.startswith("valid_count_")])
            if valid_keys:
                summary = ", ".join([f"{k}={task_logs[k]:.1f}" for k in valid_keys])
                print(f"  val valid_count: {summary}")

        internal_stats = val_metric.get("internal_stats", {})
        if isinstance(internal_stats, dict) and internal_stats:
            stat_keys = (
                "phase_entropy",
                "factor_l2_mean",
                "dataset_delta_mean",
                "align_distance_mean",
                "align_distance_neg_mean",
                "align_gate_mean",
                "sim_dev_argmax_match",
                "sim_dev_l1",
            )
            summary = ", ".join([f"{k}={float(internal_stats.get(k, 0.0)):.4f}" for k in stat_keys])
            print(f"  val internal: {summary}")

        epoch_record = {
            "epoch": epoch,
            "train": train_metric,
            "val": val_metric,
        }
        with open(metrics_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(epoch_record, ensure_ascii=False) + "\n")

        score, eligible = _select_checkpoint_score(val_metric, eval_cfg)
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "loss_fn": loss_fn.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_metric": val_metric,
            "cfg": cfg,
        }
        torch.save(ckpt, last_path)
        if eligible and score > best_score:
            best_score = score
            torch.save(ckpt, best_path)
            print(
                f"  -> new best checkpoint: {best_path} "
                f"(save_by={save_by}, score={score:.4f}, "
                f"violation_f1={float(val_metric.get('violation_f1', 0.0)):.4f}, "
                f"violation_macro_f1={float(val_metric.get('violation_macro_f1', 0.0)):.4f})"
            )
        elif not eligible:
            min_v = eval_cfg.get("min_violation_f1_for_best", None)
            print(
                f"  -> skip best update: violation_f1={float(val_metric.get('violation_f1', 0.0)):.4f} "
                f"< min_violation_f1_for_best={min_v}"
            )

    if epochs > 0 and not best_path.exists() and last_path.exists():
        torch.save(ckpt, best_path)
        print("  -> no eligible best checkpoint found; fallback to last checkpoint as best.pt")
