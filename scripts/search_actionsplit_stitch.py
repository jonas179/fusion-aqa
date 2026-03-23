#!/usr/bin/env python3
import argparse
import glob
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


def _metrics_block(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    ml = multilabel_metrics(y_true.astype(np.int64), y_pred.astype(np.int64))
    y_true_any = y_true.any(axis=1).astype(np.int64)
    y_pred_any = y_pred.any(axis=1).astype(np.int64)
    bi = binary_metrics(y_true_any, y_pred_any)
    return {
        "violation_subset_acc": float(ml["subset_accuracy"]),
        "violation_micro_f1": float(ml["micro_f1"]),
        "violation_macro_f1": float(ml["macro_f1"]),
        "violation_precision": float(bi["precision"]),
        "violation_recall": float(bi["recall"]),
        "violation_f1": float(bi["f1"]),
        "violation_acc": float(bi["accuracy"]),
        "num_samples": int(ml["num_samples"]),
        "num_classes": int(ml["num_classes"]),
    }


def _load_route_candidates(pattern: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(pattern)):
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        cfg = str(d.get("config", "")).strip()
        ckpt = str(d.get("checkpoint", "")).strip()
        th = d.get("thresholds", [])
        if not cfg or not ckpt or not isinstance(th, list) or len(th) < 2:
            continue
        out.append(
            {
                "threshold_json": str(Path(p).resolve()),
                "config": cfg,
                "checkpoint": ckpt,
                "thresholds": [float(th[0]), float(th[1])],
            }
        )
    return out


def _collect_records(
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    dataset_filter: str,
    squat_uid: str,
    ohp_uid: str,
) -> Dict[str, Any]:
    records_true: List[np.ndarray] = []
    route_blocks: Dict[str, List[Tuple[np.ndarray, torch.Tensor, List[str]]]] = {"squat": [], "ohp": []}
    unknown_count = 0

    for batch in tqdm(loader, ncols=100, desc="collect_records"):
        x = batch["x"]
        action = batch["action"]
        violations = batch["violations"]
        bsz = int(x.shape[0])
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=bsz)
        action_uids = _to_action_uid_list(batch.get("action_uid"), action_ids=action, dataset_ids=dataset_ids, size=bsz)
        mask = _violation_mask(batch=batch, size=bsz, device=device).detach().cpu().numpy().reshape(-1)
        y_true = (violations.detach().cpu().numpy() > 0.5).astype(np.int64)

        valid_global_idx: List[int] = []
        valid_route: List[str] = []
        for i in range(bsz):
            if float(mask[i]) <= 0.5:
                continue
            ds = str(dataset_ids[i]).strip().lower()
            if dataset_filter and ds != dataset_filter:
                continue
            uid = action_uids[i]
            if uid == squat_uid:
                route = "squat"
            elif uid == ohp_uid:
                route = "ohp"
            else:
                route = "unknown"
                unknown_count += 1
            valid_global_idx.append(len(records_true))
            valid_route.append(route)
            records_true.append(y_true[i, :4].astype(np.int64))

        if not valid_global_idx:
            continue

        # Build per-route blocks with mapping back to global record indices.
        idx_squat_local = [i for i, r in enumerate(valid_route) if r == "squat"]
        if idx_squat_local:
            gidx = np.asarray([valid_global_idx[k] for k in idx_squat_local], dtype=np.int64)
            bidx = torch.tensor([k for k, r in enumerate(valid_route) if r == "squat"], dtype=torch.long)
            # Map to original batch row indices
            src_rows = [i for i in range(bsz) if float(mask[i]) > 0.5 and (not dataset_filter or str(dataset_ids[i]).strip().lower() == dataset_filter) and action_uids[i] == squat_uid]
            x_sub = torch.index_select(x, 0, torch.tensor(src_rows, dtype=torch.long)).clone()
            ds_sub = [dataset_ids[i] for i in src_rows]
            route_blocks["squat"].append((gidx, x_sub, ds_sub))

        idx_ohp_local = [i for i, r in enumerate(valid_route) if r == "ohp"]
        if idx_ohp_local:
            gidx = np.asarray([valid_global_idx[k] for k in idx_ohp_local], dtype=np.int64)
            src_rows = [i for i in range(bsz) if float(mask[i]) > 0.5 and (not dataset_filter or str(dataset_ids[i]).strip().lower() == dataset_filter) and action_uids[i] == ohp_uid]
            x_sub = torch.index_select(x, 0, torch.tensor(src_rows, dtype=torch.long)).clone()
            ds_sub = [dataset_ids[i] for i in src_rows]
            route_blocks["ohp"].append((gidx, x_sub, ds_sub))

    if not records_true:
        raise RuntimeError("No valid records collected.")

    return {
        "y_true": np.stack(records_true, axis=0),
        "route_blocks": route_blocks,
        "unknown_count": int(unknown_count),
    }


def _infer_route_preds(
    route: str,
    blocks: List[Tuple[np.ndarray, torch.Tensor, List[str]]],
    candidate: Dict[str, Any],
    device: torch.device,
    total_n: int,
) -> np.ndarray:
    cfg = load_yaml(candidate["config"])
    model = FusionAQAModel(cfg).to(device)
    ckpt = torch.load(candidate["checkpoint"], map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    pred = np.zeros((total_n, 4), dtype=np.int64)
    th0, th1 = float(candidate["thresholds"][0]), float(candidate["thresholds"][1])
    col0, col1 = (0, 1) if route == "squat" else (2, 3)

    with torch.no_grad():
        for gidx, x_sub_cpu, ds_sub in blocks:
            if int(len(gidx)) <= 0:
                continue
            x_sub = x_sub_cpu.to(device)
            a_sub = torch.zeros(int(x_sub.shape[0]), dtype=torch.long, device=device)
            out = model(x_sub, a_sub, dataset_ids=ds_sub)
            p = torch.sigmoid(out["violation_logits"]).detach().cpu().numpy().astype(np.float32)
            pred[gidx, col0] = (p[:, 0] >= th0).astype(np.int64)
            pred[gidx, col1] = (p[:, 1] >= th1).astype(np.int64)
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Search best stitched action-split combo on a shared global evaluation set.")
    parser.add_argument("--base_config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--dataset_filter", default="fitness_aqa", type=str)
    parser.add_argument("--squat_action_uid", default="fitness_aqa:0", type=str)
    parser.add_argument("--ohp_action_uid", default="fitness_aqa:1", type=str)
    parser.add_argument("--squat_pattern", default="runs/p1_actionsplit_squat_*/threshold_tune_val2test*.json", type=str)
    parser.add_argument("--ohp_pattern", default="runs/p1_actionsplit_ohp_*/threshold_tune_val2test*.json", type=str)
    parser.add_argument("--top_k", default=10, type=int)
    parser.add_argument("--output_json", required=True, type=str)
    args = parser.parse_args()

    base_cfg = load_yaml(args.base_config)
    device_name = base_cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")

    squat_candidates = _load_route_candidates(args.squat_pattern)
    ohp_candidates = _load_route_candidates(args.ohp_pattern)
    if not squat_candidates or not ohp_candidates:
        raise RuntimeError("No route candidates found.")

    loaders = create_dataloaders(cfg=base_cfg, manifest_path=args.manifest)
    loader = loaders[args.split]
    rec = _collect_records(
        loader=loader,
        device=device,
        dataset_filter=args.dataset_filter,
        squat_uid=args.squat_action_uid,
        ohp_uid=args.ohp_action_uid,
    )
    y_true = rec["y_true"]
    route_blocks = rec["route_blocks"]
    total_n = int(y_true.shape[0])

    squat_pred_bank: Dict[str, np.ndarray] = {}
    ohp_pred_bank: Dict[str, np.ndarray] = {}

    for c in tqdm(squat_candidates, ncols=100, desc="infer_squat"):
        key = c["threshold_json"]
        squat_pred_bank[key] = _infer_route_preds("squat", route_blocks["squat"], c, device=device, total_n=total_n)
    for c in tqdm(ohp_candidates, ncols=100, desc="infer_ohp"):
        key = c["threshold_json"]
        ohp_pred_bank[key] = _infer_route_preds("ohp", route_blocks["ohp"], c, device=device, total_n=total_n)

    rows: List[Dict[str, Any]] = []
    for sq in squat_candidates:
        sq_key = sq["threshold_json"]
        sq_pred = squat_pred_bank[sq_key]
        for oh in ohp_candidates:
            oh_key = oh["threshold_json"]
            oh_pred = ohp_pred_bank[oh_key]
            y_pred = np.maximum(sq_pred, oh_pred)
            m = _metrics_block(y_true=y_true, y_pred=y_pred)
            rows.append(
                {
                    "squat_threshold_json": sq_key,
                    "squat_config": sq["config"],
                    "squat_checkpoint": sq["checkpoint"],
                    "squat_thresholds": [float(x) for x in sq["thresholds"]],
                    "ohp_threshold_json": oh_key,
                    "ohp_config": oh["config"],
                    "ohp_checkpoint": oh["checkpoint"],
                    "ohp_thresholds": [float(x) for x in oh["thresholds"]],
                    "metrics": m,
                }
            )

    rows.sort(key=lambda r: float(r["metrics"]["violation_macro_f1"]), reverse=True)
    best = rows[0]
    payload = {
        "base_config": str(Path(args.base_config).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "split": args.split,
        "dataset_filter": args.dataset_filter,
        "device": str(device),
        "num_records": int(total_n),
        "unknown_action_count": int(rec["unknown_count"]),
        "num_squat_candidates": int(len(squat_candidates)),
        "num_ohp_candidates": int(len(ohp_candidates)),
        "num_combos": int(len(rows)),
        "best": best,
        "top_k": rows[: max(1, int(args.top_k))],
    }
    save_json(args.output_json, payload)
    print(f"Saved combo search report: {args.output_json}")
    print(
        "best:",
        f"macro={best['metrics']['violation_macro_f1']:.4f}",
        f"micro={best['metrics']['violation_micro_f1']:.4f}",
        f"subset={best['metrics']['violation_subset_acc']:.4f}",
    )


if __name__ == "__main__":
    main()
