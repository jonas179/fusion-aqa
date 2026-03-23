#!/usr/bin/env python3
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


def _load_threshold(path: str) -> float:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    vals = payload.get("thresholds", [])
    if isinstance(vals, list) and len(vals) > 0:
        try:
            return float(vals[0])
        except Exception:
            return 0.5
    return 0.5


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


def _run_route(
    model: torch.nn.Module,
    model2: torch.nn.Module,
    blend_alpha: float,
    x: torch.Tensor,
    dataset_ids: List[str],
    idx_list: List[int],
    threshold: float,
    class_index: int,
    device: torch.device,
) -> np.ndarray:
    if not idx_list:
        return np.zeros((0,), dtype=np.int64)
    idx = torch.tensor(idx_list, dtype=torch.long, device=device)
    x_sub = torch.index_select(x, 0, idx)
    a_sub = torch.zeros(len(idx_list), dtype=torch.long, device=device)
    ds_sub = [dataset_ids[i] for i in idx_list]
    out = model(x_sub, a_sub, dataset_ids=ds_sub)
    p = torch.sigmoid(out["violation_logits"]).detach().cpu().numpy().astype(np.float32)
    cls = int(class_index)
    if p.ndim < 2:
        return np.zeros((len(idx_list),), dtype=np.int64)
    cls = max(0, min(cls, p.shape[1] - 1))
    p = p[:, cls]
    if model2 is not None:
        out2 = model2(x_sub, a_sub, dataset_ids=ds_sub)
        p2 = torch.sigmoid(out2["violation_logits"]).detach().cpu().numpy().astype(np.float32)
        if p2.ndim >= 2:
            cls2 = max(0, min(cls, p2.shape[1] - 1))
            p2 = p2[:, cls2]
            alpha = float(np.clip(blend_alpha, 0.0, 1.0))
            p = alpha * p + (1.0 - alpha) * p2
    return (p >= float(threshold)).astype(np.int64)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate stitched global metrics from 4 single-error experts.")
    parser.add_argument("--base_config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--dataset_filter", default="fitness_aqa", type=str)

    parser.add_argument("--kie_config", required=True, type=str)
    parser.add_argument("--kie_checkpoint", required=True, type=str)
    parser.add_argument("--kie_threshold_json", required=True, type=str)
    parser.add_argument("--kie_action_uid", default="fitness_aqa:0", type=str)
    parser.add_argument("--kie_class_index", default=0, type=int)
    parser.add_argument("--kie_config2", default="", type=str)
    parser.add_argument("--kie_checkpoint2", default="", type=str)
    parser.add_argument("--kie_blend_alpha", default=1.0, type=float)

    parser.add_argument("--kfe_config", required=True, type=str)
    parser.add_argument("--kfe_checkpoint", required=True, type=str)
    parser.add_argument("--kfe_threshold_json", required=True, type=str)
    parser.add_argument("--kfe_action_uid", default="fitness_aqa:0", type=str)
    parser.add_argument("--kfe_class_index", default=0, type=int)
    parser.add_argument("--kfe_config2", default="", type=str)
    parser.add_argument("--kfe_checkpoint2", default="", type=str)
    parser.add_argument("--kfe_blend_alpha", default=1.0, type=float)

    parser.add_argument("--elbows_config", required=True, type=str)
    parser.add_argument("--elbows_checkpoint", required=True, type=str)
    parser.add_argument("--elbows_threshold_json", required=True, type=str)
    parser.add_argument("--elbows_action_uid", default="fitness_aqa:1", type=str)
    parser.add_argument("--elbows_class_index", default=0, type=int)
    parser.add_argument("--elbows_config2", default="", type=str)
    parser.add_argument("--elbows_checkpoint2", default="", type=str)
    parser.add_argument("--elbows_blend_alpha", default=1.0, type=float)

    parser.add_argument("--knees_config", required=True, type=str)
    parser.add_argument("--knees_checkpoint", required=True, type=str)
    parser.add_argument("--knees_threshold_json", required=True, type=str)
    parser.add_argument("--knees_action_uid", default="fitness_aqa:1", type=str)
    parser.add_argument("--knees_class_index", default=0, type=int)
    parser.add_argument("--knees_config2", default="", type=str)
    parser.add_argument("--knees_checkpoint2", default="", type=str)
    parser.add_argument("--knees_blend_alpha", default=1.0, type=float)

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

    m_kie = _load_model(args.kie_config, args.kie_checkpoint, device=device)
    m_kfe = _load_model(args.kfe_config, args.kfe_checkpoint, device=device)
    m_elbows = _load_model(args.elbows_config, args.elbows_checkpoint, device=device)
    m_knees = _load_model(args.knees_config, args.knees_checkpoint, device=device)
    m_kie_2 = _load_model(args.kie_config2, args.kie_checkpoint2, device=device) if args.kie_config2 and args.kie_checkpoint2 else None
    m_kfe_2 = _load_model(args.kfe_config2, args.kfe_checkpoint2, device=device) if args.kfe_config2 and args.kfe_checkpoint2 else None
    m_elbows_2 = _load_model(args.elbows_config2, args.elbows_checkpoint2, device=device) if args.elbows_config2 and args.elbows_checkpoint2 else None
    m_knees_2 = _load_model(args.knees_config2, args.knees_checkpoint2, device=device) if args.knees_config2 and args.knees_checkpoint2 else None

    th_kie = _load_threshold(args.kie_threshold_json)
    th_kfe = _load_threshold(args.kfe_threshold_json)
    th_elbows = _load_threshold(args.elbows_threshold_json)
    th_knees = _load_threshold(args.knees_threshold_json)

    y_true_all: List[np.ndarray] = []
    y_pred_all: List[np.ndarray] = []
    action_group_all: List[str] = []
    unknown_action_count = 0

    for batch in tqdm(loader, ncols=100, desc="errorwise_stitch_eval"):
        x = batch["x"].to(device)
        action = batch["action"].to(device)
        bsz = int(x.shape[0])
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=bsz)
        action_uids = _to_action_uid_list(batch.get("action_uid"), action_ids=action, dataset_ids=dataset_ids, size=bsz)
        mask = _violation_mask(batch=batch, size=bsz, device=device).detach().cpu().numpy().reshape(-1)
        y_true = (batch["violations"].detach().cpu().numpy() > 0.5).astype(np.int64)

        pred = np.zeros((bsz, 4), dtype=np.int64)

        idx_kie = [i for i, uid in enumerate(action_uids) if uid == args.kie_action_uid]
        idx_kfe = [i for i, uid in enumerate(action_uids) if uid == args.kfe_action_uid]
        idx_elbows = [i for i, uid in enumerate(action_uids) if uid == args.elbows_action_uid]
        idx_knees = [i for i, uid in enumerate(action_uids) if uid == args.knees_action_uid]

        if idx_kie:
            pred[np.asarray(idx_kie), 0] = _run_route(
                m_kie,
                m_kie_2,
                args.kie_blend_alpha,
                x,
                dataset_ids,
                idx_kie,
                th_kie,
                args.kie_class_index,
                device=device,
            )
        if idx_kfe:
            pred[np.asarray(idx_kfe), 1] = _run_route(
                m_kfe,
                m_kfe_2,
                args.kfe_blend_alpha,
                x,
                dataset_ids,
                idx_kfe,
                th_kfe,
                args.kfe_class_index,
                device=device,
            )
        if idx_elbows:
            pred[np.asarray(idx_elbows), 2] = _run_route(
                m_elbows,
                m_elbows_2,
                args.elbows_blend_alpha,
                x,
                dataset_ids,
                idx_elbows,
                th_elbows,
                args.elbows_class_index,
                device=device,
            )
        if idx_knees:
            pred[np.asarray(idx_knees), 3] = _run_route(
                m_knees,
                m_knees_2,
                args.knees_blend_alpha,
                x,
                dataset_ids,
                idx_knees,
                th_knees,
                args.knees_class_index,
                device=device,
            )

        covered = set(idx_kie) | set(idx_kfe) | set(idx_elbows) | set(idx_knees)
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
        raise RuntimeError("No valid samples collected for stitched evaluation.")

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
        "thresholds": {
            "kie": float(th_kie),
            "kfe": float(th_kfe),
            "elbows": float(th_elbows),
            "knees": float(th_knees),
        },
        "num_samples": int(y_true_arr.shape[0]),
        "unknown_action_count": int(unknown_action_count),
        "overall": overall,
        "by_action": by_action,
    }
    save_json(args.output_json, payload)
    print(f"Saved stitched report: {args.output_json}")
    print(
        "overall detect: "
        f"acc={overall['violation_acc']:.4f} f1={overall['violation_f1']:.4f} "
        f"macro={overall['violation_macro_f1']:.4f} micro={overall['violation_micro_f1']:.4f} "
        f"subset={overall['violation_subset_acc']:.4f}"
    )


if __name__ == "__main__":
    main()
