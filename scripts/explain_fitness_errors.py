import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.datasets import create_dataloaders
from fusionaqa.modeling.model import FusionAQAModel
from fusionaqa.utils.io import load_yaml
from fusionaqa.utils.seed import seed_everything


def _to_dataset_list(raw_dataset_ids: Any, size: int) -> List[str]:
    if isinstance(raw_dataset_ids, (list, tuple)):
        out = [str(x) for x in raw_dataset_ids]
    else:
        out = []
    if len(out) < size:
        out.extend(["unknown"] * (size - len(out)))
    return out[:size]


def _topk_from_scores(scores: np.ndarray, k: int) -> List[Dict[str, float]]:
    if scores.size == 0:
        return []
    k = int(max(1, min(k, scores.size)))
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    out = []
    for i in idx.tolist():
        out.append({"index": int(i), "score": float(scores[i])})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fitness error attribution with gradient saliency.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], type=str)
    parser.add_argument("--output_json", required=True, type=str)
    parser.add_argument("--max_samples", default=100, type=int)
    parser.add_argument("--topk_joints", default=5, type=int)
    parser.add_argument("--topk_frames", default=10, type=int)
    parser.add_argument("--prob_threshold", default=0.5, type=float)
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
    model.eval()

    violation_classes = list(cfg.get("data", {}).get("violation_classes", []))
    if not violation_classes:
        violation_classes = [f"class_{i}" for i in range(1)]

    records: List[Dict[str, Any]] = []
    split_loader = loaders[args.split]
    processed = 0

    for batch in split_loader:
        x = batch["x"].to(device)
        action = batch["action"].to(device)
        dataset_ids = _to_dataset_list(batch.get("dataset_id"), size=int(x.shape[0]))
        sample_ids = batch.get("sample_id", [])

        for i in range(int(x.shape[0])):
            if processed >= int(max(1, args.max_samples)):
                break

            if i < len(dataset_ids) and str(dataset_ids[i]).strip().lower() != "fitness_aqa":
                continue

            xi = x[i : i + 1].clone().detach().requires_grad_(True)
            ai = action[i : i + 1]
            dsi = [str(dataset_ids[i])]

            model.zero_grad(set_to_none=True)
            out = model(xi, ai, dataset_ids=dsi)
            logits = out["violation_logits"][0]
            probs = torch.sigmoid(logits).detach().cpu().numpy()

            pred_idx = np.where(probs >= float(args.prob_threshold))[0].tolist()
            if not pred_idx:
                pred_idx = [int(np.argmax(probs))]

            # Sum selected logits to obtain a single scalar target for saliency.
            target = logits[pred_idx].sum()
            target.backward()

            grad = xi.grad.detach().cpu().numpy()[0]  # [T, J, C]
            sal = np.abs(grad).sum(axis=-1)  # [T, J]
            joint_scores = sal.mean(axis=0) if sal.ndim == 2 else np.array([], dtype=np.float32)
            frame_scores = sal.mean(axis=1) if sal.ndim == 2 else np.array([], dtype=np.float32)

            true_multi = batch["violations"][i].detach().cpu().numpy()
            true_idx = np.where(true_multi > 0.5)[0].tolist()

            sid = str(sample_ids[i]) if isinstance(sample_ids, (list, tuple)) and i < len(sample_ids) else f"sample_{processed}"
            rec = {
                "sample_id": sid,
                "dataset_id": str(dataset_ids[i]),
                "action": int(ai.item()),
                "pred_violation_indices": [int(j) for j in pred_idx],
                "pred_violation_labels": [violation_classes[j] for j in pred_idx if j < len(violation_classes)],
                "pred_violation_probs": {violation_classes[j] if j < len(violation_classes) else str(j): float(probs[j]) for j in pred_idx},
                "true_violation_indices": [int(j) for j in true_idx],
                "true_violation_labels": [violation_classes[j] for j in true_idx if j < len(violation_classes)],
                "top_joints": _topk_from_scores(joint_scores, k=int(args.topk_joints)),
                "top_frames": _topk_from_scores(frame_scores, k=int(args.topk_frames)),
            }
            records.append(rec)
            processed += 1

        if processed >= int(max(1, args.max_samples)):
            break

    out_path = Path(args.output_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": str(Path(args.config).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "split": args.split,
        "num_records": len(records),
        "violation_classes": violation_classes,
        "records": records,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved attribution report: {out_path}")
    print(f"Records: {len(records)}")


if __name__ == "__main__":
    main()
