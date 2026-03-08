from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from tqdm import tqdm

from fusionaqa.losses.multi_task import MultiTaskLoss
from fusionaqa.utils.metrics import regression_metrics


def _run_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: MultiTaskLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train: bool,
    score_range: Tuple[float, float],
    grad_clip: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    model.train(train)
    total_loss = 0.0
    n_batches = 0

    y_true = []
    y_pred = []

    score_min, score_max = float(score_range[0]), float(score_range[1])
    score_den = max(1e-6, score_max - score_min)

    pbar = tqdm(loader, ncols=100, desc="train" if train else "eval", leave=False)
    for batch in pbar:
        x = batch["x"].to(device)
        action = batch["action"].to(device)
        score = batch["score"].to(device)
        score_raw = batch["score_raw"].to(device) if "score_raw" in batch else score
        quality_bin = batch["quality_bin"].to(device)
        subgrade_bin = batch["subgrade_bin"].to(device)
        violations = batch["violations"].to(device)
        target_mask = batch.get("target_mask")
        if target_mask is not None:
            target_mask = {k: v.to(device) for k, v in target_mask.items()}

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            outputs = model(x, action)
            loss, logs = loss_fn(
                outputs,
                {
                    "score": score,
                    "quality_bin": quality_bin,
                    "subgrade_bin": subgrade_bin,
                    "violations": violations,
                    "target_mask": target_mask,
                },
            )
            if train:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1
        pred_raw = outputs["score"] * score_den + score_min
        y_true.extend(score_raw.detach().cpu().numpy().tolist())
        y_pred.extend(pred_raw.detach().cpu().numpy().tolist())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    if n_batches == 0:
        return 0.0, {"loss": 0.0, "mae": 0.0, "rmse": 0.0, "pearson": 0.0, "spearman": 0.0}

    metric = regression_metrics(np.array(y_true), np.array(y_pred))
    metric["loss"] = total_loss / max(1, n_batches)
    return metric["loss"], metric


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

    # If uncertainty weighting is enabled, include loss_fn parameters.
    params = list(model.parameters()) + list(loss_fn.parameters())
    optimizer = torch.optim.AdamW(
        params,
        lr=float(cfg["optim"]["lr"]),
        weight_decay=float(cfg["optim"]["weight_decay"]),
    )

    best_score = -1e9
    best_path = output / "best.pt"
    last_path = output / "last.pt"

    epochs = int(cfg["optim"]["epochs"])
    save_by = cfg.get("eval", {}).get("save_best_by", "spearman")
    grad_clip = float(cfg["optim"].get("grad_clip", 0.0))
    score_range = tuple(cfg["data"].get("score_range", [0.0, 1.0]))

    for epoch in range(1, epochs + 1):
        train_loss, train_metric = _run_epoch(
            model=model,
            loader=loaders["train"],
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            train=True,
            score_range=score_range,
            grad_clip=grad_clip,
        )
        _, val_metric = _run_epoch(
            model=model,
            loader=loaders["val"],
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            train=False,
            score_range=score_range,
        )

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_metric['loss']:.4f} "
            f"val_loss={val_metric['loss']:.4f} "
            f"val_spr={val_metric['spearman']:.4f} "
            f"val_prs={val_metric['pearson']:.4f}"
        )

        score = float(val_metric.get(save_by, -1e9))
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "loss_fn": loss_fn.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_metric": val_metric,
            "cfg": cfg,
        }
        torch.save(ckpt, last_path)
        if score > best_score:
            best_score = score
            torch.save(ckpt, best_path)
            print(f"  -> new best checkpoint: {best_path}")
