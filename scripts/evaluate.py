import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.datasets import create_dataloaders
from fusionaqa.modeling.model import FusionAQAModel
from fusionaqa.utils.io import load_yaml
from fusionaqa.utils.metrics import regression_metrics


@torch.no_grad()
def run_eval(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    score_range,
):
    model.eval()
    score_min, score_max = float(score_range[0]), float(score_range[1])
    score_den = max(1e-6, score_max - score_min)
    y_true = []
    y_pred = []
    for batch in tqdm(loader, ncols=100, desc="test"):
        x = batch["x"].to(device)
        action = batch["action"].to(device)
        score = batch["score_raw"].to(device) if "score_raw" in batch else batch["score"].to(device)
        out = model(x, action)
        y_true.extend(score.cpu().numpy().tolist())
        y_pred.extend((out["score"] * score_den + score_min).cpu().numpy().tolist())
    return regression_metrics(np.array(y_true), np.array(y_pred))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FusionAQA checkpoint")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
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
    metrics = run_eval(model, loaders["test"], device, score_range=score_range)
    print("Test metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.6f}")


if __name__ == "__main__":
    main()
