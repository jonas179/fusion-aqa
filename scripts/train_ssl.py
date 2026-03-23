import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.datasets import create_dataloaders
from fusionaqa.engine.trainer_ssl import pretrain_ssl
from fusionaqa.modeling.model import FusionAQAModel
from fusionaqa.utils.io import load_yaml
from fusionaqa.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="SSL pretraining for FusionAQA")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 42)))

    device_name = cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")

    loaders = create_dataloaders(cfg, args.manifest)
    model = FusionAQAModel(cfg)
    pretrain_ssl(model=model, loader=loaders["train"], cfg=cfg, output_dir=args.output_dir, device=device)


if __name__ == "__main__":
    main()

