import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.datasets import create_dataloaders
from fusionaqa.engine.trainer_aqa import train_aqa
from fusionaqa.modeling.model import FusionAQAModel
from fusionaqa.utils.io import load_yaml
from fusionaqa.utils.seed import seed_everything


def _load_pretrained_if_needed(model: torch.nn.Module, cfg: dict) -> None:
    train_cfg = cfg.get("training", {}) if isinstance(cfg, dict) else {}
    model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}
    ckpt_path = str(
        train_cfg.get("pretrained_path", model_cfg.get("pretrained_path", ""))
    ).strip()
    if not ckpt_path:
        return

    map_loc = torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location=map_loc)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        src_state = ckpt["model"]
    elif isinstance(ckpt, dict):
        src_state = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint format: {ckpt_path}")

    include_prefixes = train_cfg.get("pretrained_include_prefixes", [])
    if isinstance(include_prefixes, (list, tuple)):
        include_prefixes = [str(x).strip() for x in include_prefixes if str(x).strip()]
    else:
        include_prefixes = []

    dst_state = model.state_dict()
    filtered = {}
    skipped_shape = 0
    skipped_prefix = 0
    for k, v in src_state.items():
        if include_prefixes and not any(k.startswith(p) for p in include_prefixes):
            skipped_prefix += 1
            continue
        if k not in dst_state:
            continue
        if tuple(dst_state[k].shape) != tuple(v.shape):
            skipped_shape += 1
            continue
        filtered[k] = v

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(
        "[pretrained] loaded "
        f"{len(filtered)} tensors from {ckpt_path}; "
        f"skipped_prefix={skipped_prefix}, skipped_shape={skipped_shape}, "
        f"missing_after_load={len(missing)}, unexpected_after_load={len(unexpected)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FusionAQA")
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
    _load_pretrained_if_needed(model=model, cfg=cfg)
    train_aqa(model=model, loaders=loaders, cfg=cfg, output_dir=args.output_dir, device=device)


if __name__ == "__main__":
    main()

