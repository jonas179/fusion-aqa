import argparse
import copy
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.datasets import create_dataloaders
from fusionaqa.engine.trainer_aqa import train_aqa
from fusionaqa.modeling.model import FusionAQAModel
from fusionaqa.utils.io import load_yaml, save_jsonl
from fusionaqa.utils.seed import seed_everything


def _make_sequence(score: float, t: int = 120, j: int = 22) -> np.ndarray:
    # Synthetic skeleton-like motion: better scores have smoother signals.
    time = np.linspace(0.0, 2.0 * math.pi, t, dtype=np.float32)
    base = np.zeros((t, j, 3), dtype=np.float32)
    amp = 0.4 + 0.2 * score
    noise_scale = 0.06 * (1.0 - score)
    for joint in range(j):
        phase = 0.1 * joint
        base[:, joint, 0] = amp * np.sin(time + phase)
        base[:, joint, 1] = amp * np.cos(time + phase)
        base[:, joint, 2] = 0.5 * amp * np.sin(2.0 * time + phase)
    noise = np.random.normal(0.0, noise_scale, size=base.shape).astype(np.float32)
    return base + noise


def _build_demo_dataset(work_dir: Path, n: int = 96) -> str:
    data_dir = work_dir / "demo_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        score = random.uniform(0.1, 0.95)
        action = random.randint(0, 9)
        seq = _make_sequence(score=score, t=120, j=22)
        path = data_dir / f"sample_{i:04d}.npy"
        np.save(path, seq)
        if i < int(0.7 * n):
            split = "train"
        elif i < int(0.85 * n):
            split = "val"
        else:
            split = "test"
        rows.append(
            {
                "sample_id": f"sample_{i:04d}",
                "path": str(path),
                "action": action,
                "score": float(score),
                "split": split,
                "quality_bin": min(4, int(score * 5)),
                "violations": [1 if score < 0.45 else 0],
                "dataset": "demo_synthetic",
            }
        )
    manifest = work_dir / "demo_manifest.jsonl"
    save_jsonl(str(manifest), rows)
    return str(manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description="FusionAQA runnable demo with synthetic data")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"), type=str)
    parser.add_argument("--output_dir", default=str(ROOT / "runs" / "demo"), type=str)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    cfg = copy.deepcopy(cfg)
    cfg["optim"]["epochs"] = 2
    cfg["data"]["batch_size"] = 8
    cfg["device"] = "cpu"

    seed_everything(int(cfg.get("seed", 42)))
    manifest = _build_demo_dataset(Path(args.output_dir), n=96)
    loaders = create_dataloaders(cfg, manifest)

    model = FusionAQAModel(cfg)
    train_aqa(
        model=model,
        loaders=loaders,
        cfg=cfg,
        output_dir=args.output_dir,
        device=torch.device("cpu"),
    )
    print(f"Demo finished. Checkpoints saved in: {args.output_dir}")


if __name__ == "__main__":
    main()

