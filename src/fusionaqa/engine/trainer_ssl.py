from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from tqdm import tqdm

from fusionaqa.losses.ssl import (
    estimate_phase_scalar_from_skeleton,
    info_nce_loss,
    phase_aware_supcon_loss,
)


def _augment_view(x: torch.Tensor, noise_std: float = 0.01, time_mask_ratio: float = 0.0) -> torch.Tensor:
    out = x
    if float(noise_std) > 0.0:
        out = out + torch.randn_like(out) * float(noise_std)
    t = int(out.shape[1])
    if float(time_mask_ratio) > 1e-6 and t > 8:
        max_keep = max(1, int(t * float(time_mask_ratio)))
        keep = int(torch.randint(1, max_keep + 1, (1,), device=out.device).item())
        start_max = max(0, t - keep)
        start = int(torch.randint(0, start_max + 1, (1,), device=out.device).item()) if start_max > 0 else 0
        # Replace a short temporal span with the local starting frame to mimic occlusion/misalignment.
        out = out.clone()
        out[:, start : start + keep] = out[:, start : start + 1]
    return out


def pretrain_ssl(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    cfg: Dict,
    output_dir: str,
    device: torch.device,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model.to(device)
    model.train(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["optim"]["lr"]), weight_decay=float(cfg["optim"]["weight_decay"]))

    epochs = int(cfg["optim"].get("epochs", 10))
    ssl_cfg = cfg.get("training", {}).get("ssl", {})
    noise_std = float(ssl_cfg.get("noise_std", 0.01))
    time_mask_ratio = float(max(0.0, ssl_cfg.get("time_mask_ratio", 0.12)))
    temperature = float(max(1e-4, ssl_cfg.get("temperature", 0.1)))
    info_nce_weight = float(max(0.0, ssl_cfg.get("info_nce_weight", 1.0)))
    enable_phase_aware = bool(ssl_cfg.get("enable_phase_aware", True))
    phase_weight = float(max(0.0, ssl_cfg.get("phase_weight", 0.5)))
    phase_pos_margin = float(max(0.02, ssl_cfg.get("phase_pos_margin", 0.15)))
    phase_ohp_action_ids = ssl_cfg.get("phase_ohp_action_ids", [])

    print(
        "[SSL Config] "
        f"noise_std={noise_std} time_mask_ratio={time_mask_ratio} "
        f"temperature={temperature} info_nce_weight={info_nce_weight} "
        f"enable_phase_aware={enable_phase_aware} phase_weight={phase_weight} "
        f"phase_pos_margin={phase_pos_margin} phase_ohp_action_ids={phase_ohp_action_ids}"
    )

    for epoch in range(1, epochs + 1):
        total = 0.0
        total_nce = 0.0
        total_phase = 0.0
        total_phase_valid = 0.0
        total_phase_pairs = 0.0
        n = 0
        pbar = tqdm(loader, ncols=100, desc=f"ssl {epoch}/{epochs}", leave=False)
        for batch in pbar:
            x = batch["x"].to(device)
            action = batch["action"].to(device)
            x1 = _augment_view(x, noise_std=noise_std, time_mask_ratio=time_mask_ratio)
            x2 = _augment_view(x, noise_std=noise_std, time_mask_ratio=time_mask_ratio)

            optimizer.zero_grad(set_to_none=True)
            out1 = model(x1, action)
            out2 = model(x2, action)

            loss_nce = info_nce_loss(out1["ssl_emb"], out2["ssl_emb"], temperature=temperature)
            loss = info_nce_weight * loss_nce

            loss_phase = loss_nce.new_zeros(())
            phase_valid = 0.0
            phase_pairs = 0.0
            if enable_phase_aware and phase_weight > 0.0:
                phase_scalar = estimate_phase_scalar_from_skeleton(
                    x,
                    action_ids=action,
                    ohp_action_ids=phase_ohp_action_ids,
                )
                emb = F.normalize(0.5 * (out1["ssl_emb"] + out2["ssl_emb"]), dim=-1)
                loss_phase, phase_stats = phase_aware_supcon_loss(
                    embeddings=emb,
                    action_ids=action,
                    phase_scalar=phase_scalar,
                    temperature=temperature,
                    phase_pos_margin=phase_pos_margin,
                )
                loss = loss + phase_weight * loss_phase
                phase_valid = float(phase_stats.get("phase_valid_anchors", 0.0))
                phase_pairs = float(phase_stats.get("phase_positive_pairs", 0.0))

            loss.backward()
            optimizer.step()

            total += float(loss.item())
            total_nce += float(loss_nce.item())
            total_phase += float(loss_phase.item())
            total_phase_valid += phase_valid
            total_phase_pairs += phase_pairs
            n += 1
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                nce=f"{loss_nce.item():.4f}",
                phase=f"{loss_phase.item():.4f}",
            )
        avg = total / max(1, n)
        avg_nce = total_nce / max(1, n)
        avg_phase = total_phase / max(1, n)
        avg_phase_valid = total_phase_valid / max(1, n)
        avg_phase_pairs = total_phase_pairs / max(1, n)
        print(
            f"[SSL Epoch {epoch:03d}] "
            f"loss={avg:.4f} nce={avg_nce:.4f} phase={avg_phase:.4f} "
            f"phase_valid={avg_phase_valid:.2f} phase_pairs={avg_phase_pairs:.2f}"
        )

    torch.save({"model": model.state_dict(), "cfg": cfg, "ssl_cfg": ssl_cfg}, out / "ssl_last.pt")

