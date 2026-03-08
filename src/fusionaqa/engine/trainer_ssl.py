from pathlib import Path
from typing import Dict

import torch
from tqdm import tqdm

from fusionaqa.losses.ssl import info_nce_loss


def _augment_view(x: torch.Tensor, noise_std: float = 0.01) -> torch.Tensor:
    noise = torch.randn_like(x) * noise_std
    return x + noise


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
    for epoch in range(1, epochs + 1):
        total = 0.0
        n = 0
        pbar = tqdm(loader, ncols=100, desc=f"ssl {epoch}/{epochs}", leave=False)
        for batch in pbar:
            x = batch["x"].to(device)
            action = batch["action"].to(device)
            x1 = _augment_view(x, 0.01)
            x2 = _augment_view(x, 0.01)

            optimizer.zero_grad(set_to_none=True)
            out1 = model(x1, action)
            out2 = model(x2, action)
            loss = info_nce_loss(out1["ssl_emb"], out2["ssl_emb"], temperature=0.1)
            loss.backward()
            optimizer.step()

            total += float(loss.item())
            n += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        avg = total / max(1, n)
        print(f"[SSL Epoch {epoch:03d}] loss={avg:.4f}")

    torch.save({"model": model.state_dict(), "cfg": cfg}, out / "ssl_last.pt")

