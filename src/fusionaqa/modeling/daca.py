import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dtw_proxy_distance(x: torch.Tensor, y: torch.Tensor, gamma: float = 0.2) -> torch.Tensor:
    """
    Lightweight differentiable alignment distance proxy.

    This is a symmetric soft-min Chamfer variant that keeps O(T*Tp) complexity
    and avoids heavy dynamic-programming loops.
    """
    g = float(max(1e-4, gamma))
    # [B, T, Tp]
    c = torch.cdist(x, y, p=2).pow(2)
    # Shift by g*log(K) to keep the proxy non-negative and easier to optimize.
    tp = max(1, int(y.shape[1]))
    t = max(1, int(x.shape[1]))
    row_softmin = -g * torch.logsumexp(-c / g, dim=-1) + g * math.log(float(tp))  # [B, T]
    col_softmin = -g * torch.logsumexp(-c / g, dim=-2) + g * math.log(float(t))  # [B, Tp]
    out = 0.5 * (row_softmin.mean(dim=-1) + col_softmin.mean(dim=-1))
    return torch.clamp(out, min=0.0)


class DACA(nn.Module):
    """
    Deviation-Aware Cross-Attention.

    - A_sim branch focuses on similarity alignment.
    - A_dev branch focuses on deviation-enhanced matching via distance logits.
    - gate decides per timestep how much to use each branch.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        tau_init: float = 1.0,
        dev_mode: str = "legacy",
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = int(d_model // n_heads)
        self.dev_mode = str(dev_mode).strip().lower()
        if self.dev_mode not in {"legacy", "residual_diff"}:
            raise ValueError(
                f"Unsupported DACA dev_mode={self.dev_mode}. "
                "Expected one of: legacy | residual_diff"
            )

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.mix_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        gate_hidden = max(16, d_model // 2)
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 3, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        # Stored in log-space for stable positivity constraints.
        self.log_tau = nn.Parameter(torch.tensor(float(tau_init)).clamp_min(1e-3).log())

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, T, D] -> [B, H, T, Dh]
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2).contiguous()

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, H, T, Dh] -> [B, T, D]
        b, h, t, d = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, h * d)

    def forward(self, f_test: torch.Tensor, f_ref: torch.Tensor) -> Dict[str, torch.Tensor]:
        # f_test: [B, T, D], f_ref: [B, Tp, D]
        q = self._split_heads(self.q_proj(f_test))
        k = self._split_heads(self.k_proj(f_ref))
        v = self._split_heads(self.v_proj(f_ref))

        sim_logits = torch.matmul(q, k.transpose(-2, -1)) / (float(self.head_dim) ** 0.5)
        a_sim = torch.softmax(sim_logits, dim=-1)
        aligned_h = torch.matmul(a_sim, v)

        # Distance-aware statistics shared by both dev modes.
        sq_dist = torch.cdist(
            q.reshape(-1, q.shape[-2], q.shape[-1]),
            k.reshape(-1, k.shape[-2], k.shape[-1]),
            p=2,
        ).pow(2)
        sq_dist = sq_dist.view(q.shape[0], q.shape[1], q.shape[2], k.shape[2])
        tau = torch.exp(self.log_tau).clamp(min=0.05, max=10.0)
        if self.dev_mode == "residual_diff":
            # Deviation branch uses feature residual from aligned reference.
            # Keep distance-softmax as diagnostic map (larger distance -> larger weight).
            dev_logits = sq_dist / tau
            a_dev = torch.softmax(dev_logits, dim=-1)
            dev_h = q - aligned_h
        else:
            # Legacy mode: distance-aware attention over reference values.
            dev_logits = -sq_dist / tau
            a_dev = torch.softmax(dev_logits, dim=-1)
            dev_h = torch.matmul(a_dev, v)

        aligned = self._merge_heads(aligned_h)
        dev = self._merge_heads(dev_h)
        gate_in = torch.cat([f_test, aligned, torch.abs(f_test - aligned)], dim=-1)
        gate = torch.sigmoid(self.gate_net(gate_in))  # [B, T, 1]
        mixed = (1.0 - gate) * aligned + gate * dev
        out = self.norm(f_test + self.drop(self.mix_proj(mixed)))

        return {
            "output": out,
            "aligned": aligned,
            "deviation": dev,
            "A_sim": a_sim.mean(dim=1),
            "A_dev": a_dev.mean(dim=1),
            "gate": gate,
            "tau": tau.detach(),
        }
