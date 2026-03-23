from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvBlock(nn.Module):
    def __init__(self, dim: int, adjacency: torch.Tensor, dropout: float) -> None:
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, D]
        msg = torch.einsum("btjd,jk->btkd", x, self.adjacency)
        out = self.proj(msg)
        out = self.drop(out)
        return self.norm(out + x)


class TemporalConvBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=5, padding=2)
        self.bn = nn.BatchNorm1d(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, D]
        b, t, j, d = x.shape
        # Apply temporal convolution per joint.
        y = x.permute(0, 2, 3, 1).reshape(b * j, d, t)  # [B*J, D, T]
        y = self.conv(y)
        y = self.bn(y)
        y = F.gelu(y)
        y = self.drop(y)
        y = y.reshape(b, j, d, t).permute(0, 3, 1, 2)  # [B, T, J, D]
        return y + x


class GraphTemporalEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        adjacency: torch.Tensor,
        dropout: float = 0.1,
        use_variational_bottleneck: bool = True,
    ) -> None:
        super().__init__()
        self.input = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        GraphConvBlock(hidden_dim, adjacency=adjacency, dropout=dropout),
                        TemporalConvBlock(hidden_dim, dropout=dropout),
                    ]
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.use_variational_bottleneck = use_variational_bottleneck
        if use_variational_bottleneck:
            self.mu = nn.Linear(hidden_dim, hidden_dim)
            self.logvar = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        # x: [B, T, J, C]
        h = self.input(x)
        for g, t in self.layers:
            h = g(h)
            h = t(h)
        h = self.out_norm(h)

        temporal_tokens = h.mean(dim=2)  # [B, T, D]
        pooled = temporal_tokens.mean(dim=1)  # [B, D]

        if not self.use_variational_bottleneck:
            return temporal_tokens, pooled, None, None

        mu = self.mu(pooled)
        logvar = self.logvar(pooled).clamp(min=-10.0, max=10.0)
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            # Use deterministic latent in eval/inference for reproducible metrics.
            z = mu
        return temporal_tokens, z, mu, logvar
