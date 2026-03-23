from typing import Dict

import torch
import torch.nn as nn


class FactorHead(nn.Module):
    """
    Predict continuous latent factors for explainable sub-dimensions.

    Input:
      pooled_feature: [B, D]
    Output:
      factor_scores: [B, F]
    """

    def __init__(self, hidden_dim: int, factor_dim: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        if int(factor_dim) <= 0:
            raise ValueError("factor_dim must be > 0")
        self.hidden_dim = int(hidden_dim)
        self.factor_dim = int(factor_dim)
        self.dropout = float(dropout)

        mid = max(32, self.hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.hidden_dim, mid),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(mid, self.factor_dim),
        )

    def forward(self, pooled_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        if pooled_feature.ndim != 2:
            raise ValueError(f"Expected pooled_feature [B, D], got {tuple(pooled_feature.shape)}")
        factor_scores = self.net(pooled_feature)
        return {
            "factor_scores": factor_scores,
        }

