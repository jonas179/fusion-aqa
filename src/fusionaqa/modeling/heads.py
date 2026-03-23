from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_simplex_like_prototypes(num_vectors: int, dim: int) -> torch.Tensor:
    eye = torch.eye(num_vectors)
    centered = eye - torch.ones(num_vectors, num_vectors) / float(num_vectors)
    u, _, _ = torch.linalg.svd(centered, full_matrices=False)
    rank = min(num_vectors - 1, dim)
    base = u[:, :rank]
    if dim > rank:
        pad = torch.zeros(num_vectors, dim - rank)
        base = torch.cat([base, pad], dim=1)
    return F.normalize(base, dim=-1)


class CoarseToFineHead(nn.Module):
    """
    Prototype-driven coarse-to-fine scoring head.

    - Coarse branch: cosine similarity to learnable quality prototypes.
    - Fine branch: sub-grade distribution over fixed anchors + small residual correction.
    """

    def __init__(self, hidden_dim: int, num_bins: int, num_subgrades: int = 21) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.num_subgrades = int(num_subgrades)

        self.coarse_prototypes = nn.Parameter(torch.randn(num_bins, hidden_dim))
        self.logit_scale_coarse = nn.Parameter(torch.tensor(2.3025851))  # ln(10)

        # Fixed simplex-like anchors are close to ETF-style prototype geometry.
        sub_proto = _build_simplex_like_prototypes(self.num_subgrades, hidden_dim)
        self.register_buffer("subgrade_prototypes", sub_proto)
        self.register_buffer("subgrade_anchors", torch.linspace(0.0, 1.0, self.num_subgrades))
        self.logit_scale_subgrade = nn.Parameter(torch.tensor(2.3025851))  # ln(10)

        self.delta = nn.Sequential(
            nn.Linear(hidden_dim + num_bins, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled_n = F.normalize(pooled, dim=-1)

        coarse_proto = F.normalize(self.coarse_prototypes, dim=-1)
        coarse_logits = torch.matmul(pooled_n, coarse_proto.t()) * self.logit_scale_coarse.exp().clamp(max=100.0)
        coarse_probs = F.softmax(coarse_logits, dim=-1)

        sub_logits = torch.matmul(pooled_n, self.subgrade_prototypes.t()) * self.logit_scale_subgrade.exp().clamp(max=100.0)
        sub_probs = F.softmax(sub_logits, dim=-1)
        score_anchor = torch.sum(sub_probs * self.subgrade_anchors.unsqueeze(0), dim=-1)

        # Residual correction keeps score smooth while preserving prototype interpretation.
        delta = 0.1 * torch.tanh(self.delta(torch.cat([pooled, coarse_probs], dim=-1)).squeeze(-1))
        score = torch.clamp(score_anchor + delta, 0.0, 1.0)
        return coarse_logits, sub_logits, score


class DirectScoreHead(nn.Module):
    """
    Lightweight direct-regression head for S2-core ablations.

    Keeps coarse/subgrade logits for compatibility while predicting score
    directly from latent features (optionally with kinematic aux stats).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_bins: int,
        num_subgrades: int = 21,
        base_dim: Optional[int] = None,
        aux_dim: int = 0,
        dropout: float = 0.1,
        linear_only: bool = False,
        output_activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        if base_dim is None:
            base_dim = int(hidden_dim)
        self.base_dim = int(max(0, int(base_dim)))
        self.aux_dim = int(max(0, int(aux_dim)))
        self.in_dim = int(self.base_dim + self.aux_dim)
        if self.in_dim <= 0:
            raise ValueError("DirectScoreHead requires in_dim > 0")
        self.output_activation = str(output_activation).strip().lower()
        self.coarse = nn.Linear(self.in_dim, int(num_bins))
        self.subgrade = nn.Linear(self.in_dim, int(num_subgrades))
        if bool(linear_only):
            self.regressor = nn.Linear(self.in_dim, 1)
        else:
            self.regressor = nn.Sequential(
                nn.Linear(self.in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

    def forward(
        self,
        pooled: Optional[torch.Tensor] = None,
        aux: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parts = []
        if pooled is not None:
            parts.append(pooled)
        if aux is not None:
            parts.append(aux)
        if not parts:
            raise ValueError("DirectScoreHead.forward expects pooled and/or aux input.")
        x = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        coarse_logits = self.coarse(x)
        sub_logits = self.subgrade(x)
        raw = self.regressor(x).squeeze(-1)
        if self.output_activation == "identity":
            score = torch.clamp(raw, 0.0, 1.0)
        elif self.output_activation == "tanh":
            score = 0.5 * (torch.tanh(raw) + 1.0)
        else:
            score = torch.sigmoid(raw)
        return coarse_logits, sub_logits, score


class ViolationHead(nn.Module):
    def __init__(self, hidden_dim: int, num_violations: int) -> None:
        super().__init__()
        self.fc = nn.Linear(hidden_dim, num_violations)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.fc(pooled)
