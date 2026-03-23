from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhaseHead(nn.Module):
    """
    Predict coarse movement phase from temporal tokens.

    Input:
      temporal_tokens: [B, T, D]
    Output:
      phase_logits: [B, K]
      attention: [B, T]
      pooled: [B, D]
    """

    def __init__(self, hidden_dim: int, num_phases: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if int(num_phases) <= 1:
            raise ValueError("num_phases must be > 1")
        self.hidden_dim = int(hidden_dim)
        self.num_phases = int(num_phases)
        self.dropout = float(dropout)

        mid = max(16, self.hidden_dim // 2)
        self.attn = nn.Sequential(
            nn.Linear(self.hidden_dim, mid),
            nn.GELU(),
            nn.Linear(mid, 1),
        )
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.cls = nn.Linear(self.hidden_dim, self.num_phases)

    def forward(self, temporal_tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        if temporal_tokens.ndim != 3:
            raise ValueError(f"Expected temporal_tokens [B, T, D], got {tuple(temporal_tokens.shape)}")

        # Learn a temporal importance distribution to pool phase evidence.
        attn_logits = self.attn(temporal_tokens).squeeze(-1)  # [B, T]
        attention = F.softmax(attn_logits, dim=1)
        pooled = torch.einsum("bt,btd->bd", attention, temporal_tokens)
        pooled = self.norm(pooled)
        pooled = F.dropout(pooled, p=self.dropout, training=self.training)
        phase_logits = self.cls(pooled)
        return {
            "phase_logits": phase_logits,
            "phase_attention": attention,
            "phase_feature": pooled,
        }
