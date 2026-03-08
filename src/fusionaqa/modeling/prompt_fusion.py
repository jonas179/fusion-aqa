import torch
import torch.nn as nn


class PromptFusion(nn.Module):
    """
    NAE-inspired prompt-guided fusion:
    action-conditioned prompt tokens attend with temporal tokens.
    """

    def __init__(
        self,
        num_actions: int,
        prompt_tokens: int,
        hidden_dim: int,
        kinematic_prompt_dim: int = 8,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.prompt_tokens = int(prompt_tokens)
        self.hidden_dim = int(hidden_dim)
        self.prompt_bank = nn.Parameter(torch.randn(num_actions, prompt_tokens, hidden_dim) * 0.02)
        self.kinematic_proj = nn.Sequential(
            nn.Linear(kinematic_prompt_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, prompt_tokens * hidden_dim),
        )
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(
        self,
        temporal_tokens: torch.Tensor,
        action_ids: torch.Tensor,
        kinematic_stats: torch.Tensor,
    ) -> torch.Tensor:
        # temporal_tokens: [B, T, D]
        prompts = self.prompt_bank[action_ids]  # [B, P, D]
        dyn = self.kinematic_proj(kinematic_stats).view(-1, self.prompt_tokens, self.hidden_dim)
        prompts = prompts + dyn
        attended, _ = self.attn(query=temporal_tokens, key=prompts, value=prompts)
        h = self.norm(temporal_tokens + attended)
        h2 = self.ffn(h)
        return self.norm(h + h2)
