from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from fusionaqa.modeling.backbone import GraphTemporalEncoder
from fusionaqa.modeling.graph import build_adjacency
from fusionaqa.modeling.heads import CoarseToFineHead, ViolationHead
from fusionaqa.modeling.prompt_fusion import PromptFusion


class FusionAQAModel(nn.Module):
    def __init__(self, cfg: Dict) -> None:
        super().__init__()
        data_cfg = cfg["data"]
        model_cfg = cfg["model"]

        self.num_bins = int(data_cfg["num_quality_bins"])
        self.num_actions = int(model_cfg["num_actions"])
        num_violations = len(data_cfg.get("violation_classes", ["generic_incorrect"]))
        joints = int(data_cfg["joints"])
        input_dim = int(data_cfg["input_dim"])
        hidden_dim = int(model_cfg["hidden_dim"])

        adjacency = build_adjacency(joints)
        self.encoder = GraphTemporalEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=int(model_cfg["num_layers"]),
            adjacency=adjacency,
            dropout=float(model_cfg.get("dropout", 0.1)),
            use_variational_bottleneck=bool(model_cfg.get("use_variational_bottleneck", True)),
        )
        self.prompt_fusion = PromptFusion(
            num_actions=self.num_actions,
            prompt_tokens=int(model_cfg["prompt_tokens"]),
            hidden_dim=hidden_dim,
            kinematic_prompt_dim=int(model_cfg.get("kinematic_prompt_dim", 8)),
            num_heads=int(model_cfg.get("prompt_heads", 4)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
        self.coarse_fine = CoarseToFineHead(
            hidden_dim=hidden_dim,
            num_bins=self.num_bins,
            num_subgrades=int(model_cfg.get("num_subgrades", 21)),
        )
        self.violation = ViolationHead(hidden_dim=hidden_dim, num_violations=num_violations)

        self.ssl_projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.merge = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    @staticmethod
    def _kinematic_stats(x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C]
        vel = x[:, 1:] - x[:, :-1]  # [B, T-1, J, C]
        acc = vel[:, 1:] - vel[:, :-1] if vel.shape[1] > 1 else torch.zeros_like(vel[:, :1])
        speed = torch.linalg.norm(vel, dim=-1)
        accel = torch.linalg.norm(acc, dim=-1)

        x_range = x[..., 0].amax(dim=(1, 2)) - x[..., 0].amin(dim=(1, 2))
        y_range = x[..., 1].amax(dim=(1, 2)) - x[..., 1].amin(dim=(1, 2))
        z_range = x[..., 2].amax(dim=(1, 2)) - x[..., 2].amin(dim=(1, 2))

        stats = torch.stack(
            [
                speed.mean(dim=(1, 2)),
                speed.std(dim=(1, 2)),
                accel.mean(dim=(1, 2)),
                accel.std(dim=(1, 2)),
                y_range,
                x_range,
                z_range,
                torch.linalg.norm(x.mean(dim=1), dim=-1).mean(dim=1),  # postural dispersion proxy
            ],
            dim=1,
        )
        return stats

    def forward(self, x: torch.Tensor, action_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        if torch.any(action_ids < 0) or torch.any(action_ids >= self.num_actions):
            raise ValueError(f"action_ids out of range [0, {self.num_actions - 1}]")

        temporal_tokens, pooled_or_z, mu, logvar = self.encoder(x)
        kinematic_stats = self._kinematic_stats(x)
        fused = self.prompt_fusion(temporal_tokens, action_ids, kinematic_stats=kinematic_stats)
        pooled = fused.mean(dim=1)

        # Merge VIB latent only when the variational branch is active.
        if mu is not None and logvar is not None:
            pooled = self.merge(torch.cat([pooled, pooled_or_z], dim=-1))

        coarse_logits, subgrade_logits, score = self.coarse_fine(pooled)
        violation_logits = self.violation(pooled)

        ssl_emb = F.normalize(self.ssl_projector(pooled), dim=-1)

        return {
            "coarse_logits": coarse_logits,
            "subgrade_logits": subgrade_logits,
            "score": score,
            "violation_logits": violation_logits,
            "ssl_emb": ssl_emb,
            "mu": mu,
            "logvar": logvar,
        }
