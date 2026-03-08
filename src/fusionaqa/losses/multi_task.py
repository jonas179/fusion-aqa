from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor, device: torch.device) -> torch.Tensor:
    if mu is None or logvar is None:
        return torch.zeros((), device=device)
    return 0.5 * torch.mean(torch.exp(logvar) + mu * mu - 1.0 - logvar)


def pairwise_rank_loss(pred: torch.Tensor, target: torch.Tensor, margin: float = 0.1) -> torch.Tensor:
    # Ranking consistency for coarse relative ordering in batch.
    diff_pred = pred.unsqueeze(1) - pred.unsqueeze(0)
    diff_target = target.unsqueeze(1) - target.unsqueeze(0)
    sign = torch.sign(diff_target)
    mask = sign != 0
    if mask.sum() == 0:
        return pred.new_tensor(0.0)
    violation = margin - sign * diff_pred
    loss = torch.clamp(violation, min=0.0)
    return loss[mask].mean()


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    denom = mask.sum().clamp_min(1e-6)
    return (value * mask).sum() / denom


class MultiTaskLoss(nn.Module):
    def __init__(self, cfg: Dict) -> None:
        super().__init__()
        loss_cfg = cfg["loss"]
        self.num_bins = int(cfg["data"]["num_quality_bins"])
        self.num_subgrades = int(cfg["model"].get("num_subgrades", 21))
        self.rank_margin = float(loss_cfg.get("rank_margin", 0.1))
        self.kl_weight = float(loss_cfg.get("kl_weight", 0.001))
        self.subgrade_weight = float(loss_cfg.get("subgrade_weight", 0.5))
        self.cf_consistency_weight = float(loss_cfg.get("coarse_fine_consistency_weight", 0.2))

        map_idx = torch.linspace(0, self.num_bins - 1, self.num_subgrades).round().long()
        self.register_buffer("subgrade_to_bin", torch.clamp(map_idx, 0, self.num_bins - 1))

        self.weights = {
            "coarse": float(loss_cfg.get("coarse_weight", 1.0)),
            "fine": float(loss_cfg.get("fine_weight", 1.0)),
            "subgrade": self.subgrade_weight,
            "violation": float(loss_cfg.get("violation_weight", 1.0)),
            "rank": 1.0,
            "consistency": self.cf_consistency_weight,
            "kl": self.kl_weight,
        }
        self.use_uncertainty = bool(loss_cfg.get("use_uncertainty_weighting", True))
        if self.use_uncertainty:
            self.log_vars = nn.ParameterDict(
                {
                    "coarse": nn.Parameter(torch.zeros(1)),
                    "fine": nn.Parameter(torch.zeros(1)),
                    "subgrade": nn.Parameter(torch.zeros(1)),
                    "violation": nn.Parameter(torch.zeros(1)),
                    "rank": nn.Parameter(torch.zeros(1)),
                    "consistency": nn.Parameter(torch.zeros(1)),
                    "kl": nn.Parameter(torch.zeros(1)),
                }
            )

    def _apply_weight(self, name: str, raw_loss: torch.Tensor) -> torch.Tensor:
        scaled = self.weights[name] * raw_loss
        if not self.use_uncertainty:
            return scaled
        log_var = self.log_vars[name]
        precision = torch.exp(-log_var)
        return precision * scaled + log_var

    @staticmethod
    def _get_mask(batch: Dict[str, torch.Tensor], key: str, fallback_key: str, device: torch.device, size: int) -> torch.Tensor:
        target_mask = batch.get("target_mask")
        if target_mask is None:
            return torch.ones(size, device=device)
        if key in target_mask:
            return target_mask[key].float().to(device)
        if fallback_key in target_mask:
            return target_mask[fallback_key].float().to(device)
        return torch.ones(size, device=device)

    def forward(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        coarse_logits = outputs["coarse_logits"]
        subgrade_logits = outputs["subgrade_logits"]
        score_pred = outputs["score"]
        violation_logits = outputs["violation_logits"]
        mu = outputs.get("mu")
        logvar = outputs.get("logvar")

        coarse_target = batch["quality_bin"]
        subgrade_target = batch["subgrade_bin"]
        score_target = batch["score"]
        violation_target = batch["violations"]
        bsz = int(score_target.shape[0])
        score_mask = self._get_mask(batch, "score", "fine", device=score_pred.device, size=bsz)
        coarse_mask = self._get_mask(batch, "quality_bin", "coarse", device=score_pred.device, size=bsz)
        subgrade_mask = self._get_mask(batch, "subgrade_bin", "subgrade", device=score_pred.device, size=bsz)
        violation_mask = self._get_mask(batch, "violations", "violation", device=score_pred.device, size=bsz)
        rank_mask = self._get_mask(batch, "rank", "score", device=score_pred.device, size=bsz)

        l_coarse_vec = F.cross_entropy(coarse_logits, coarse_target, reduction="none")
        l_coarse = masked_mean(l_coarse_vec, coarse_mask)
        l_subgrade_vec = F.cross_entropy(subgrade_logits, subgrade_target, reduction="none")
        l_subgrade = masked_mean(l_subgrade_vec, subgrade_mask)
        l_fine_vec = F.mse_loss(score_pred, score_target, reduction="none")
        l_fine = masked_mean(l_fine_vec, score_mask)
        l_violation_vec = F.binary_cross_entropy_with_logits(violation_logits, violation_target, reduction="none").mean(dim=1)
        l_violation = masked_mean(l_violation_vec, violation_mask)
        rank_valid = rank_mask > 0.5
        if int(rank_valid.sum().item()) < 2:
            l_rank = score_pred.new_tensor(0.0)
        else:
            l_rank = pairwise_rank_loss(score_pred[rank_valid], score_target[rank_valid], margin=self.rank_margin)
        l_kl = kl_divergence(mu, logvar, device=score_pred.device)
        coarse_probs = F.softmax(coarse_logits, dim=-1)
        sub_probs = F.softmax(subgrade_logits, dim=-1)
        coarse_from_sub = torch.zeros_like(coarse_probs)
        index = self.subgrade_to_bin.unsqueeze(0).expand(sub_probs.size(0), -1)
        coarse_from_sub.scatter_add_(1, index, sub_probs)
        coarse_from_sub = coarse_from_sub / coarse_from_sub.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        l_consistency_vec = F.kl_div(
            torch.log(coarse_probs.clamp_min(1e-8)),
            coarse_from_sub,
            reduction="none",
        ).sum(dim=-1)
        consistency_mask = torch.minimum(coarse_mask, subgrade_mask)
        l_consistency = masked_mean(l_consistency_vec, consistency_mask)

        total = (
            self._apply_weight("coarse", l_coarse)
            + self._apply_weight("fine", l_fine)
            + self._apply_weight("subgrade", l_subgrade)
            + self._apply_weight("violation", l_violation)
            + self._apply_weight("rank", l_rank)
            + self._apply_weight("consistency", l_consistency)
            + self._apply_weight("kl", l_kl)
        )

        logs = {
            "loss_total": float(total.item()),
            "loss_coarse": float(l_coarse.item()),
            "loss_subgrade": float(l_subgrade.item()),
            "loss_fine": float(l_fine.item()),
            "loss_violation": float(l_violation.item()),
            "loss_rank": float(l_rank.item()),
            "loss_consistency": float(l_consistency.item()),
            "loss_kl": float(l_kl.item()),
        }
        return total, logs
