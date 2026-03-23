from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def _build_positive_mask(
    action_ids: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    positive_mode: str = "shared_any",
) -> torch.Tensor:
    bsz = int(labels.shape[0])
    same_action = action_ids.view(-1, 1).eq(action_ids.view(1, -1))
    y = (labels > 0.5).float()
    num_pos = y.sum(dim=1, keepdim=True)
    shared_any = (torch.matmul(y, y.t()) > 0.0)
    all_zero = num_pos.eq(0.0)
    zero_pair = all_zero & all_zero.t()

    mode = str(positive_mode).strip().lower()
    if mode == "shared_all":
        pos = y.eq(y.unsqueeze(1)).all(dim=-1)
    elif mode in {"identical", "exact"}:
        pos = y.eq(y.unsqueeze(1)).all(dim=-1)
    else:
        pos = shared_any | zero_pair

    pos = pos & same_action
    eye = torch.eye(bsz, device=labels.device, dtype=torch.bool)
    pos = pos & (~eye)

    if isinstance(valid_mask, torch.Tensor):
        v = valid_mask.view(-1).to(device=labels.device, dtype=torch.bool)
        pos = pos & v.view(-1, 1) & v.view(1, -1)
    return pos


def _build_positive_weight_matrix(
    labels: torch.Tensor,
    positive_mask: torch.Tensor,
    mode: str = "uniform",
    jaccard_power: float = 1.0,
    zero_pair_weight: float = 1.0,
) -> torch.Tensor:
    weights = positive_mask.float()
    wm = str(mode).strip().lower()
    if wm in {"", "uniform", "none"}:
        return weights

    y = (labels > 0.5).float()
    inter = torch.matmul(y, y.t())
    y_sum = y.sum(dim=1, keepdim=True)
    union = y_sum + y_sum.t() - inter
    jaccard = inter / union.clamp_min(1e-6)

    all_zero = y_sum.eq(0.0)
    zero_pair = all_zero & all_zero.t()
    if float(zero_pair_weight) != 1.0:
        jaccard = torch.where(
            zero_pair,
            torch.full_like(jaccard, float(max(0.0, zero_pair_weight))),
            jaccard,
        )
    p = float(max(0.0, jaccard_power))
    if p != 1.0:
        jaccard = torch.pow(jaccard.clamp_min(0.0), p)

    if wm in {"jaccard", "shared_any_jaccard", "weighted", "soft"}:
        return weights * jaccard
    return weights


def multilabel_action_supcon_loss(
    embeddings: torch.Tensor,
    action_ids: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
    positive_mode: str = "shared_any",
    positive_weight_mode: str = "uniform",
    jaccard_power: float = 1.0,
    zero_pair_weight: float = 1.0,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be [B,D], got shape={tuple(embeddings.shape)}")
    bsz = int(embeddings.shape[0])
    if bsz <= 1:
        zero = embeddings.sum() * 0.0
        return zero, {"supcon_valid_anchors": 0.0, "supcon_positive_pairs": 0.0, "supcon_anchor_ratio": 0.0}

    z = F.normalize(embeddings, dim=-1)
    logits = torch.matmul(z, z.t()) / float(max(1e-4, temperature))
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    eye = torch.eye(bsz, device=embeddings.device, dtype=torch.bool)
    valid_logits = ~eye

    positive_mask = _build_positive_mask(
        action_ids=action_ids,
        labels=labels,
        valid_mask=valid_mask,
        positive_mode=positive_mode,
    )
    pos_weight = _build_positive_weight_matrix(
        labels=labels,
        positive_mask=positive_mask,
        mode=positive_weight_mode,
        jaccard_power=jaccard_power,
        zero_pair_weight=zero_pair_weight,
    )
    logits_mask = valid_logits.float()
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))

    pos_mask = positive_mask.float()
    pos_count = pos_weight.sum(dim=1)
    if isinstance(valid_mask, torch.Tensor):
        anchor_mask = valid_mask.view(-1).to(device=embeddings.device, dtype=torch.bool) & (pos_count > 0.0)
    else:
        anchor_mask = pos_count > 0.0
    if int(anchor_mask.sum().item()) <= 0:
        zero = embeddings.sum() * 0.0
        stats = {
            "supcon_valid_anchors": 0.0,
            "supcon_positive_pairs": float(pos_mask.sum().item()),
            "supcon_anchor_ratio": 0.0,
        }
        return zero, stats

    loss_i = -(pos_weight * log_prob).sum(dim=1) / pos_count.clamp_min(1.0)
    loss = loss_i[anchor_mask].mean()
    pos_weight_mean = 0.0
    if float(pos_mask.sum().item()) > 0.0:
        pos_weight_mean = float((pos_weight.sum() / pos_mask.sum().clamp_min(1.0)).item())
    stats = {
        "supcon_valid_anchors": float(anchor_mask.float().sum().item()),
        "supcon_positive_pairs": float(pos_mask.sum().item()),
        "supcon_positive_weight_mean": float(pos_weight_mean),
        "supcon_anchor_ratio": float(anchor_mask.float().mean().item()),
    }
    return loss, stats


def parse_supcon_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    training_cfg = cfg.get("training", {})
    if not isinstance(training_cfg, dict):
        training_cfg = {}
    raw = training_cfg.get("supcon", {})
    if not isinstance(raw, dict):
        raw = {}
    out = {
        "enabled": bool(raw.get("enabled", False)),
        "weight": float(max(0.0, float(raw.get("weight", 0.1)))),
        "temperature": float(max(1e-4, float(raw.get("temperature", 0.07)))),
        "positive_mode": str(raw.get("positive_mode", "shared_any")).strip().lower(),
        "positive_weight_mode": str(raw.get("positive_weight_mode", "uniform")).strip().lower(),
        "jaccard_power": float(max(0.0, float(raw.get("jaccard_power", 1.0)))),
        "zero_pair_weight": float(max(0.0, float(raw.get("zero_pair_weight", 1.0)))),
        "apply_in_eval": bool(raw.get("apply_in_eval", True)),
    }
    return out
