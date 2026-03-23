import torch
import torch.nn.functional as F
from typing import Dict, Iterable, Optional, Tuple


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    bsz = z1.shape[0]
    logits = torch.mm(z1, z2.t()) / temperature
    labels = torch.arange(bsz, device=z1.device)
    loss_a = F.cross_entropy(logits, labels)
    loss_b = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_a + loss_b)


def _phase_from_signal(sig: torch.Tensor) -> torch.Tensor:
    if sig.ndim != 2 or sig.shape[1] < 3:
        return torch.full((sig.shape[0],), 0.5, device=sig.device, dtype=sig.dtype)
    sig = sig - sig.mean(dim=1, keepdim=True)
    dsig = sig[:, 1:] - sig[:, :-1]  # [B, T-1]
    t = torch.linspace(0.0, 1.0, dsig.shape[1], device=sig.device, dtype=sig.dtype)
    ang = 2.0 * torch.pi * t
    c = (dsig * torch.cos(ang)).sum(dim=1)
    s = (dsig * torch.sin(ang)).sum(dim=1)
    phase = torch.atan2(s, c)  # [-pi, pi]
    phase01 = (phase + torch.pi) / (2.0 * torch.pi)
    return phase01.clamp(0.0, 1.0)


def estimate_phase_scalar_from_skeleton(
    x: torch.Tensor,
    action_ids: Optional[torch.Tensor] = None,
    ohp_action_ids: Optional[Iterable[int]] = None,
) -> torch.Tensor:
    """
    Estimate a coarse phase scalar in [0, 1] from skeleton sequence.
    x: [B, T, J, C]
    """
    if x.ndim != 4 or x.shape[1] < 3:
        return torch.full((x.shape[0],), 0.5, device=x.device, dtype=x.dtype)

    # Base proxy: mean vertical motion (stable for squat-like actions).
    y = x[..., 1]  # [B, T, J]
    base_phase = _phase_from_signal(y.mean(dim=2))

    # Optional action-conditioned proxy for OHP-like actions: wrist lift wrt shoulder.
    if action_ids is None or x.shape[2] <= 8:
        return base_phase

    if ohp_action_ids is None:
        ohp_action_ids = (1,)
    ohp_ids = [int(v) for v in ohp_action_ids]
    if not ohp_ids:
        return base_phase

    action_ids = action_ids.view(-1)
    ohp_mask = torch.zeros_like(action_ids, dtype=torch.bool)
    for aid in ohp_ids:
        ohp_mask |= action_ids.eq(aid)
    if not bool(ohp_mask.any()):
        return base_phase

    x_coord = x[..., 0]
    # DEFAULT_JOINT_NAMES_22 indices:
    # left_shoulder=1, left_wrist=3, right_shoulder=6, right_wrist=8
    shoulder_y = 0.5 * (y[:, :, 1] + y[:, :, 6])
    wrist_y = 0.5 * (y[:, :, 3] + y[:, :, 8])
    shoulder_w = (x_coord[:, :, 1] - x_coord[:, :, 6]).abs().clamp_min(1e-4)
    lift_signal = (shoulder_y - wrist_y) / shoulder_w
    ohp_phase = _phase_from_signal(lift_signal)

    return torch.where(ohp_mask, ohp_phase, base_phase)


def _circular_phase_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = torch.abs(a - b)
    return torch.minimum(d, 1.0 - d)


def phase_aware_supcon_loss(
    embeddings: torch.Tensor,
    action_ids: torch.Tensor,
    phase_scalar: torch.Tensor,
    temperature: float = 0.1,
    phase_pos_margin: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Supervised contrastive loss with phase-aware positives:
    positive(i, j) <=> same action and circular_phase_distance <= phase_pos_margin.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be [B,D], got {tuple(embeddings.shape)}")
    bsz = int(embeddings.shape[0])
    if bsz <= 1:
        zero = embeddings.new_zeros((), dtype=embeddings.dtype)
        return zero, {"phase_valid_anchors": 0.0, "phase_positive_pairs": 0.0, "phase_anchor_ratio": 0.0}

    z = F.normalize(embeddings, dim=-1)
    logits = torch.mm(z, z.t()) / max(1e-4, float(temperature))
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    mask_self = ~torch.eye(bsz, dtype=torch.bool, device=embeddings.device)
    aid = action_ids.view(-1, 1)
    same_action = aid.eq(aid.t())

    p = phase_scalar.view(-1, 1)
    phase_dist = _circular_phase_distance(p, p.t())
    pos_mask = same_action & (phase_dist <= float(max(0.0, phase_pos_margin))) & mask_self

    exp_logits = torch.exp(logits) * mask_self.float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))

    pos_count = pos_mask.sum(dim=1)
    valid = pos_count > 0
    if bool(valid.any()):
        loss_i = -(log_prob * pos_mask.float()).sum(dim=1) / pos_count.float().clamp_min(1.0)
        loss = loss_i[valid].mean()
    else:
        loss = embeddings.new_zeros((), dtype=embeddings.dtype)

    stats = {
        "phase_valid_anchors": float(valid.float().sum().item()),
        "phase_positive_pairs": float(pos_mask.float().sum().item()),
        "phase_anchor_ratio": float(valid.float().mean().item()),
    }
    return loss, stats

