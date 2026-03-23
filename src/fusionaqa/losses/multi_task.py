import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_JOINT_NAMES_22 = (
    "nose",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "left_index",
    "left_thumb",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "right_index",
    "right_thumb",
    "left_hip",
    "left_knee",
    "left_ankle",
    "left_heel",
    "left_foot_index",
    "right_hip",
    "right_knee",
    "right_ankle",
    "right_heel",
    "right_foot_index",
    "right_ear",
)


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


def masked_mean(value: torch.Tensor, mask: torch.Tensor, sample_weight: torch.Tensor = None) -> torch.Tensor:
    mask = mask.float()
    if sample_weight is not None:
        sw = sample_weight.float()
        while sw.ndim < value.ndim:
            sw = sw.unsqueeze(-1)
    else:
        sw = None
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    eff = mask if sw is None else (mask * sw)
    denom = eff.sum()
    if float(denom.item()) <= 0.0:
        # Keep autograd graph alive for batches without valid labels.
        return (value * 0.0).sum()
    return (value * eff).sum() / denom.clamp_min(1e-6)


def asymmetric_binary_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma_pos: float = 0.0,
    gamma_neg: float = 4.0,
    clip: float = 0.05,
    eps: float = 1e-8,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    xs_pos = probs
    xs_neg = 1.0 - probs
    if clip > 0.0:
        xs_neg = torch.clamp(xs_neg + float(clip), max=1.0)

    loss_pos = targets * torch.log(xs_pos.clamp_min(float(eps)))
    loss_neg = (1.0 - targets) * torch.log(xs_neg.clamp_min(float(eps)))
    loss = -(loss_pos + loss_neg)

    gp = float(max(0.0, gamma_pos))
    gn = float(max(0.0, gamma_neg))
    if gp > 0.0 or gn > 0.0:
        pt = xs_pos * targets + xs_neg * (1.0 - targets)
        one_side_gamma = gp * targets + gn * (1.0 - targets)
        one_side_weight = torch.pow(1.0 - pt, one_side_gamma)
        loss = loss * one_side_weight
    return loss


def distribution_balanced_binary_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_prior: torch.Tensor = None,
    reweight_power: float = 1.0,
    neg_margin: float = 0.05,
    focal_gamma: float = 0.0,
    focal_alpha: float = -1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    targets = targets.float()
    logits_for_loss = logits
    if float(neg_margin) > 0.0:
        # Negative-tolerant regularization: reduce penalty on easy negatives.
        logits_for_loss = logits_for_loss - (1.0 - targets) * float(neg_margin)

    loss = F.binary_cross_entropy_with_logits(logits_for_loss, targets, reduction="none")

    if (
        isinstance(class_prior, torch.Tensor)
        and class_prior.ndim == 1
        and int(class_prior.numel()) == int(logits.shape[-1])
    ):
        prior = class_prior.to(device=logits.device, dtype=logits.dtype).clamp(1e-4, 1.0 - 1e-4)
        rp = float(max(0.0, reweight_power))
        if rp > 0.0:
            pos_w = torch.pow(1.0 / prior, rp)
            neg_w = torch.pow(1.0 / (1.0 - prior), rp)
            db_w = targets * pos_w.view(1, -1) + (1.0 - targets) * neg_w.view(1, -1)
            db_w = db_w / db_w.mean(dim=1, keepdim=True).clamp_min(float(eps))
            loss = loss * db_w

    fg = float(max(0.0, focal_gamma))
    fa = float(focal_alpha)
    if fg > 0.0 or (0.0 <= fa <= 1.0):
        probs = torch.sigmoid(logits_for_loss)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_factor = torch.pow(1.0 - pt, fg) if fg > 0.0 else 1.0
        if 0.0 <= fa <= 1.0:
            alpha_factor = fa * targets + (1.0 - fa) * (1.0 - targets)
        else:
            alpha_factor = 1.0
        loss = loss * focal_factor * alpha_factor
    return loss


def _normalize_name(name: Any) -> str:
    s = str(name).strip().lower()
    s = s.replace("-", "_").replace(" ", "_")
    return s


def _joint_name_to_index_map(data_cfg: Dict[str, Any], joints: int) -> Dict[str, int]:
    raw_joint_names = data_cfg.get("joint_names")
    if isinstance(raw_joint_names, (list, tuple)) and len(raw_joint_names) >= joints:
        joint_names = [str(x) for x in raw_joint_names[:joints]]
    elif joints == len(DEFAULT_JOINT_NAMES_22):
        joint_names = list(DEFAULT_JOINT_NAMES_22)
    else:
        joint_names = [f"joint_{i}" for i in range(joints)]

    mapping: Dict[str, int] = {}
    for i, name in enumerate(joint_names):
        key = _normalize_name(name)
        mapping[key] = i
        if key.startswith("left_"):
            mapping[key.replace("left_", "l_")] = i
        if key.startswith("right_"):
            mapping[key.replace("right_", "r_")] = i
        if key.startswith("l_"):
            mapping[key.replace("l_", "left_")] = i
        if key.startswith("r_"):
            mapping[key.replace("r_", "right_")] = i
    return mapping


def _resolve_joint_index(joint_ref: Any, name_to_idx: Dict[str, int], joints: int) -> int:
    if isinstance(joint_ref, int):
        idx = int(joint_ref)
        return idx if 0 <= idx < joints else -1
    if isinstance(joint_ref, float) and float(joint_ref).is_integer():
        idx = int(joint_ref)
        return idx if 0 <= idx < joints else -1
    s = _normalize_name(joint_ref)
    if s in name_to_idx:
        return int(name_to_idx[s])
    if s.startswith("joint_"):
        try:
            idx = int(s.split("_")[-1])
            return idx if 0 <= idx < joints else -1
        except Exception:
            return -1
    return -1


def _add_joint_weight(row: torch.Tensor, joint_ref: Any, value: float, name_to_idx: Dict[str, int], joints: int) -> None:
    idx = _resolve_joint_index(joint_ref, name_to_idx=name_to_idx, joints=joints)
    if idx >= 0:
        row[idx] += float(max(0.0, value))


def _build_prior_row(
    entry: Any,
    row: torch.Tensor,
    name_to_idx: Dict[str, int],
    joints: int,
) -> None:
    if isinstance(entry, str):
        _add_joint_weight(row, entry, 1.0, name_to_idx=name_to_idx, joints=joints)
        return
    if isinstance(entry, (list, tuple)):
        for name in entry:
            _add_joint_weight(row, name, 1.0, name_to_idx=name_to_idx, joints=joints)
        return
    if not isinstance(entry, dict):
        return

    base_weight = float(max(0.0, entry.get("base_weight", 1.0)))
    joints_list = entry.get("joints", [])
    joint_weights = entry.get("joint_weights")
    if isinstance(joints_list, (list, tuple)):
        for i, name in enumerate(joints_list):
            w = base_weight
            if isinstance(joint_weights, (list, tuple)) and i < len(joint_weights):
                try:
                    w = float(max(0.0, joint_weights[i]))
                except Exception:
                    w = base_weight
            elif isinstance(joint_weights, dict):
                key = str(name)
                if key in joint_weights:
                    try:
                        w = float(max(0.0, joint_weights[key]))
                    except Exception:
                        w = base_weight
            _add_joint_weight(row, name, w, name_to_idx=name_to_idx, joints=joints)

    angle_weight = float(max(0.0, entry.get("angle_weight", 0.5)))
    angle_joints = entry.get("angle_joints", [])
    if isinstance(angle_joints, (list, tuple)):
        for name in angle_joints:
            _add_joint_weight(row, name, angle_weight, name_to_idx=name_to_idx, joints=joints)

    # Text rules may mention key angles (hip-knee-ankle etc.). We distribute angle prior
    # to involved joints as a weak structural hint.
    angle_triplets = entry.get("angle_triplets", [])
    if isinstance(angle_triplets, (list, tuple)):
        for tri in angle_triplets:
            if not isinstance(tri, (list, tuple)) or len(tri) < 3:
                continue
            for name in tri[:3]:
                _add_joint_weight(
                    row,
                    name,
                    angle_weight / 3.0,
                    name_to_idx=name_to_idx,
                    joints=joints,
                )


def _load_joint_prior_matrix(cfg: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
    data_cfg = cfg.get("data", {})
    loss_cfg = cfg.get("loss", {})
    joints = int(data_cfg.get("joints", 0))
    violation_classes = [str(x) for x in data_cfg.get("violation_classes", [])]
    matrix = torch.zeros((len(violation_classes), max(0, joints)), dtype=torch.float32)
    meta = {
        "enabled": False,
        "path": "",
        "num_nonzero_rows": 0,
        "source": "none",
    }
    if joints <= 0 or len(violation_classes) == 0:
        return matrix, meta

    name_to_idx = _joint_name_to_index_map(data_cfg=data_cfg, joints=joints)
    inline_prior = loss_cfg.get("joint_text_prior")
    prior_path = str(loss_cfg.get("joint_text_prior_path", "")).strip()
    payload: Any = None
    if isinstance(inline_prior, dict) and inline_prior:
        payload = inline_prior
        meta["source"] = "inline"
    elif prior_path:
        p = Path(prior_path)
        if p.exists():
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
                meta["source"] = "file"
                meta["path"] = str(p.resolve())
            except Exception:
                payload = None
        else:
            payload = None

    if not isinstance(payload, dict):
        return matrix, meta

    raw_map = payload.get("violation_priors", payload)
    if not isinstance(raw_map, dict):
        return matrix, meta
    raw_map_norm = {_normalize_name(k): v for k, v in raw_map.items()}

    nonzero_rows = 0
    for i, v_name in enumerate(violation_classes):
        entry = raw_map.get(v_name)
        if entry is None:
            entry = raw_map_norm.get(_normalize_name(v_name))
        row = matrix[i]
        _build_prior_row(entry, row=row, name_to_idx=name_to_idx, joints=joints)
        s = float(row.sum().item())
        if s > 0.0:
            row /= s
            nonzero_rows += 1

    meta["enabled"] = bool(nonzero_rows > 0)
    meta["num_nonzero_rows"] = int(nonzero_rows)
    return matrix, meta


class MultiTaskLoss(nn.Module):
    def __init__(self, cfg: Dict) -> None:
        super().__init__()
        loss_cfg = cfg["loss"]
        self.num_bins = int(cfg["data"]["num_quality_bins"])
        self.num_phases = int(cfg["model"].get("phase_bins", 4))
        self.num_subgrades = int(cfg["model"].get("num_subgrades", 21))
        self.rank_margin = float(loss_cfg.get("rank_margin", 0.1))
        self.rank_weight = float(loss_cfg.get("rank_weight", 1.0))
        self.kl_weight = float(loss_cfg.get("kl_weight", 0.001))
        self.subgrade_weight = float(loss_cfg.get("subgrade_weight", 0.5))
        self.cf_consistency_weight = float(loss_cfg.get("coarse_fine_consistency_weight", 0.2))
        self.phase_weight = float(loss_cfg.get("phase_weight", 0.0))
        self.factor_weight = float(loss_cfg.get("factor_weight", 0.0))
        self.dataset_residual_weight = float(loss_cfg.get("dataset_residual_weight", 0.0))
        self.align_weight = float(loss_cfg.get("align_weight", 0.0))
        self.gate_entropy_weight = float(loss_cfg.get("gate_entropy_weight", 0.0))
        self.joint_prior_weight = float(loss_cfg.get("joint_prior_weight", 0.0))
        self.joint_prior_source = str(loss_cfg.get("joint_prior_source", "gt")).strip().lower()
        if self.joint_prior_source not in {"gt", "pred", "mix"}:
            self.joint_prior_source = "gt"
        self.joint_prior_mix_alpha = float(loss_cfg.get("joint_prior_mix_alpha", 0.5))
        self.joint_prior_mix_alpha = float(min(1.0, max(0.0, self.joint_prior_mix_alpha)))
        self.joint_prior_detach_pred = bool(loss_cfg.get("joint_prior_detach_pred", True))
        self.align_loss_mode = str(loss_cfg.get("align_loss_mode", "pull_only")).strip().lower()
        self.align_margin = float(loss_cfg.get("align_margin", 0.2))
        self.align_neg_weight = float(loss_cfg.get("align_neg_weight", 1.0))
        self.align_contrastive_margin = float(loss_cfg.get("align_contrastive_margin", 0.15))
        if self.align_loss_mode not in {
            "pull_only",
            "bidirectional_margin",
            "contrastive_multitemplate",
            "quality_dual_template",
        }:
            raise ValueError(
                f"Unsupported loss.align_loss_mode={self.align_loss_mode}. "
                "Expected one of: pull_only | bidirectional_margin | contrastive_multitemplate | quality_dual_template"
            )

        map_idx = torch.linspace(0, self.num_bins - 1, self.num_subgrades).round().long()
        self.register_buffer("subgrade_to_bin", torch.clamp(map_idx, 0, self.num_bins - 1))

        self.weights = {
            "coarse": float(loss_cfg.get("coarse_weight", 1.0)),
            "fine": float(loss_cfg.get("fine_weight", 1.0)),
            "subgrade": self.subgrade_weight,
            "violation": float(loss_cfg.get("violation_weight", 1.0)),
            "rank": self.rank_weight,
            "consistency": self.cf_consistency_weight,
            "kl": self.kl_weight,
            "phase": self.phase_weight,
            "factor": self.factor_weight,
            "dataset_residual": self.dataset_residual_weight,
            "align": self.align_weight,
            "gate_entropy": self.gate_entropy_weight,
            "joint_prior": self.joint_prior_weight,
        }
        self.register_buffer("violation_pos_weight_tensor", torch.empty(0), persistent=False)
        raw_violation_pos_weight = loss_cfg.get("violation_pos_weight", [])
        if isinstance(raw_violation_pos_weight, (list, tuple)):
            vals = []
            for x in list(raw_violation_pos_weight):
                try:
                    vals.append(float(max(1.0, float(x))))
                except Exception:
                    vals.append(1.0)
            if int(len(vals)) == int(len(cfg["data"].get("violation_classes", []))) and len(vals) > 0:
                self.violation_pos_weight_tensor = torch.tensor(vals, dtype=torch.float32)
        self.violation_loss_type = str(loss_cfg.get("violation_loss_type", "bce")).strip().lower()
        if self.violation_loss_type not in {"bce", "focal", "asl", "db"}:
            self.violation_loss_type = "bce"
        self.violation_focal_gamma = float(max(0.0, float(loss_cfg.get("violation_focal_gamma", 0.0))))
        raw_focal_alpha = loss_cfg.get("violation_focal_alpha", None)
        if raw_focal_alpha is None:
            self.violation_focal_alpha = -1.0
        else:
            try:
                self.violation_focal_alpha = float(min(1.0, max(0.0, float(raw_focal_alpha))))
            except Exception:
                self.violation_focal_alpha = -1.0
        self.violation_asl_gamma_pos = float(max(0.0, float(loss_cfg.get("violation_asl_gamma_pos", 0.0))))
        self.violation_asl_gamma_neg = float(max(0.0, float(loss_cfg.get("violation_asl_gamma_neg", 4.0))))
        self.violation_asl_clip = float(max(0.0, float(loss_cfg.get("violation_asl_clip", 0.05))))
        self.violation_db_use_prior = bool(loss_cfg.get("violation_db_use_prior", True))
        self.violation_db_reweight_power = float(max(0.0, float(loss_cfg.get("violation_db_reweight_power", 1.0))))
        self.violation_db_neg_margin = float(max(0.0, float(loss_cfg.get("violation_db_neg_margin", 0.05))))
        self.violation_db_focal_gamma = float(max(0.0, float(loss_cfg.get("violation_db_focal_gamma", 0.0))))
        raw_db_alpha = loss_cfg.get("violation_db_focal_alpha", None)
        if raw_db_alpha is None:
            self.violation_db_focal_alpha = -1.0
        else:
            try:
                self.violation_db_focal_alpha = float(min(1.0, max(0.0, float(raw_db_alpha))))
            except Exception:
                self.violation_db_focal_alpha = -1.0
        self.violation_logit_adjust_tau = float(max(0.0, float(loss_cfg.get("violation_logit_adjust_tau", 0.0))))
        self.temporal_interval_weight = float(max(0.0, float(loss_cfg.get("temporal_interval_weight", 0.0))))
        self.temporal_interval_pos_boost = float(max(1.0, float(loss_cfg.get("temporal_interval_pos_boost", 1.0))))
        self.temporal_interval_use_neg = bool(loss_cfg.get("temporal_interval_use_neg", False))
        self.register_buffer("violation_class_prior_tensor", torch.empty(0), persistent=False)
        raw_violation_prior = loss_cfg.get("violation_class_prior", [])
        if isinstance(raw_violation_prior, (list, tuple)):
            vals = []
            for x in list(raw_violation_prior):
                try:
                    vals.append(float(min(1.0 - 1e-4, max(1e-4, float(x)))))
                except Exception:
                    vals.append(0.5)
            if int(len(vals)) == int(len(cfg["data"].get("violation_classes", []))) and len(vals) > 0:
                self.violation_class_prior_tensor = torch.tensor(vals, dtype=torch.float32)
        joint_prior_matrix, joint_prior_meta = _load_joint_prior_matrix(cfg)
        self.register_buffer("joint_prior_matrix", joint_prior_matrix, persistent=False)
        self.joint_prior_meta = joint_prior_meta
        self.use_uncertainty = bool(loss_cfg.get("use_uncertainty_weighting", True))
        raw_dataset_weights = loss_cfg.get("dataset_weights", {})
        self.dataset_weights: Dict[str, float] = {}
        if isinstance(raw_dataset_weights, dict):
            for k, v in raw_dataset_weights.items():
                try:
                    self.dataset_weights[str(k)] = max(0.0, float(v))
                except (TypeError, ValueError):
                    continue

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
                    "phase": nn.Parameter(torch.zeros(1)),
                    "factor": nn.Parameter(torch.zeros(1)),
                    "dataset_residual": nn.Parameter(torch.zeros(1)),
                    "align": nn.Parameter(torch.zeros(1)),
                    "gate_entropy": nn.Parameter(torch.zeros(1)),
                    "joint_prior": nn.Parameter(torch.zeros(1)),
                }
            )

    def _apply_weight(self, name: str, raw_loss: torch.Tensor, enabled: bool = True) -> torch.Tensor:
        # Guard against inf/nan propagation in disabled branches (e.g., kl weight=0 with unstable raw kl).
        raw_loss_safe = torch.nan_to_num(raw_loss, nan=0.0, posinf=1e6, neginf=-1e6)
        if not enabled:
            return raw_loss_safe.new_zeros(())
        if self.weights.get(name, 0.0) <= 0.0:
            return raw_loss_safe.new_zeros(())
        scaled = self.weights[name] * raw_loss_safe
        if not self.use_uncertainty:
            return scaled
        log_var = self.log_vars[name]
        precision = torch.exp(-log_var)
        return precision * scaled + log_var

    def _quality_to_phase_target(self, quality_target: torch.Tensor, num_phases: int) -> torch.Tensor:
        if num_phases <= 1:
            return torch.zeros_like(quality_target, dtype=torch.long)
        if self.num_bins <= 1:
            return torch.zeros_like(quality_target, dtype=torch.long)
        phase = torch.round(
            quality_target.float() * float(num_phases - 1) / float(max(1, self.num_bins - 1))
        ).long()
        return phase.clamp(0, num_phases - 1)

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

    def _get_dataset_weights(self, batch: Dict[str, Any], device: torch.device, size: int) -> torch.Tensor:
        if not self.dataset_weights:
            return torch.ones(size, device=device)
        dataset_ids = batch.get("dataset_id")
        if not isinstance(dataset_ids, (list, tuple)):
            return torch.ones(size, device=device)
        weights = []
        for i in range(size):
            if i < len(dataset_ids):
                ds = str(dataset_ids[i])
            else:
                ds = ""
            weights.append(self.dataset_weights.get(ds, 1.0))
        return torch.tensor(weights, dtype=torch.float32, device=device)

    @staticmethod
    def _get_rank_group_keys(batch: Dict[str, Any], size: int) -> Tuple[str, ...]:
        action_uids = batch.get("action_uid")
        dataset_ids = batch.get("dataset_id")
        raw_action = batch.get("action")
        if isinstance(raw_action, torch.Tensor):
            action_ids = raw_action.detach().view(-1).tolist()
        elif isinstance(raw_action, (list, tuple)):
            action_ids = list(raw_action)
        else:
            action_ids = []

        out = []
        for i in range(size):
            uid = ""
            if isinstance(action_uids, (list, tuple)) and i < len(action_uids):
                uid = str(action_uids[i]).strip()
            if uid:
                out.append(uid)
                continue

            ds = "unknown"
            if isinstance(dataset_ids, (list, tuple)) and i < len(dataset_ids):
                ds = str(dataset_ids[i]).strip() or "unknown"
            if i < len(action_ids):
                try:
                    a = int(action_ids[i])
                except (TypeError, ValueError):
                    a = -1
            else:
                a = -1
            out.append(f"{ds}:{a}")
        return tuple(out)

    def forward(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
        coarse_logits = outputs["coarse_logits"]
        subgrade_logits = outputs["subgrade_logits"]
        score_pred = outputs["score"]
        score_base = outputs.get("score_base")
        violation_logits = outputs["violation_logits"]
        temporal_violation_logits = outputs.get("violation_temporal_logits")
        phase_logits = outputs.get("phase_logits")
        factor_scores = outputs.get("factor_scores")
        dataset_score_delta = outputs.get("dataset_score_delta")
        align_distance = outputs.get("align_distance")
        align_distance_neg = outputs.get("align_distance_neg")
        align_gate = outputs.get("align_gate")
        mu = outputs.get("mu")
        logvar = outputs.get("logvar")

        coarse_target = batch["quality_bin"]
        subgrade_target = batch["subgrade_bin"]
        score_target = batch["score"]
        violation_target = batch["violations"]
        interval_target = batch.get("violation_interval_mask")
        interval_valid = batch.get("violation_interval_valid")
        bsz = int(score_target.shape[0])
        score_mask = self._get_mask(batch, "score", "fine", device=score_pred.device, size=bsz)
        coarse_mask = self._get_mask(batch, "quality_bin", "coarse", device=score_pred.device, size=bsz)
        subgrade_mask = self._get_mask(batch, "subgrade_bin", "subgrade", device=score_pred.device, size=bsz)
        violation_mask = self._get_mask(batch, "violations", "violation", device=score_pred.device, size=bsz)
        rank_mask = self._get_mask(batch, "rank", "score", device=score_pred.device, size=bsz)
        dataset_weights = self._get_dataset_weights(batch, device=score_pred.device, size=bsz)
        violation_sample_weight_raw = batch.get("violation_sample_weight")
        if isinstance(violation_sample_weight_raw, torch.Tensor):
            violation_sample_weight = violation_sample_weight_raw.float().to(score_pred.device).view(-1)[:bsz]
        else:
            violation_sample_weight = torch.ones(bsz, device=score_pred.device)

        l_coarse_vec = F.cross_entropy(coarse_logits, coarse_target, reduction="none")
        l_coarse = masked_mean(l_coarse_vec, coarse_mask, sample_weight=dataset_weights)
        l_subgrade_vec = F.cross_entropy(subgrade_logits, subgrade_target, reduction="none")
        l_subgrade = masked_mean(l_subgrade_vec, subgrade_mask, sample_weight=dataset_weights)
        l_fine_vec = F.mse_loss(score_pred, score_target, reduction="none")
        l_fine = masked_mean(l_fine_vec, score_mask, sample_weight=dataset_weights)
        pos_weight = None
        if (
            isinstance(self.violation_pos_weight_tensor, torch.Tensor)
            and self.violation_pos_weight_tensor.ndim == 1
            and int(self.violation_pos_weight_tensor.numel()) == int(violation_target.shape[1])
        ):
            pos_weight = self.violation_pos_weight_tensor.to(device=violation_logits.device, dtype=violation_logits.dtype)
        logit_adjust_mean = score_pred.new_tensor(0.0)
        violation_logits_for_loss = violation_logits
        if (
            self.violation_logit_adjust_tau > 0.0
            and isinstance(self.violation_class_prior_tensor, torch.Tensor)
            and self.violation_class_prior_tensor.ndim == 1
            and int(self.violation_class_prior_tensor.numel()) == int(violation_target.shape[1])
        ):
            prior = self.violation_class_prior_tensor.to(
                device=violation_logits.device,
                dtype=violation_logits.dtype,
            ).clamp(1e-4, 1.0 - 1e-4)
            # Re-balance from long-tail train prior toward balanced decision boundary.
            adjust = torch.log((1.0 - prior) / prior) * float(self.violation_logit_adjust_tau)
            violation_logits_for_loss = violation_logits + adjust.view(1, -1)
            logit_adjust_mean = adjust.mean()

        if self.violation_loss_type == "asl":
            violation_bce = asymmetric_binary_loss_with_logits(
                logits=violation_logits_for_loss,
                targets=violation_target,
                gamma_pos=self.violation_asl_gamma_pos,
                gamma_neg=self.violation_asl_gamma_neg,
                clip=self.violation_asl_clip,
            )
        elif self.violation_loss_type == "db":
            db_prior = None
            if (
                self.violation_db_use_prior
                and isinstance(self.violation_class_prior_tensor, torch.Tensor)
                and self.violation_class_prior_tensor.ndim == 1
                and int(self.violation_class_prior_tensor.numel()) == int(violation_target.shape[1])
            ):
                db_prior = self.violation_class_prior_tensor
            violation_bce = distribution_balanced_binary_loss_with_logits(
                logits=violation_logits_for_loss,
                targets=violation_target,
                class_prior=db_prior,
                reweight_power=self.violation_db_reweight_power,
                neg_margin=self.violation_db_neg_margin,
                focal_gamma=self.violation_db_focal_gamma,
                focal_alpha=self.violation_db_focal_alpha,
            )
            if pos_weight is not None:
                pos_scale = violation_target * pos_weight.view(1, -1) + (1.0 - violation_target)
                violation_bce = violation_bce * pos_scale
        else:
            violation_bce = F.binary_cross_entropy_with_logits(
                violation_logits_for_loss,
                violation_target,
                reduction="none",
                pos_weight=pos_weight,
            )
            use_focal = (
                self.violation_loss_type == "focal"
                or self.violation_focal_gamma > 0.0
                or (0.0 <= self.violation_focal_alpha <= 1.0)
            )
            if use_focal:
                probs = torch.sigmoid(violation_logits_for_loss)
                pt = probs * violation_target + (1.0 - probs) * (1.0 - violation_target)
                focal_factor = (1.0 - pt).pow(self.violation_focal_gamma) if self.violation_focal_gamma > 0.0 else 1.0
                if 0.0 <= self.violation_focal_alpha <= 1.0:
                    alpha = float(self.violation_focal_alpha)
                    alpha_factor = (alpha * violation_target) + ((1.0 - alpha) * (1.0 - violation_target))
                else:
                    alpha_factor = 1.0
                violation_bce = violation_bce * focal_factor * alpha_factor
        violation_active_mask = outputs.get("violation_active_mask")
        if (
            isinstance(violation_active_mask, torch.Tensor)
            and violation_active_mask.shape == violation_bce.shape
        ):
            active = (violation_active_mask > 0.5).float().to(device=violation_bce.device, dtype=violation_bce.dtype)
            denom = active.sum(dim=1).clamp_min(1.0)
            l_violation_vec = (violation_bce * active).sum(dim=1) / denom
        else:
            l_violation_vec = violation_bce.mean(dim=1)
        l_violation = masked_mean(
            l_violation_vec,
            violation_mask,
            sample_weight=(dataset_weights * violation_sample_weight),
        )
        l_temporal_interval = score_pred.new_tensor(0.0)
        temporal_interval_valid_count = 0.0
        if (
            isinstance(temporal_violation_logits, torch.Tensor)
            and temporal_violation_logits.ndim == 3
            and int(temporal_violation_logits.shape[0]) == bsz
            and int(temporal_violation_logits.shape[2]) == int(violation_target.shape[1])
            and isinstance(interval_target, torch.Tensor)
            and interval_target.ndim == 3
            and int(interval_target.shape[0]) == bsz
            and int(interval_target.shape[1]) == int(violation_target.shape[1])
        ):
            temporal_logits = temporal_violation_logits.transpose(1, 2)  # [B,V,T]
            interval_target_t = interval_target.float().to(device=temporal_logits.device, dtype=temporal_logits.dtype)
            if int(interval_target_t.shape[2]) != int(temporal_logits.shape[2]):
                interval_target_t = F.interpolate(
                    interval_target_t,
                    size=int(temporal_logits.shape[2]),
                    mode="nearest",
                )
            if (
                isinstance(interval_valid, torch.Tensor)
                and interval_valid.ndim == 2
                and int(interval_valid.shape[0]) == bsz
                and int(interval_valid.shape[1]) == int(violation_target.shape[1])
            ):
                interval_valid_t = interval_valid.float().to(device=temporal_logits.device, dtype=temporal_logits.dtype)
            else:
                interval_valid_t = (interval_target_t.amax(dim=2) > 0.0).float()

            class_mask = interval_valid_t
            if not self.temporal_interval_use_neg:
                class_mask = class_mask * (violation_target > 0.5).float()
            sample_mask = violation_mask.view(-1, 1)
            temporal_mask = class_mask.unsqueeze(-1) * sample_mask.unsqueeze(-1)

            temporal_bce = F.binary_cross_entropy_with_logits(
                temporal_logits,
                interval_target_t,
                reduction="none",
            )
            temporal_mask = temporal_mask.expand_as(temporal_bce)
            if self.temporal_interval_pos_boost > 1.0:
                pos_scale = torch.where(
                    interval_target_t > 0.5,
                    torch.full_like(interval_target_t, float(self.temporal_interval_pos_boost)),
                    torch.ones_like(interval_target_t),
                )
                temporal_bce = temporal_bce * pos_scale
            denom = temporal_mask.sum()
            if float(denom.item()) > 0.0:
                l_temporal_interval = (temporal_bce * temporal_mask).sum() / denom.clamp_min(1e-6)
                temporal_interval_valid_count = float(class_mask.sum().item())

        rank_valid = rank_mask > 0.5
        if int(rank_valid.sum().item()) < 2:
            l_rank = (score_pred * 0.0).sum()
        else:
            rank_group_keys = self._get_rank_group_keys(batch, size=bsz)
            groups: Dict[str, List[int]] = {}
            for i in range(bsz):
                if bool(rank_valid[i].item()):
                    key = rank_group_keys[i]
                    groups.setdefault(key, []).append(i)

            group_losses = []
            group_sizes = []
            for idx_list in groups.values():
                if len(idx_list) < 2:
                    continue
                idx = torch.tensor(idx_list, dtype=torch.long, device=score_pred.device)
                g_loss = pairwise_rank_loss(score_pred[idx], score_target[idx], margin=self.rank_margin)
                g_scale = dataset_weights[idx].mean().clamp_min(0.0)
                group_losses.append(g_loss * g_scale)
                group_sizes.append(float(len(idx_list)))

            if group_losses:
                g_loss_tensor = torch.stack(group_losses)
                g_weight_tensor = torch.tensor(group_sizes, dtype=g_loss_tensor.dtype, device=g_loss_tensor.device)
                l_rank = (g_loss_tensor * g_weight_tensor).sum() / g_weight_tensor.sum().clamp_min(1e-6)
            else:
                l_rank = (score_pred * 0.0).sum()
        mean_dataset_weight = dataset_weights.mean().clamp_min(0.0)
        l_kl = kl_divergence(mu, logvar, device=score_pred.device) * mean_dataset_weight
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
        l_consistency = masked_mean(l_consistency_vec, consistency_mask, sample_weight=dataset_weights)

        if isinstance(phase_logits, torch.Tensor) and phase_logits.ndim == 2 and int(phase_logits.shape[0]) == bsz:
            phase_bins = int(phase_logits.shape[-1])
            phase_target = self._quality_to_phase_target(coarse_target, num_phases=phase_bins)
            l_phase_vec = F.cross_entropy(phase_logits, phase_target, reduction="none")
            l_phase = masked_mean(l_phase_vec, coarse_mask, sample_weight=dataset_weights)
            phase_valid_count = float(coarse_mask.sum().item())
        else:
            l_phase = score_pred.new_tensor(0.0)
            phase_valid_count = 0.0

        if isinstance(factor_scores, torch.Tensor) and factor_scores.ndim == 2 and int(factor_scores.shape[0]) == bsz:
            score_proxy = torch.sigmoid(factor_scores[:, 0])
            l_factor_vec = F.mse_loss(score_proxy, score_target, reduction="none")
            if int(factor_scores.shape[1]) > 1:
                l_factor_vec = l_factor_vec + 0.05 * factor_scores[:, 1:].pow(2).mean(dim=1)
            l_factor = masked_mean(l_factor_vec, score_mask, sample_weight=dataset_weights)
            factor_valid_count = float(score_mask.sum().item())
        else:
            l_factor = score_pred.new_tensor(0.0)
            factor_valid_count = 0.0

        if (
            isinstance(dataset_score_delta, torch.Tensor)
            and isinstance(score_base, torch.Tensor)
            and bool(outputs.get("dataset_head_active", False))
            and int(dataset_score_delta.shape[0]) == bsz
        ):
            delta = dataset_score_delta.reshape(bsz, -1)[:, 0]
            residual_target = (score_target - score_base.detach()).view(-1)
            l_dataset_residual_vec = F.mse_loss(delta, residual_target, reduction="none")
            l_dataset_residual = masked_mean(
                l_dataset_residual_vec,
                score_mask,
                sample_weight=dataset_weights,
            )
            dataset_residual_valid_count = float(score_mask.sum().item())
        else:
            l_dataset_residual = score_pred.new_tensor(0.0)
            dataset_residual_valid_count = 0.0

        if isinstance(align_distance, torch.Tensor) and align_distance.ndim >= 1 and int(align_distance.shape[0]) == bsz:
            align_dist = torch.clamp(align_distance.view(-1), min=0.0)
            has_neg_dist = (
                isinstance(align_distance_neg, torch.Tensor)
                and align_distance_neg.ndim >= 1
                and int(align_distance_neg.shape[0]) == bsz
            )
            if self.align_loss_mode == "quality_dual_template" and has_neg_dist:
                # Score-aware dual-template objective:
                # high quality -> near positive template and far from negative template;
                # low quality -> near negative template and far from positive template.
                neg_dist = torch.clamp(align_distance_neg.view(-1), min=0.0)
                score01 = torch.clamp(score_target.detach().view(-1), 0.0, 1.0)
                high_branch = score01 * (align_dist + torch.relu(float(self.align_margin) - neg_dist))
                low_branch = (1.0 - score01) * (neg_dist + torch.relu(float(self.align_margin) - align_dist))
                align_vec = high_branch + float(self.align_neg_weight) * low_branch
                l_align = masked_mean(align_vec, score_mask, sample_weight=dataset_weights)
            elif self.align_loss_mode == "contrastive_multitemplate" and has_neg_dist:
                neg_dist = torch.clamp(align_distance_neg.view(-1), min=0.0)
                score01 = torch.clamp(score_target.detach().view(-1), 0.0, 1.0)
                pos_pull = score01 * align_dist
                triplet = torch.relu(align_dist - neg_dist + float(self.align_contrastive_margin))
                align_vec = pos_pull + float(self.align_neg_weight) * triplet
                l_align = masked_mean(align_vec, score_mask, sample_weight=dataset_weights)
            elif self.align_loss_mode == "bidirectional_margin":
                # High-score samples should be close to templates; low-score samples
                # should keep a minimum distance from templates.
                score01 = torch.clamp(score_target.detach().view(-1), 0.0, 1.0)
                pos_pull = score01 * align_dist
                neg_push = (1.0 - score01) * torch.relu(float(self.align_margin) - align_dist)
                align_vec = pos_pull + float(self.align_neg_weight) * neg_push
                l_align = masked_mean(align_vec, score_mask, sample_weight=dataset_weights)
            else:
                align_w = dataset_weights * torch.clamp(score_target.detach().view(-1), 0.0, 1.0)
                if float(align_w.sum().item()) <= 0.0:
                    align_w = dataset_weights
                l_align = masked_mean(align_dist, score_mask, sample_weight=align_w)
            align_valid_count = float(score_mask.sum().item())
        else:
            l_align = score_pred.new_tensor(0.0)
            align_valid_count = 0.0

        if (
            isinstance(align_gate, torch.Tensor)
            and align_gate.ndim == 3
            and int(align_gate.shape[0]) == bsz
        ):
            g = torch.clamp(align_gate, 1e-6, 1.0 - 1e-6)
            gate_entropy = -(g * g.log() + (1.0 - g) * (1.0 - g).log()).mean(dim=(1, 2))
            # Minimize negative entropy -> maximize entropy -> avoid gate collapse.
            l_gate_entropy = -masked_mean(gate_entropy, score_mask, sample_weight=dataset_weights)
            gate_valid_count = float(score_mask.sum().item())
        else:
            l_gate_entropy = score_pred.new_tensor(0.0)
            gate_valid_count = 0.0

        joint_gate = outputs.get("joint_gate")
        if (
            isinstance(joint_gate, torch.Tensor)
            and joint_gate.ndim == 2
            and int(joint_gate.shape[0]) == bsz
            and int(self.joint_prior_matrix.shape[0]) == int(violation_logits.shape[1])
            and int(self.joint_prior_matrix.shape[1]) == int(joint_gate.shape[1])
            and bool(self.joint_prior_meta.get("enabled", False))
        ):
            prior_matrix = self.joint_prior_matrix.to(device=score_pred.device, dtype=violation_logits.dtype)
            if self.joint_prior_source == "pred":
                v_source = torch.sigmoid(violation_logits)
                if self.joint_prior_detach_pred:
                    v_source = v_source.detach()
            elif self.joint_prior_source == "mix":
                pred_prob = torch.sigmoid(violation_logits)
                if self.joint_prior_detach_pred:
                    pred_prob = pred_prob.detach()
                v_source = (
                    self.joint_prior_mix_alpha * violation_target.detach()
                    + (1.0 - self.joint_prior_mix_alpha) * pred_prob
                )
            else:
                v_source = violation_target.detach()

            prior_joint = torch.matmul(v_source, prior_matrix)  # [B,J]
            prior_sum = prior_joint.sum(dim=1, keepdim=True)
            prior_dist = prior_joint / prior_sum.clamp_min(1e-6)
            gate_pos = torch.clamp(joint_gate, min=0.0)
            gate_dist = gate_pos / gate_pos.sum(dim=1, keepdim=True).clamp_min(1e-6)

            l_joint_prior_vec = (gate_dist - prior_dist).pow(2).mean(dim=1)
            prior_active = (prior_sum.squeeze(1) > 1e-8).float()
            joint_prior_mask = violation_mask * prior_active
            l_joint_prior = masked_mean(
                l_joint_prior_vec,
                joint_prior_mask,
                sample_weight=dataset_weights,
            )
            joint_prior_valid_count = float(joint_prior_mask.sum().item())
            joint_prior_cos = masked_mean(
                F.cosine_similarity(gate_dist, prior_dist, dim=1),
                joint_prior_mask,
                sample_weight=dataset_weights,
            )
        else:
            l_joint_prior = score_pred.new_tensor(0.0)
            joint_prior_valid_count = 0.0
            joint_prior_cos = score_pred.new_tensor(0.0)

        valid_count = {
            "coarse": float(coarse_mask.sum().item()),
            "fine": float(score_mask.sum().item()),
            "subgrade": float(subgrade_mask.sum().item()),
            "violation": float(violation_mask.sum().item()),
            "rank": float(rank_valid.float().sum().item()),
            "consistency": float(consistency_mask.sum().item()),
            "kl": float(bsz),
            "phase": phase_valid_count,
            "factor": factor_valid_count,
            "dataset_residual": dataset_residual_valid_count,
            "align": align_valid_count,
            "gate_entropy": gate_valid_count,
            "joint_prior": joint_prior_valid_count,
        }
        loss_enabled = {
            "coarse": valid_count["coarse"] > 0.0,
            "fine": valid_count["fine"] > 0.0,
            "subgrade": valid_count["subgrade"] > 0.0,
            "violation": valid_count["violation"] > 0.0,
            "rank": valid_count["rank"] >= 2.0,
            "consistency": valid_count["consistency"] > 0.0,
            "kl": (mu is not None and logvar is not None),
            "phase": valid_count["phase"] > 0.0,
            "factor": valid_count["factor"] > 0.0,
            "dataset_residual": valid_count["dataset_residual"] > 0.0,
            "align": valid_count["align"] > 0.0,
            "gate_entropy": valid_count["gate_entropy"] > 0.0,
            "joint_prior": valid_count["joint_prior"] > 0.0,
        }

        weighted = {
            "coarse": self._apply_weight("coarse", l_coarse, enabled=loss_enabled["coarse"]),
            "fine": self._apply_weight("fine", l_fine, enabled=loss_enabled["fine"]),
            "subgrade": self._apply_weight("subgrade", l_subgrade, enabled=loss_enabled["subgrade"]),
            "violation": self._apply_weight("violation", l_violation, enabled=loss_enabled["violation"]),
            "rank": self._apply_weight("rank", l_rank, enabled=loss_enabled["rank"]),
            "consistency": self._apply_weight("consistency", l_consistency, enabled=loss_enabled["consistency"]),
            "kl": self._apply_weight("kl", l_kl, enabled=loss_enabled["kl"]),
            "phase": self._apply_weight("phase", l_phase, enabled=loss_enabled["phase"]),
            "factor": self._apply_weight("factor", l_factor, enabled=loss_enabled["factor"]),
            "dataset_residual": self._apply_weight(
                "dataset_residual",
                l_dataset_residual,
                enabled=loss_enabled["dataset_residual"],
            ),
            "align": self._apply_weight("align", l_align, enabled=loss_enabled["align"]),
            "gate_entropy": self._apply_weight(
                "gate_entropy",
                l_gate_entropy,
                enabled=loss_enabled["gate_entropy"],
            ),
            "joint_prior": self._apply_weight(
                "joint_prior",
                l_joint_prior,
                enabled=loss_enabled["joint_prior"],
            ),
        }
        temporal_interval_enabled = (
            self.temporal_interval_weight > 0.0
            and temporal_interval_valid_count > 0.0
        )
        weighted_loss_temporal_interval = (
            l_temporal_interval * float(self.temporal_interval_weight)
            if temporal_interval_enabled
            else l_temporal_interval * 0.0
        )
        total = sum(weighted.values()) + weighted_loss_temporal_interval

        logs = {
            "loss_total": float(total.item()),
            "loss_coarse": float(l_coarse.item()),
            "loss_subgrade": float(l_subgrade.item()),
            "loss_fine": float(l_fine.item()),
            "loss_violation": float(l_violation.item()),
            "loss_rank": float(l_rank.item()),
            "loss_consistency": float(l_consistency.item()),
            "loss_kl": float(l_kl.item()),
            "loss_phase": float(l_phase.item()),
            "loss_factor": float(l_factor.item()),
            "loss_dataset_residual": float(l_dataset_residual.item()),
            "loss_align": float(l_align.item()),
            "loss_gate_entropy": float(l_gate_entropy.item()),
            "loss_joint_prior": float(l_joint_prior.item()),
            "loss_temporal_interval": float(l_temporal_interval.item()),
            "raw_loss_coarse": float(l_coarse.item()),
            "raw_loss_subgrade": float(l_subgrade.item()),
            "raw_loss_fine": float(l_fine.item()),
            "raw_loss_violation": float(l_violation.item()),
            "raw_loss_rank": float(l_rank.item()),
            "raw_loss_consistency": float(l_consistency.item()),
            "raw_loss_kl": float(l_kl.item()),
            "raw_loss_phase": float(l_phase.item()),
            "raw_loss_factor": float(l_factor.item()),
            "raw_loss_dataset_residual": float(l_dataset_residual.item()),
            "raw_loss_align": float(l_align.item()),
            "raw_loss_gate_entropy": float(l_gate_entropy.item()),
            "raw_loss_joint_prior": float(l_joint_prior.item()),
            "raw_loss_temporal_interval": float(l_temporal_interval.item()),
            "weighted_loss_coarse": float(weighted["coarse"].item()),
            "weighted_loss_subgrade": float(weighted["subgrade"].item()),
            "weighted_loss_fine": float(weighted["fine"].item()),
            "weighted_loss_violation": float(weighted["violation"].item()),
            "weighted_loss_rank": float(weighted["rank"].item()),
            "weighted_loss_consistency": float(weighted["consistency"].item()),
            "weighted_loss_kl": float(weighted["kl"].item()),
            "weighted_loss_phase": float(weighted["phase"].item()),
            "weighted_loss_factor": float(weighted["factor"].item()),
            "weighted_loss_dataset_residual": float(weighted["dataset_residual"].item()),
            "weighted_loss_align": float(weighted["align"].item()),
            "weighted_loss_gate_entropy": float(weighted["gate_entropy"].item()),
            "weighted_loss_joint_prior": float(weighted["joint_prior"].item()),
            "weighted_loss_temporal_interval": float(weighted_loss_temporal_interval.item()),
            "valid_count_coarse": valid_count["coarse"],
            "valid_count_subgrade": valid_count["subgrade"],
            "valid_count_fine": valid_count["fine"],
            "valid_count_violation": valid_count["violation"],
            "valid_count_rank": valid_count["rank"],
            "valid_count_consistency": valid_count["consistency"],
            "valid_count_kl": valid_count["kl"],
            "valid_count_phase": valid_count["phase"],
            "valid_count_factor": valid_count["factor"],
            "valid_count_dataset_residual": valid_count["dataset_residual"],
            "valid_count_align": valid_count["align"],
            "valid_count_gate_entropy": valid_count["gate_entropy"],
            "valid_count_joint_prior": valid_count["joint_prior"],
            "valid_count_temporal_interval": float(temporal_interval_valid_count),
            "dataset_weight_mean": float(mean_dataset_weight.item()),
            "violation_sample_weight_mean": float(violation_sample_weight.mean().item()),
            "violation_loss_type_id": float({"bce": 0, "focal": 1, "asl": 2, "db": 3}.get(self.violation_loss_type, 0)),
            "violation_asl_gamma_pos": float(self.violation_asl_gamma_pos),
            "violation_asl_gamma_neg": float(self.violation_asl_gamma_neg),
            "violation_asl_clip": float(self.violation_asl_clip),
            "violation_db_use_prior": float(1.0 if self.violation_db_use_prior else 0.0),
            "violation_db_reweight_power": float(self.violation_db_reweight_power),
            "violation_db_neg_margin": float(self.violation_db_neg_margin),
            "violation_db_focal_gamma": float(self.violation_db_focal_gamma),
            "violation_db_focal_alpha": float(self.violation_db_focal_alpha),
            "violation_focal_gamma": float(self.violation_focal_gamma),
            "violation_focal_alpha": float(self.violation_focal_alpha),
            "violation_logit_adjust_tau": float(self.violation_logit_adjust_tau),
            "violation_logit_adjust_mean": float(logit_adjust_mean.item()),
            "temporal_interval_weight": float(self.temporal_interval_weight),
            "temporal_interval_pos_boost": float(self.temporal_interval_pos_boost),
            "joint_prior_cosine": float(joint_prior_cos.item()),
        }
        return total, logs
