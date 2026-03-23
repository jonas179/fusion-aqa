from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_JOINT_NAMES_22: Tuple[str, ...] = (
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


def _normalize_name(name: Any) -> str:
    s = str(name).strip().lower()
    return s.replace("-", "_").replace(" ", "_")


def build_joint_name_list(joints: int, raw_joint_names: Optional[Sequence[Any]] = None) -> List[str]:
    if isinstance(raw_joint_names, (list, tuple)) and len(raw_joint_names) >= joints:
        return [str(x) for x in raw_joint_names[:joints]]
    if joints == len(DEFAULT_JOINT_NAMES_22):
        return list(DEFAULT_JOINT_NAMES_22)
    return [f"joint_{i}" for i in range(joints)]


def build_joint_name_to_idx(joint_names: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for i, name in enumerate(joint_names):
        key = _normalize_name(name)
        out[key] = i
        if key.startswith("left_"):
            out[key.replace("left_", "l_")] = i
        if key.startswith("right_"):
            out[key.replace("right_", "r_")] = i
        if key.startswith("l_"):
            out[key.replace("l_", "left_")] = i
        if key.startswith("r_"):
            out[key.replace("r_", "right_")] = i
    return out


def resolve_joint_index(joint_ref: Any, name_to_idx: Dict[str, int], joints: int) -> int:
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


def _triplet_from_refs(
    refs: Sequence[Any],
    name_to_idx: Dict[str, int],
    joints: int,
    label: str,
) -> Optional[Tuple[int, int, int, str]]:
    if len(refs) < 3:
        return None
    i = resolve_joint_index(refs[0], name_to_idx=name_to_idx, joints=joints)
    j = resolve_joint_index(refs[1], name_to_idx=name_to_idx, joints=joints)
    k = resolve_joint_index(refs[2], name_to_idx=name_to_idx, joints=joints)
    if min(i, j, k) < 0:
        return None
    return (i, j, k, str(label))


def _pair_from_refs(
    refs: Sequence[Any],
    name_to_idx: Dict[str, int],
    joints: int,
    label: str,
) -> Optional[Tuple[int, int, str]]:
    if len(refs) < 2:
        return None
    l_idx = resolve_joint_index(refs[0], name_to_idx=name_to_idx, joints=joints)
    r_idx = resolve_joint_index(refs[1], name_to_idx=name_to_idx, joints=joints)
    if min(l_idx, r_idx) < 0:
        return None
    return (l_idx, r_idx, str(label))


def build_angle_triplets(
    joints: int,
    joint_names: Sequence[str],
    raw_triplets: Optional[Sequence[Any]] = None,
) -> List[Tuple[int, int, int, str]]:
    name_to_idx = build_joint_name_to_idx(joint_names)
    out: List[Tuple[int, int, int, str]] = []
    if isinstance(raw_triplets, (list, tuple)):
        for idx, tri in enumerate(raw_triplets):
            if isinstance(tri, dict):
                refs = tri.get("joints", tri.get("triplet", []))
                label = str(tri.get("name", f"angle_{idx}"))
            elif isinstance(tri, (list, tuple)):
                refs = list(tri[:3])
                label = f"angle_{idx}"
            else:
                continue
            parsed = _triplet_from_refs(refs, name_to_idx=name_to_idx, joints=joints, label=label)
            if parsed is not None:
                out.append(parsed)
    if out:
        return out

    defaults = [
        (("left_hip", "left_knee", "left_ankle"), "left_knee"),
        (("right_hip", "right_knee", "right_ankle"), "right_knee"),
        (("left_shoulder", "left_elbow", "left_wrist"), "left_elbow"),
        (("right_shoulder", "right_elbow", "right_wrist"), "right_elbow"),
        (("left_shoulder", "left_hip", "left_knee"), "left_hip"),
        (("right_shoulder", "right_hip", "right_knee"), "right_hip"),
        (("left_elbow", "left_shoulder", "left_hip"), "left_shoulder"),
        (("right_elbow", "right_shoulder", "right_hip"), "right_shoulder"),
    ]
    for refs, label in defaults:
        parsed = _triplet_from_refs(refs, name_to_idx=name_to_idx, joints=joints, label=label)
        if parsed is not None:
            out.append(parsed)
    return out


def build_symmetry_pairs(
    joints: int,
    joint_names: Sequence[str],
    raw_pairs: Optional[Sequence[Any]] = None,
) -> List[Tuple[int, int, str]]:
    name_to_idx = build_joint_name_to_idx(joint_names)
    out: List[Tuple[int, int, str]] = []
    if isinstance(raw_pairs, (list, tuple)):
        for idx, pair in enumerate(raw_pairs):
            if isinstance(pair, dict):
                refs = pair.get("joints", pair.get("pair", []))
                label = str(pair.get("name", f"sym_{idx}"))
            elif isinstance(pair, (list, tuple)):
                refs = list(pair[:2])
                label = f"sym_{idx}"
            else:
                continue
            parsed = _pair_from_refs(refs, name_to_idx=name_to_idx, joints=joints, label=label)
            if parsed is not None:
                out.append(parsed)
    if out:
        return out

    defaults = [
        (("left_shoulder", "right_shoulder"), "shoulder"),
        (("left_elbow", "right_elbow"), "elbow"),
        (("left_wrist", "right_wrist"), "wrist"),
        (("left_hip", "right_hip"), "hip"),
        (("left_knee", "right_knee"), "knee"),
        (("left_ankle", "right_ankle"), "ankle"),
        (("left_heel", "right_heel"), "heel"),
        (("left_foot_index", "right_foot_index"), "foot_index"),
    ]
    for refs, label in defaults:
        parsed = _pair_from_refs(refs, name_to_idx=name_to_idx, joints=joints, label=label)
        if parsed is not None:
            out.append(parsed)
    return out


class KinematicFeatureBuilder:
    def __init__(
        self,
        joints: int,
        joint_names: Optional[Sequence[Any]] = None,
        angle_triplets: Optional[Sequence[Any]] = None,
        symmetry_pairs: Optional[Sequence[Any]] = None,
    ) -> None:
        self.joints = int(joints)
        self.joint_names = build_joint_name_list(self.joints, raw_joint_names=joint_names)
        self.angle_triplets = build_angle_triplets(
            joints=self.joints,
            joint_names=self.joint_names,
            raw_triplets=angle_triplets,
        )
        self.symmetry_pairs = build_symmetry_pairs(
            joints=self.joints,
            joint_names=self.joint_names,
            raw_pairs=symmetry_pairs,
        )
        self.feature_dim = int(len(self.angle_triplets) * 2 + len(self.symmetry_pairs) + 1)

    @staticmethod
    def _angle_degrees(vec1: torch.Tensor, vec2: torch.Tensor) -> torch.Tensor:
        # vec*: [B,T,3] -> [B,T] in [0, 180].
        eps = 1e-6
        denom = vec1.norm(dim=-1) * vec2.norm(dim=-1)
        denom = denom.clamp_min(eps)
        cos = (vec1 * vec2).sum(dim=-1) / denom
        cos = cos.clamp(-1.0 + eps, 1.0 - eps)
        return torch.rad2deg(torch.acos(cos))

    def extract_angle_degrees(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        for i, j, k, _name in self.angle_triplets:
            a = x[:, :, i, :] - x[:, :, j, :]
            b = x[:, :, k, :] - x[:, :, j, :]
            parts.append(self._angle_degrees(a, b))
        if not parts:
            return x.new_zeros((x.shape[0], x.shape[1], 0))
        return torch.stack(parts, dim=-1)

    def extract_symmetry_gap(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        for li, ri, _name in self.symmetry_pairs:
            gap = torch.linalg.norm(x[:, :, li, :] - x[:, :, ri, :], dim=-1)
            parts.append(gap)
        if not parts:
            return x.new_zeros((x.shape[0], x.shape[1], 0))
        return torch.stack(parts, dim=-1)

    def build_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,J,3] -> features: [B,T,F]
        angle_deg = self.extract_angle_degrees(x)  # [B,T,A]
        if int(angle_deg.shape[-1]) > 0:
            angle_vel = torch.zeros_like(angle_deg)
            angle_vel[:, 1:, :] = angle_deg[:, 1:, :] - angle_deg[:, :-1, :]
        else:
            angle_vel = angle_deg
        sym_gap = self.extract_symmetry_gap(x)  # [B,T,S]
        joint_vel = torch.linalg.norm(x[:, 1:, :, :] - x[:, :-1, :, :], dim=-1).mean(dim=-1, keepdim=True)
        speed = x.new_zeros((x.shape[0], x.shape[1], 1))
        speed[:, 1:, :] = joint_vel
        out = [
            angle_deg / 180.0,
            angle_vel / 180.0,
            sym_gap,
            speed,
        ]
        return torch.cat(out, dim=-1)

    def describe(self) -> Dict[str, Any]:
        return {
            "joints": int(self.joints),
            "joint_names": list(self.joint_names),
            "angle_triplets": [
                {
                    "name": name,
                    "indices": [int(i), int(j), int(k)],
                    "joints": [self.joint_names[int(i)], self.joint_names[int(j)], self.joint_names[int(k)]],
                }
                for i, j, k, name in self.angle_triplets
            ],
            "symmetry_pairs": [
                {
                    "name": name,
                    "indices": [int(l), int(r)],
                    "joints": [self.joint_names[int(l)], self.joint_names[int(r)]],
                }
                for l, r, name in self.symmetry_pairs
            ],
            "feature_dim": int(self.feature_dim),
        }


class _TemporalMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm1d(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,D]
        y = x.transpose(1, 2)  # [B,D,T]
        y = self.conv(y)
        y = self.norm(y)
        y = F.gelu(y)
        y = self.drop(y).transpose(1, 2)
        return x + y


class KinematicStreamEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(int(input_dim), int(hidden_dim))
        self.blocks = nn.ModuleList([_TemporalMLPBlock(hidden_dim=int(hidden_dim), dropout=float(dropout)) for _ in range(int(max(1, num_layers)))])
        self.out_norm = nn.LayerNorm(int(hidden_dim))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B,T,F]
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        h = self.out_norm(h)
        pooled = h.mean(dim=1)
        return h, pooled
