from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fusionaqa.modeling.backbone import GraphTemporalEncoder
from fusionaqa.modeling.daca import DACA, soft_dtw_proxy_distance
from fusionaqa.modeling.dataset_heads import DatasetResidualHeads
from fusionaqa.modeling.factor_head import FactorHead
from fusionaqa.modeling.graph import build_adjacency
from fusionaqa.modeling.heads import CoarseToFineHead, DirectScoreHead, ViolationHead
from fusionaqa.modeling.infogcn_minimal import InfoGCNMinimal
from fusionaqa.modeling.kinematic_stream import (
    KinematicFeatureBuilder,
    KinematicStreamEncoder,
    build_joint_name_to_idx,
    resolve_joint_index,
)
from fusionaqa.modeling.phase_head import PhaseHead
from fusionaqa.modeling.prompt_fusion import PromptFusion


class FusionAQAModel(nn.Module):
    def __init__(self, cfg: Dict) -> None:
        super().__init__()
        data_cfg = cfg["data"]
        model_cfg = cfg["model"]

        self.num_bins = int(data_cfg["num_quality_bins"])
        self.num_actions = int(model_cfg["num_actions"])
        num_violations = len(data_cfg.get("violation_classes", ["generic_incorrect"]))
        self.num_violations = int(num_violations)
        joints = int(data_cfg["joints"])
        input_dim = int(data_cfg["input_dim"])
        hidden_dim = int(model_cfg.get("hidden_dim", 128))
        dropout = float(model_cfg.get("dropout", 0.1))
        self.encoder_type = str(model_cfg.get("encoder_type", "graph_temporal")).strip().lower()
        self.enable_prompt_fusion = bool(model_cfg.get("enable_prompt_fusion", True))
        self.use_variational_bottleneck = bool(model_cfg.get("use_variational_bottleneck", True))
        self.align_mode = str(model_cfg.get("align_mode", "none")).strip().lower()
        if self.align_mode not in {"none", "soft_dtw", "daca"}:
            raise ValueError(f"Unsupported model.align_mode={self.align_mode}")
        self.enable_daca = bool(model_cfg.get("enable_daca", False))
        if self.align_mode == "daca" and not self.enable_daca:
            raise ValueError(
                "model.align_mode=daca requires model.enable_daca=true. "
                "This safeguard prevents accidental DACA activation."
            )
        self.align_alpha = float(model_cfg.get("align_alpha", 0.5))
        self.align_alpha = float(min(1.0, max(0.0, self.align_alpha)))
        self.align_temperature = float(max(1e-4, float(model_cfg.get("align_temperature", 0.2))))
        self.align_gamma = float(max(1e-4, float(model_cfg.get("align_gamma", 0.2))))
        self.align_injection_mode = str(model_cfg.get("align_injection_mode", "residual")).strip().lower()
        if self.align_injection_mode not in {"replace", "residual", "bypass_concat"}:
            raise ValueError(
                f"Unsupported model.align_injection_mode={self.align_injection_mode}. "
                "Expected one of: replace | residual | bypass_concat"
            )
        loss_cfg = cfg.get("loss", {})
        self.align_backbone_detach = bool(loss_cfg.get("align_backbone_detach", False))
        self.align_template_path = str(model_cfg.get("template_bank_path", "")).strip()
        self.align_template_neg_path = str(model_cfg.get("template_bank_neg_path", "")).strip()
        self.align_template_actions = 0
        self.align_template_valid_actions = 0
        self.align_template_multi = False
        self.align_template_candidates = 1
        self.align_bypass_dim = 0
        self.joint_attention_mode = str(model_cfg.get("joint_attention_mode", "none")).strip().lower()
        if self.joint_attention_mode not in {"none", "static", "dynamic"}:
            raise ValueError(
                f"Unsupported model.joint_attention_mode={self.joint_attention_mode}. "
                "Expected one of: none | static | dynamic"
            )
        self.joint_attention_temperature = float(
            max(1e-4, float(model_cfg.get("joint_attention_temperature", 1.0)))
        )
        self.joint_attention_dynamic_scale = float(model_cfg.get("joint_attention_dynamic_scale", 1.0))
        self.joint_gate_action_embed: Optional[nn.Embedding] = None
        self.joint_gate_action_proj: Optional[nn.Linear] = None
        if self.joint_attention_mode != "none":
            joint_hidden = int(max(4, int(model_cfg.get("joint_attention_hidden_dim", 32))))
            self.joint_gate_action_embed = nn.Embedding(self.num_actions, joint_hidden)
            self.joint_gate_action_proj = nn.Linear(joint_hidden, joints)

        self.enable_kinematic_stream = bool(model_cfg.get("enable_kinematic_stream", False))
        self.kinematic_only = bool(model_cfg.get("kinematic_only", False))
        if self.kinematic_only:
            self.enable_kinematic_stream = True
        self.kinematic_fusion_mode = str(model_cfg.get("kinematic_fusion_mode", "concat")).strip().lower()
        if self.kinematic_fusion_mode not in {"add", "concat", "gate"}:
            raise ValueError(
                f"Unsupported model.kinematic_fusion_mode={self.kinematic_fusion_mode}. "
                "Expected one of: add | concat | gate"
            )
        self.kinematic_stream_num_layers = int(max(1, int(model_cfg.get("kinematic_stream_num_layers", 2))))
        self.kinematic_stream_dropout = float(model_cfg.get("kinematic_stream_dropout", dropout))
        raw_joint_names = model_cfg.get("joint_names", data_cfg.get("joint_names"))
        raw_angle_triplets = model_cfg.get("angle_triplets", data_cfg.get("angle_triplets"))
        raw_symmetry_pairs = model_cfg.get("symmetry_pairs", data_cfg.get("symmetry_pairs"))
        self.kinematic_builder = KinematicFeatureBuilder(
            joints=joints,
            joint_names=raw_joint_names,
            angle_triplets=raw_angle_triplets,
            symmetry_pairs=raw_symmetry_pairs,
        )
        self.joint_name_to_idx = build_joint_name_to_idx(self.kinematic_builder.joint_names)
        self.kinematic_stream: Optional[KinematicStreamEncoder] = None
        self.kinematic_fuse_proj: Optional[nn.Sequential] = None
        self.kinematic_gate: Optional[nn.Sequential] = None

        if self.encoder_type in {"infogcn", "infogcn_minimal"}:
            infogcn_noise_ratio = float(model_cfg.get("infogcn_noise_ratio", 0.1))
            if not self.use_variational_bottleneck:
                infogcn_noise_ratio = 0.0
            self.encoder = InfoGCNMinimal(
                num_class=self.num_bins,
                num_point=joints,
                num_person=1,
                in_channels=input_dim,
                drop_out=dropout,
                num_head=int(model_cfg.get("infogcn_num_heads", 3)),
                noise_ratio=infogcn_noise_ratio,
                k=int(model_cfg.get("infogcn_k_hop", 1)),
            )
            self.encoder_feature_dim = int(self.encoder.feature_dim)
            if self.enable_prompt_fusion:
                # InfoGCN minimal currently does not expose native temporal tokens.
                # Keep default stable path: disable prompt fusion in infogcn mode.
                self.enable_prompt_fusion = False
            if self.align_mode != "none":
                # InfoGCN path has no reliable temporal tokens for alignment.
                self.align_mode = "none"
        else:
            graph_topology = str(data_cfg.get("graph_topology", "default"))
            adjacency = build_adjacency(joints, topology=graph_topology)
            self.encoder = GraphTemporalEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=int(model_cfg["num_layers"]),
                adjacency=adjacency,
                dropout=dropout,
                use_variational_bottleneck=self.use_variational_bottleneck,
            )
            self.encoder_feature_dim = int(hidden_dim)

        if self.enable_kinematic_stream:
            self.kinematic_stream = KinematicStreamEncoder(
                input_dim=int(self.kinematic_builder.feature_dim),
                hidden_dim=self.encoder_feature_dim,
                dropout=self.kinematic_stream_dropout,
                num_layers=self.kinematic_stream_num_layers,
            )
            if self.kinematic_fusion_mode == "concat":
                self.kinematic_fuse_proj = nn.Sequential(
                    nn.Linear(self.encoder_feature_dim * 2, self.encoder_feature_dim),
                    nn.GELU(),
                    nn.Linear(self.encoder_feature_dim, self.encoder_feature_dim),
                )
            elif self.kinematic_fusion_mode == "gate":
                self.kinematic_gate = nn.Sequential(
                    nn.Linear(self.encoder_feature_dim * 2, self.encoder_feature_dim),
                    nn.GELU(),
                    nn.Linear(self.encoder_feature_dim, 1),
                )

        self.daca: Optional[DACA] = None
        if self.align_mode == "daca":
            self.daca = DACA(
                d_model=self.encoder_feature_dim,
                n_heads=int(model_cfg.get("align_num_heads", 4)),
                dropout=dropout,
                tau_init=float(model_cfg.get("align_tau_init", 1.0)),
                dev_mode=str(model_cfg.get("daca_dev_mode", "legacy")),
            )
        if self.align_mode != "none" and self.align_injection_mode == "bypass_concat":
            self.align_bypass_dim = int(self.encoder_feature_dim)
        self._init_template_bank(
            joints=joints,
            input_dim=input_dim,
            expected_actions=int(model_cfg.get("num_actions", self.num_actions)),
        )

        self.prompt_fusion: Optional[PromptFusion] = None
        if self.enable_prompt_fusion:
            self.prompt_fusion = PromptFusion(
                num_actions=self.num_actions,
                prompt_tokens=int(model_cfg["prompt_tokens"]),
                hidden_dim=self.encoder_feature_dim,
                kinematic_prompt_dim=int(model_cfg.get("kinematic_prompt_dim", 8)),
                num_heads=int(model_cfg.get("prompt_heads", 4)),
                dropout=dropout,
            )
        self.score_head_type = str(model_cfg.get("score_head_type", "prototype")).strip().lower()
        self.score_head_use_kinematic_aux = bool(model_cfg.get("score_head_use_kinematic_aux", False))
        self.score_head_use_pooled = bool(model_cfg.get("score_head_use_pooled", True))
        self.score_head_linear_only = bool(model_cfg.get("score_head_linear_only", False))
        self.score_head_output_activation = str(model_cfg.get("score_head_output_activation", "sigmoid"))
        self.score_head_action_emb_dim = int(max(0, int(model_cfg.get("score_head_action_emb_dim", 0))))
        self.score_head_action_embed: Optional[nn.Embedding] = None
        self.align_side_proj: Optional[nn.Linear] = None
        self.violation_head_use_score_features = bool(model_cfg.get("violation_head_use_score_features", False))
        self.enable_action_specific_violation_head = bool(
            model_cfg.get("enable_action_specific_violation_head", False)
        )
        self.action_specific_violation_use_global_residual = bool(
            model_cfg.get("action_specific_violation_use_global_residual", True)
        )
        self.enable_temporal_violation_head = bool(model_cfg.get("enable_temporal_violation_head", False))
        self.temporal_violation_topk_ratio = float(model_cfg.get("temporal_violation_topk_ratio", 0.2))
        self.temporal_violation_topk_ratio = float(min(1.0, max(0.01, self.temporal_violation_topk_ratio)))
        self.temporal_violation_alpha = float(model_cfg.get("temporal_violation_alpha", 0.5))
        self.enable_explicit_violation_features = bool(model_cfg.get("enable_explicit_violation_features", False))
        self.explicit_violation_feature_scale = float(
            max(0.0, float(model_cfg.get("explicit_violation_feature_scale", 1.0)))
        )
        self.explicit_violation_proj_dim = int(max(4, int(model_cfg.get("explicit_violation_proj_dim", 32))))
        self.explicit_violation_dropout = float(model_cfg.get("explicit_violation_dropout", dropout))
        self.explicit_violation_feature_version = str(
            model_cfg.get("explicit_violation_feature_version", "v1")
        ).strip().lower()
        if self.explicit_violation_feature_version not in {"v1", "v2"}:
            self.explicit_violation_feature_version = "v1"
        self.explicit_violation_raw_dim = 16 if self.explicit_violation_feature_version == "v1" else 48
        self.explicit_violation_proj: Optional[nn.Module] = None
        self.enable_action_violation_mask = bool(model_cfg.get("enable_action_violation_mask", False))
        self.action_violation_mask_logit_fill = float(model_cfg.get("action_violation_mask_logit_fill", -12.0))
        self.register_buffer("action_violation_mask_tensor", torch.empty(0), persistent=False)
        self._init_action_violation_mask(cfg=cfg)
        if self.score_head_type in {"direct", "mlp"}:
            aux_dim = int(model_cfg.get("kinematic_prompt_dim", 8)) if self.score_head_use_kinematic_aux else 0
            if self.score_head_action_emb_dim > 0:
                self.score_head_action_embed = nn.Embedding(self.num_actions, self.score_head_action_emb_dim)
                aux_dim += self.score_head_action_emb_dim
            aux_dim += int(self.align_bypass_dim)
            base_dim = self.encoder_feature_dim if self.score_head_use_pooled else 0
            self.coarse_fine = DirectScoreHead(
                hidden_dim=self.encoder_feature_dim,
                num_bins=self.num_bins,
                num_subgrades=int(model_cfg.get("num_subgrades", 21)),
                base_dim=base_dim,
                aux_dim=aux_dim,
                dropout=dropout,
                linear_only=self.score_head_linear_only,
                output_activation=self.score_head_output_activation,
            )
        else:
            self.coarse_fine = CoarseToFineHead(
                hidden_dim=self.encoder_feature_dim,
                num_bins=self.num_bins,
                num_subgrades=int(model_cfg.get("num_subgrades", 21)),
            )
            if self.align_bypass_dim > 0:
                self.align_side_proj = nn.Linear(self.align_bypass_dim, self.encoder_feature_dim)
        violation_in_dim = self.encoder_feature_dim
        if self.violation_head_use_score_features and self.score_head_type in {"direct", "mlp"}:
            violation_in_dim = int(self.coarse_fine.in_dim)  # type: ignore[attr-defined]
        if self.enable_explicit_violation_features:
            self.explicit_violation_proj = nn.Sequential(
                nn.Linear(int(self.explicit_violation_raw_dim), int(self.explicit_violation_proj_dim)),
                nn.GELU(),
                nn.Dropout(float(self.explicit_violation_dropout)),
                nn.Linear(int(self.explicit_violation_proj_dim), int(self.explicit_violation_proj_dim)),
                nn.GELU(),
            )
            violation_in_dim += int(self.explicit_violation_proj_dim)
        self.violation = ViolationHead(hidden_dim=violation_in_dim, num_violations=num_violations)
        self.temporal_violation_head: Optional[nn.Module] = None
        if self.enable_temporal_violation_head:
            temporal_hidden = int(max(0, int(model_cfg.get("temporal_violation_hidden_dim", 0))))
            if temporal_hidden > 0:
                self.temporal_violation_head = nn.Sequential(
                    nn.Linear(self.encoder_feature_dim, temporal_hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(temporal_hidden, num_violations),
                )
            else:
                self.temporal_violation_head = nn.Linear(self.encoder_feature_dim, num_violations)
        self.violation_action_heads: Optional[nn.ModuleList] = None
        if self.enable_action_specific_violation_head:
            self.violation_action_heads = nn.ModuleList(
                [
                    ViolationHead(hidden_dim=violation_in_dim, num_violations=num_violations)
                    for _ in range(int(self.num_actions))
                ]
            )
        self.enable_internal_heads = bool(model_cfg.get("enable_internal_heads", False))
        self.use_dataset_heads = bool(model_cfg.get("use_dataset_heads", False))
        self.phase_head: Optional[PhaseHead] = None
        self.factor_head: Optional[FactorHead] = None
        self.dataset_heads: Optional[DatasetResidualHeads] = None
        if self.enable_internal_heads:
            internal_dropout = float(model_cfg.get("internal_heads_dropout", dropout))
            self.phase_head = PhaseHead(
                hidden_dim=self.encoder_feature_dim,
                num_phases=int(model_cfg.get("phase_bins", 4)),
                dropout=internal_dropout,
            )
            self.factor_head = FactorHead(
                hidden_dim=self.encoder_feature_dim,
                factor_dim=int(model_cfg.get("factor_dim", 8)),
                dropout=internal_dropout,
            )
            if self.use_dataset_heads:
                self.dataset_heads = DatasetResidualHeads(
                    hidden_dim=self.encoder_feature_dim,
                    dataset_ids=model_cfg.get("dataset_head_ids", []),
                    out_dim=int(model_cfg.get("dataset_head_out_dim", 1)),
                    dropout=internal_dropout,
                )

        self.ssl_projector = nn.Sequential(
            nn.Linear(self.encoder_feature_dim, self.encoder_feature_dim),
            nn.GELU(),
            nn.Linear(self.encoder_feature_dim, self.encoder_feature_dim),
        )
        self.merge = nn.Sequential(
            nn.Linear(self.encoder_feature_dim * 2, self.encoder_feature_dim),
            nn.GELU(),
            nn.Linear(self.encoder_feature_dim, self.encoder_feature_dim),
        )

    def _init_action_violation_mask(self, cfg: Dict) -> None:
        if not self.enable_action_violation_mask:
            return
        model_cfg = cfg.get("model", {})
        data_cfg = cfg.get("data", {})
        raw = model_cfg.get("action_violation_mask", data_cfg.get("action_violation_mask"))
        if not isinstance(raw, (list, tuple)):
            self.enable_action_violation_mask = False
            return
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 2:
            self.enable_action_violation_mask = False
            return
        out = np.ones((int(self.num_actions), int(self.num_violations)), dtype=np.float32)
        a = min(int(out.shape[0]), int(arr.shape[0]))
        c = min(int(out.shape[1]), int(arr.shape[1]))
        out[:a, :c] = arr[:a, :c]
        zero_rows = np.where(out.sum(axis=1) <= 0.0)[0]
        if int(len(zero_rows)) > 0:
            out[zero_rows, :] = 1.0
        out = np.clip(out, 0.0, 1.0)
        self.action_violation_mask_tensor = torch.from_numpy(out.astype(np.float32))

    def _init_template_bank(self, joints: int, input_dim: int, expected_actions: int) -> None:
        if self.align_mode == "none":
            return
        def _load_bank(path_str: str, path_name: str) -> Tuple[Optional[torch.Tensor], int]:
            if not path_str:
                return None, 0
            p = Path(path_str)
            if not p.exists():
                return None, 0
            arr = np.load(str(p))
            if arr.ndim not in (4, 5):
                raise ValueError(
                    f"{path_name} must be [A,T,J,C] or [A,K,T,J,C], got shape={arr.shape} at {p}"
                )
            if arr.ndim == 4:
                j_dim, c_dim = int(arr.shape[2]), int(arr.shape[3])
            else:
                j_dim, c_dim = int(arr.shape[3]), int(arr.shape[4])
            if j_dim != int(joints) or c_dim != int(input_dim):
                raise ValueError(
                    f"Template shape mismatch for {path_name}: expected joints={joints}, input_dim={input_dim}, "
                    f"got {arr.shape}"
                )
            return torch.from_numpy(arr.astype(np.float32)), int(arr.shape[0])

        def _pad_actions(bank_tensor: torch.Tensor, target_actions: int) -> torch.Tensor:
            if int(bank_tensor.shape[0]) >= int(target_actions):
                return bank_tensor
            pad_shape = [int(target_actions) - int(bank_tensor.shape[0]), *list(bank_tensor.shape[1:])]
            pad = torch.zeros(*pad_shape, dtype=bank_tensor.dtype)
            return torch.cat([bank_tensor, pad], dim=0)

        def _build_masks(bank_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            if bank_tensor.ndim == 4:
                cand_mask = torch.ones((bank_tensor.shape[0], 1), dtype=torch.bool)
                action_valid = bank_tensor.abs().sum(dim=(1, 2, 3)) > 0.0
                return cand_mask, action_valid
            cand_mask = bank_tensor.abs().sum(dim=(2, 3, 4)) > 0.0
            action_valid = cand_mask.any(dim=1)
            return cand_mask, action_valid

        bank, source_actions = _load_bank(self.align_template_path, "template_bank_path")
        if bank is None:
            # No positive template file -> disable alignment safely.
            self.align_mode = "none"
            return

        bank = _pad_actions(bank, target_actions=int(expected_actions))
        self.align_template_actions = int(bank.shape[0])
        self.align_template_valid_actions = int(min(source_actions, int(bank.shape[0])))
        self.align_template_multi = bool(bank.ndim == 5)
        self.align_template_candidates = int(bank.shape[1]) if self.align_template_multi else 1
        pos_cand_mask, pos_action_valid_mask = _build_masks(bank)
        self.register_buffer("template_candidate_mask", pos_cand_mask, persistent=False)
        self.register_buffer("template_action_valid_mask", pos_action_valid_mask, persistent=False)
        self.register_buffer("template_bank", bank, persistent=False)

        neg_bank, neg_source_actions = _load_bank(self.align_template_neg_path, "template_bank_neg_path")
        if isinstance(neg_bank, torch.Tensor):
            if int(neg_bank.ndim) != int(bank.ndim):
                raise ValueError(
                    f"template_bank_neg_path ndim must match template_bank_path, got "
                    f"neg={neg_bank.shape} pos={bank.shape}"
                )
            if neg_bank.ndim == 4:
                if tuple(neg_bank.shape[1:]) != tuple(bank.shape[1:]):
                    raise ValueError(
                        f"template_bank_neg_path shape mismatch: neg={neg_bank.shape}, pos={bank.shape}"
                    )
            else:
                if tuple(neg_bank.shape[2:]) != tuple(bank.shape[2:]):
                    raise ValueError(
                        f"template_bank_neg_path temporal/joint/channel mismatch: neg={neg_bank.shape}, pos={bank.shape}"
                    )
            neg_bank = _pad_actions(neg_bank, target_actions=int(expected_actions))
            neg_cand_mask, neg_action_valid_mask = _build_masks(neg_bank)
            self.register_buffer("template_bank_neg", neg_bank, persistent=False)
            self.register_buffer("template_neg_candidate_mask", neg_cand_mask, persistent=False)
            self.register_buffer("template_neg_action_valid_mask", neg_action_valid_mask, persistent=False)
            self.align_template_neg_valid_actions = int(min(neg_source_actions, int(neg_bank.shape[0])))
        else:
            self.align_template_neg_valid_actions = 0

        # Cross-action fallback index from positive templates.
        neg_idx = torch.arange(int(bank.shape[0]), dtype=torch.long)
        valid_actions = min(int(source_actions), int(bank.shape[0]))
        if valid_actions > 1:
            if bank.ndim == 4:
                centroids = bank[:valid_actions].mean(dim=1).reshape(valid_actions, -1)
            else:
                valid_mask = self.template_candidate_mask[:valid_actions].float().unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                denom = valid_mask.sum(dim=1).squeeze(-1).squeeze(-1).squeeze(-1).clamp_min(1.0) * float(bank.shape[2])
                centroids = (bank[:valid_actions] * valid_mask).sum(dim=(1, 2)) / denom.view(-1, 1, 1)
                centroids = centroids.reshape(valid_actions, -1)
            dist = torch.cdist(centroids, centroids, p=2)
            eye = torch.eye(valid_actions, dtype=torch.bool, device=dist.device)
            dist = dist.masked_fill(eye, float("inf"))
            neg_idx[:valid_actions] = dist.argmin(dim=1).to(dtype=torch.long)
        self.register_buffer("template_neg_action_index", neg_idx, persistent=False)

    @staticmethod
    def _temporal_resize(seq: torch.Tensor, target_t: int) -> torch.Tensor:
        # seq: [B, T, J, C] -> [B, target_t, J, C]
        b, t, j, c = seq.shape
        if int(t) == int(target_t):
            return seq
        x = seq.permute(0, 2, 3, 1).reshape(b, j * c, t)
        x = F.interpolate(x, size=int(target_t), mode="linear", align_corners=False)
        return x.reshape(b, j, c, int(target_t)).permute(0, 3, 1, 2).contiguous()

    @classmethod
    def _temporal_resize_candidates(cls, seq: torch.Tensor, target_t: int) -> torch.Tensor:
        # seq: [B, K, T, J, C] -> [B, K, target_t, J, C]
        b, k, t, j, c = seq.shape
        if int(t) == int(target_t):
            return seq
        flat = seq.reshape(b * k, t, j, c)
        out = cls._temporal_resize(flat, target_t=target_t)
        return out.reshape(b, k, target_t, j, c)

    @staticmethod
    def _select_best_candidate(
        candidates: torch.Tensor,
        x_input: torch.Tensor,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # candidates: [B,K,T,J,C], x_input: [B,T,J,C], cand_mask: [B,K]
        dist = (candidates - x_input.unsqueeze(1)).pow(2).mean(dim=(2, 3, 4))  # [B,K]
        if isinstance(cand_mask, torch.Tensor):
            dist = dist.masked_fill(~cand_mask, 1e6)
        best_idx = dist.argmin(dim=1)  # [B]
        b_index = torch.arange(candidates.shape[0], device=candidates.device, dtype=torch.long)
        return candidates[b_index, best_idx]

    def _encode_sequence_tokens(self, seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.encoder_type in {"infogcn", "infogcn_minimal"}:
            x_ig = seq.permute(0, 3, 1, 2).unsqueeze(-1).contiguous()
            pooled_or_z, mu, logvar = self.encoder.forward_features(x_ig)  # type: ignore[attr-defined]
            temporal_tokens = pooled_or_z.unsqueeze(1).expand(-1, seq.shape[1], -1)
            return temporal_tokens, pooled_or_z, mu, logvar
        return self.encoder(seq)

    def _inject_alignment_tokens(self, base_tokens: torch.Tensor, aligned_tokens: torch.Tensor) -> torch.Tensor:
        if self.align_injection_mode == "replace":
            return aligned_tokens
        if self.align_injection_mode == "bypass_concat":
            return base_tokens
        # residual (default): current stable behavior
        return (1.0 - self.align_alpha) * base_tokens + self.align_alpha * aligned_tokens

    def _gather_reference_sequences(
        self,
        action_ids: torch.Tensor,
        x_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bank = getattr(self, "template_bank", None)
        if not isinstance(bank, torch.Tensor) or self.align_template_actions <= 0:
            invalid = torch.zeros_like(action_ids, dtype=torch.bool)
            return x_input, x_input, invalid
        max_idx = int(self.align_template_actions - 1)
        safe_ids = action_ids.clamp(min=0, max=max_idx)
        valid_actions = int(self.align_template_valid_actions if self.align_template_valid_actions > 0 else self.align_template_actions)
        invalid = (action_ids < 0) | (action_ids >= valid_actions)
        neg_bank = getattr(self, "template_bank_neg", None)
        if bank.ndim == 4:
            ref_pos = bank.index_select(0, safe_ids)
            if ref_pos.shape[1] != x_input.shape[1]:
                ref_pos = self._temporal_resize(ref_pos, target_t=int(x_input.shape[1]))
            pos_valid_all = getattr(self, "template_action_valid_mask", None)
            if isinstance(pos_valid_all, torch.Tensor):
                pos_valid = pos_valid_all.index_select(0, safe_ids).to(device=invalid.device)
                invalid = invalid | (~pos_valid)

            neg_actions = self.template_neg_action_index.index_select(0, safe_ids)
            ref_neg_cross = bank.index_select(0, neg_actions)
            if ref_neg_cross.shape[1] != x_input.shape[1]:
                ref_neg_cross = self._temporal_resize(ref_neg_cross, target_t=int(x_input.shape[1]))
            ref_neg = ref_neg_cross
            if isinstance(neg_bank, torch.Tensor):
                ref_neg_same = neg_bank.index_select(0, safe_ids)
                if ref_neg_same.shape[1] != x_input.shape[1]:
                    ref_neg_same = self._temporal_resize(ref_neg_same, target_t=int(x_input.shape[1]))
                neg_valid_all = getattr(self, "template_neg_action_valid_mask", None)
                neg_valid = torch.ones_like(invalid, dtype=torch.bool)
                if isinstance(neg_valid_all, torch.Tensor):
                    neg_valid = neg_valid_all.index_select(0, safe_ids).to(device=invalid.device)
                ref_neg = ref_neg_cross.clone()
                ref_neg[neg_valid] = ref_neg_same[neg_valid]
        else:
            cand_mask_all = getattr(self, "template_candidate_mask", None)
            pos_cands = bank.index_select(0, safe_ids)  # [B,K,T,J,C]
            if pos_cands.shape[2] != x_input.shape[1]:
                pos_cands = self._temporal_resize_candidates(pos_cands, target_t=int(x_input.shape[1]))
            pos_mask = None
            if isinstance(cand_mask_all, torch.Tensor):
                pos_mask = cand_mask_all.index_select(0, safe_ids).to(device=pos_cands.device)
                invalid = invalid | (~pos_mask.any(dim=1))
            ref_pos = self._select_best_candidate(pos_cands, x_input=x_input, cand_mask=pos_mask)

            neg_actions = self.template_neg_action_index.index_select(0, safe_ids)
            neg_cands_cross = bank.index_select(0, neg_actions)
            if neg_cands_cross.shape[2] != x_input.shape[1]:
                neg_cands_cross = self._temporal_resize_candidates(neg_cands_cross, target_t=int(x_input.shape[1]))
            neg_cross_mask = None
            if isinstance(cand_mask_all, torch.Tensor):
                neg_cross_mask = cand_mask_all.index_select(0, neg_actions).to(device=neg_cands_cross.device)
            ref_neg_cross = self._select_best_candidate(neg_cands_cross, x_input=x_input, cand_mask=neg_cross_mask)
            ref_neg = ref_neg_cross
            if isinstance(neg_bank, torch.Tensor):
                neg_mask_all = getattr(self, "template_neg_candidate_mask", None)
                neg_cands_same = neg_bank.index_select(0, safe_ids)
                if neg_cands_same.shape[2] != x_input.shape[1]:
                    neg_cands_same = self._temporal_resize_candidates(neg_cands_same, target_t=int(x_input.shape[1]))
                neg_same_mask = None
                neg_same_valid = torch.ones_like(invalid, dtype=torch.bool)
                if isinstance(neg_mask_all, torch.Tensor):
                    neg_same_mask = neg_mask_all.index_select(0, safe_ids).to(device=neg_cands_same.device)
                    neg_same_valid = neg_same_mask.any(dim=1).to(device=invalid.device)
                ref_neg_same = self._select_best_candidate(neg_cands_same, x_input=x_input, cand_mask=neg_same_mask)
                ref_neg = ref_neg_cross.clone()
                ref_neg[neg_same_valid] = ref_neg_same[neg_same_valid]

        if bool(invalid.any()):
            ref_pos = ref_pos.clone()
            ref_neg = ref_neg.clone()
            ref_pos[invalid] = x_input[invalid]
            ref_neg[invalid] = x_input[invalid]
        return (
            ref_pos.to(device=x_input.device, dtype=x_input.dtype),
            ref_neg.to(device=x_input.device, dtype=x_input.dtype),
            invalid,
        )

    @staticmethod
    def _kinematic_stats(x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C]
        vel = x[:, 1:] - x[:, :-1]  # [B, T-1, J, C]
        acc = vel[:, 1:] - vel[:, :-1] if vel.shape[1] > 1 else torch.zeros_like(vel[:, :1])
        if acc.shape[1] > 1:
            jerk = torch.abs(acc[:, 1:] - acc[:, :-1]).mean(dim=(1, 2, 3))
        else:
            jerk = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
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
                jerk,
            ],
            dim=1,
        )
        return stats

    @staticmethod
    def _pair_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.linalg.norm(a - b, dim=-1)

    @staticmethod
    def _angle_degrees(vec1: torch.Tensor, vec2: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        denom = vec1.norm(dim=-1) * vec2.norm(dim=-1)
        denom = denom.clamp_min(eps)
        cos = (vec1 * vec2).sum(dim=-1) / denom
        cos = cos.clamp(-1.0 + eps, 1.0 - eps)
        return torch.rad2deg(torch.acos(cos))

    def _joint_idx(self, joint_ref: str, fallback: int) -> int:
        joints = int(len(self.kinematic_builder.joint_names))
        idx = resolve_joint_index(joint_ref, name_to_idx=self.joint_name_to_idx, joints=joints)
        if idx >= 0:
            return int(idx)
        return int(min(max(0, int(fallback)), max(0, joints - 1)))

    def _extract_explicit_violation_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,J,C] -> [B, F]
        bsz = int(x.shape[0])
        if bsz <= 0:
            return x.new_zeros((0, int(self.explicit_violation_raw_dim)))

        li_sh = self._joint_idx("left_shoulder", 1)
        li_el = self._joint_idx("left_elbow", 2)
        li_wr = self._joint_idx("left_wrist", 3)
        li_hip = self._joint_idx("left_hip", 11)
        li_knee = self._joint_idx("left_knee", 12)
        li_ankle = self._joint_idx("left_ankle", 13)

        ri_sh = self._joint_idx("right_shoulder", 6)
        ri_el = self._joint_idx("right_elbow", 7)
        ri_wr = self._joint_idx("right_wrist", 8)
        ri_hip = self._joint_idx("right_hip", 16)
        ri_knee = self._joint_idx("right_knee", 17)
        ri_ankle = self._joint_idx("right_ankle", 18)

        l_sh = x[:, :, li_sh, :]
        l_el = x[:, :, li_el, :]
        l_wr = x[:, :, li_wr, :]
        l_hip = x[:, :, li_hip, :]
        l_knee = x[:, :, li_knee, :]
        l_ankle = x[:, :, li_ankle, :]

        r_sh = x[:, :, ri_sh, :]
        r_el = x[:, :, ri_el, :]
        r_wr = x[:, :, ri_wr, :]
        r_hip = x[:, :, ri_hip, :]
        r_knee = x[:, :, ri_knee, :]
        r_ankle = x[:, :, ri_ankle, :]

        hip_w = self._pair_distance(l_hip, r_hip)  # [B,T]
        knee_w = self._pair_distance(l_knee, r_knee)
        ankle_w = self._pair_distance(l_ankle, r_ankle)

        hip_w_mean = hip_w.mean(dim=1)
        hip_w_std = hip_w.std(dim=1, unbiased=False)
        scale_bt = hip_w_mean.clamp_min(1e-4).unsqueeze(1)

        knee_ratio = knee_w / scale_bt
        ankle_ratio = ankle_w / scale_bt
        knee_ankle_offset = 0.5 * (
            self._pair_distance(l_knee, l_ankle) + self._pair_distance(r_knee, r_ankle)
        ) / scale_bt

        l_knee_angle = self._angle_degrees(l_hip - l_knee, l_ankle - l_knee) / 180.0
        r_knee_angle = self._angle_degrees(r_hip - r_knee, r_ankle - r_knee) / 180.0
        knee_angle = 0.5 * (l_knee_angle + r_knee_angle)

        l_elbow_angle = self._angle_degrees(l_sh - l_el, l_wr - l_el) / 180.0
        r_elbow_angle = self._angle_degrees(r_sh - r_el, r_wr - r_el) / 180.0
        elbow_angle = 0.5 * (l_elbow_angle + r_elbow_angle)

        elbow_shoulder_dist = 0.5 * (
            self._pair_distance(l_el, l_sh) + self._pair_distance(r_el, r_sh)
        ) / scale_bt
        wrist_shoulder_dist = 0.5 * (
            self._pair_distance(l_wr, l_sh) + self._pair_distance(r_wr, r_sh)
        ) / scale_bt

        hip_center = 0.5 * (l_hip + r_hip)
        shoulder_center = 0.5 * (l_sh + r_sh)
        trunk = shoulder_center - hip_center
        trunk_len = torch.linalg.norm(trunk, dim=-1) / scale_bt
        if int(x.shape[-1]) >= 2:
            up = torch.zeros_like(trunk)
            up[..., 1] = 1.0
            trunk_tilt = self._angle_degrees(trunk, up) / 180.0
        else:
            trunk_tilt = torch.zeros_like(trunk_len)

        knee_asym = (self._pair_distance(l_hip, l_knee) - self._pair_distance(r_hip, r_knee)).abs() / scale_bt
        elbow_asym = (l_elbow_angle - r_elbow_angle).abs()

        base_features: List[torch.Tensor] = [
            hip_w_mean,
            hip_w_std,
            knee_ratio.mean(dim=1),
            knee_ratio.std(dim=1, unbiased=False),
            ankle_ratio.mean(dim=1),
            ankle_ratio.std(dim=1, unbiased=False),
            knee_ankle_offset.mean(dim=1),
            knee_ankle_offset.std(dim=1, unbiased=False),
            knee_angle.mean(dim=1),
            knee_angle.std(dim=1, unbiased=False),
            elbow_angle.mean(dim=1),
            elbow_angle.std(dim=1, unbiased=False),
            elbow_shoulder_dist.mean(dim=1),
            wrist_shoulder_dist.mean(dim=1),
            trunk_len.mean(dim=1),
            0.5 * (trunk_tilt.mean(dim=1) + knee_asym.mean(dim=1) + elbow_asym.mean(dim=1)),
        ]
        if self.explicit_violation_feature_version == "v1":
            features = torch.stack(base_features, dim=1)
            return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        # v2: directional features for inward/forward/elbow positioning errors.
        if int(x.shape[-1]) >= 1:
            l_knee_x = l_knee[..., 0]
            r_knee_x = r_knee[..., 0]
            l_ankle_x = l_ankle[..., 0]
            r_ankle_x = r_ankle[..., 0]
            l_hip_x = l_hip[..., 0]
            r_hip_x = r_hip[..., 0]
            l_sh_x = l_sh[..., 0]
            r_sh_x = r_sh[..., 0]
            l_el_x = l_el[..., 0]
            r_el_x = r_el[..., 0]
            l_wr_x = l_wr[..., 0]
            r_wr_x = r_wr[..., 0]
        else:
            l_knee_x = r_knee_x = l_ankle_x = r_ankle_x = l_hip_x = r_hip_x = x.new_zeros((bsz, x.shape[1]))
            l_sh_x = r_sh_x = l_el_x = r_el_x = l_wr_x = r_wr_x = l_knee_x

        if int(x.shape[-1]) >= 2:
            l_knee_y = l_knee[..., 1]
            r_knee_y = r_knee[..., 1]
            l_ankle_y = l_ankle[..., 1]
            r_ankle_y = r_ankle[..., 1]
            l_sh_y = l_sh[..., 1]
            r_sh_y = r_sh[..., 1]
            l_wr_y = l_wr[..., 1]
            r_wr_y = r_wr[..., 1]
        else:
            l_knee_y = r_knee_y = l_ankle_y = r_ankle_y = l_sh_y = r_sh_y = l_wr_y = r_wr_y = x.new_zeros(
                (bsz, x.shape[1])
            )

        if int(x.shape[-1]) >= 3:
            l_knee_z = l_knee[..., 2]
            r_knee_z = r_knee[..., 2]
            l_ankle_z = l_ankle[..., 2]
            r_ankle_z = r_ankle[..., 2]
            l_hip_z = l_hip[..., 2]
            r_hip_z = r_hip[..., 2]
            trunk_z = trunk[..., 2]
        else:
            l_knee_z = r_knee_z = l_ankle_z = r_ankle_z = l_hip_z = r_hip_z = trunk[..., 0] * 0.0
            trunk_z = l_knee_z

        scale_bt_safe = scale_bt.clamp_min(1e-4)
        hip_mid_x = 0.5 * (l_hip_x + r_hip_x)
        ankle_mid_x = 0.5 * (l_ankle_x + r_ankle_x)

        knee_midline = 0.5 * ((l_knee_x - hip_mid_x).abs() + (r_knee_x - hip_mid_x).abs()) / scale_bt_safe
        ankle_midline = 0.5 * ((l_ankle_x - hip_mid_x).abs() + (r_ankle_x - hip_mid_x).abs()) / scale_bt_safe
        knee_over_ankle_x = 0.5 * ((l_knee_x - l_ankle_x).abs() + (r_knee_x - r_ankle_x).abs()) / scale_bt_safe
        knee_over_ankle_z = 0.5 * ((l_knee_z - l_ankle_z).abs() + (r_knee_z - r_ankle_z).abs()) / scale_bt_safe
        knee_over_hip_z = 0.5 * ((l_knee_z - l_hip_z).abs() + (r_knee_z - r_hip_z).abs()) / scale_bt_safe
        elbow_wrist_x = 0.5 * ((l_el_x - l_wr_x).abs() + (r_el_x - r_wr_x).abs()) / scale_bt_safe
        elbow_shoulder_x = 0.5 * ((l_el_x - l_sh_x).abs() + (r_el_x - r_sh_x).abs()) / scale_bt_safe
        wrist_shoulder_y = 0.5 * ((l_wr_y - l_sh_y) + (r_wr_y - r_sh_y)) / scale_bt_safe
        knee_depth_y = 0.5 * ((l_knee_y - l_ankle_y) + (r_knee_y - r_ankle_y)) / scale_bt_safe
        trunk_forward = trunk_z / scale_bt_safe
        knee_to_ankle_mid_x = (0.5 * (l_knee_x + r_knee_x) - ankle_mid_x).abs() / scale_bt_safe

        v2_features: List[torch.Tensor] = [
            knee_midline.mean(dim=1),
            knee_midline.std(dim=1, unbiased=False),
            ankle_midline.mean(dim=1),
            ankle_midline.std(dim=1, unbiased=False),
            knee_over_ankle_x.mean(dim=1),
            knee_over_ankle_x.std(dim=1, unbiased=False),
            knee_over_ankle_z.mean(dim=1),
            knee_over_ankle_z.std(dim=1, unbiased=False),
            knee_over_hip_z.mean(dim=1),
            knee_over_hip_z.std(dim=1, unbiased=False),
            elbow_wrist_x.mean(dim=1),
            elbow_wrist_x.std(dim=1, unbiased=False),
            elbow_shoulder_x.mean(dim=1),
            elbow_shoulder_x.std(dim=1, unbiased=False),
            wrist_shoulder_y.mean(dim=1),
            wrist_shoulder_y.std(dim=1, unbiased=False),
            knee_depth_y.mean(dim=1),
            knee_depth_y.std(dim=1, unbiased=False),
            trunk_forward.mean(dim=1),
            trunk_forward.std(dim=1, unbiased=False),
            knee_to_ankle_mid_x.mean(dim=1),
            knee_to_ankle_mid_x.std(dim=1, unbiased=False),
            (knee_midline / (ankle_midline + 1e-4)).mean(dim=1),
            (knee_midline / (ankle_midline + 1e-4)).std(dim=1, unbiased=False),
            (knee_over_ankle_z / (knee_over_ankle_x + 1e-4)).mean(dim=1),
            (knee_over_ankle_z / (knee_over_ankle_x + 1e-4)).std(dim=1, unbiased=False),
            (elbow_shoulder_x / (elbow_wrist_x + 1e-4)).mean(dim=1),
            (elbow_shoulder_x / (elbow_wrist_x + 1e-4)).std(dim=1, unbiased=False),
            trunk_tilt.mean(dim=1),
            trunk_tilt.std(dim=1, unbiased=False),
            knee_asym.mean(dim=1),
            elbow_asym.mean(dim=1),
        ]
        features = torch.stack(base_features + v2_features, dim=1)
        return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _normalize_dataset_ids(dataset_ids: Optional[Sequence[str]], size: int) -> List[str]:
        if not isinstance(dataset_ids, (list, tuple)):
            return ["unknown"] * size
        out = [str(x) for x in dataset_ids[:size]]
        if len(out) < size:
            out.extend(["unknown"] * (size - len(out)))
        return out

    def _apply_joint_attention_input(
        self,
        x: torch.Tensor,
        action_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: [B,T,J,C], gate: [B,J]
        if (
            self.joint_attention_mode == "none"
            or self.joint_gate_action_embed is None
            or self.joint_gate_action_proj is None
        ):
            return x, None
        action_emb = self.joint_gate_action_embed(action_ids)
        logits = self.joint_gate_action_proj(action_emb)  # [B,J]
        if self.joint_attention_mode == "dynamic":
            joint_energy = x.abs().mean(dim=(1, 3))  # [B,J]
            joint_energy = joint_energy - joint_energy.mean(dim=1, keepdim=True)
            logits = logits + self.joint_attention_dynamic_scale * joint_energy
        gate = torch.sigmoid(logits / self.joint_attention_temperature)
        # Keep global feature scale stable across batches.
        gate = gate / gate.mean(dim=1, keepdim=True).clamp_min(1e-6)
        x_gated = x * gate.unsqueeze(1).unsqueeze(-1)
        return x_gated, gate

    def _fuse_pooled_streams(
        self,
        pooled_coord: torch.Tensor,
        pooled_kin: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.kinematic_fusion_mode == "add":
            return pooled_coord + pooled_kin, None
        if self.kinematic_fusion_mode == "concat":
            if self.kinematic_fuse_proj is None:
                raise RuntimeError("kinematic_fuse_proj is not initialized for concat fusion.")
            merged = torch.cat([pooled_coord, pooled_kin], dim=-1)
            return self.kinematic_fuse_proj(merged), None
        if self.kinematic_fusion_mode == "gate":
            if self.kinematic_gate is None:
                raise RuntimeError("kinematic_gate is not initialized for gate fusion.")
            merged = torch.cat([pooled_coord, pooled_kin], dim=-1)
            gate = torch.sigmoid(self.kinematic_gate(merged))
            fused = gate * pooled_coord + (1.0 - gate) * pooled_kin
            return fused, gate
        return pooled_coord, None

    def forward(
        self,
        x: torch.Tensor,
        action_ids: torch.Tensor,
        dataset_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        if torch.any(action_ids < 0) or torch.any(action_ids >= self.num_actions):
            raise ValueError(f"action_ids out of range [0, {self.num_actions - 1}]")

        x_model, joint_gate = self._apply_joint_attention_input(x, action_ids=action_ids)
        temporal_tokens, pooled_or_z, mu, logvar = self._encode_sequence_tokens(x_model)
        align_distance = None
        align_gate = None
        align_a_sim = None
        align_a_dev = None
        aligned_tokens = None
        deviation_tokens = None
        align_distance_neg = None
        align_side_feature = None
        if self.align_mode != "none":
            x_ref_pos, x_ref_neg, invalid_mask = self._gather_reference_sequences(
                action_ids=action_ids,
                x_input=x_model,
            )
            ref_tokens, _, _, _ = self._encode_sequence_tokens(x_ref_pos)
            neg_tokens, _, _, _ = self._encode_sequence_tokens(x_ref_neg)
            if self.align_mode == "soft_dtw":
                temporal_base = temporal_tokens
                pair_dist = torch.cdist(temporal_tokens, ref_tokens, p=2)
                a_sim = torch.softmax(-pair_dist / self.align_temperature, dim=-1)
                aligned = torch.matmul(a_sim, ref_tokens)
                temporal_tokens = self._inject_alignment_tokens(temporal_base, aligned)
                align_tokens_for_loss = temporal_tokens.detach() if self.align_backbone_detach else temporal_tokens
                align_distance = soft_dtw_proxy_distance(align_tokens_for_loss, ref_tokens, gamma=self.align_gamma)
                align_distance_neg = soft_dtw_proxy_distance(align_tokens_for_loss, neg_tokens, gamma=self.align_gamma)
                align_gate = temporal_tokens.new_zeros((temporal_tokens.shape[0], temporal_tokens.shape[1], 1))
                align_a_sim = a_sim
                align_a_dev = a_sim
                aligned_tokens = aligned
                deviation_tokens = aligned - temporal_base
                if self.align_injection_mode == "bypass_concat":
                    align_side_feature = deviation_tokens.mean(dim=1)
            elif self.align_mode == "daca" and self.daca is not None:
                temporal_base = temporal_tokens
                daca_out = self.daca(temporal_tokens, ref_tokens)
                temporal_tokens = self._inject_alignment_tokens(temporal_base, daca_out["output"])
                align_tokens_for_loss = temporal_tokens.detach() if self.align_backbone_detach else temporal_tokens
                align_distance = soft_dtw_proxy_distance(align_tokens_for_loss, ref_tokens, gamma=self.align_gamma)
                align_distance_neg = soft_dtw_proxy_distance(align_tokens_for_loss, neg_tokens, gamma=self.align_gamma)
                align_gate = daca_out["gate"]
                align_a_sim = daca_out["A_sim"]
                align_a_dev = daca_out["A_dev"]
                aligned_tokens = daca_out["aligned"]
                deviation_tokens = daca_out["deviation"]
                if self.align_injection_mode == "bypass_concat":
                    if isinstance(deviation_tokens, torch.Tensor) and deviation_tokens.ndim == 3:
                        align_side_feature = deviation_tokens.mean(dim=1)
                    else:
                        align_side_feature = (daca_out["output"] - temporal_base).mean(dim=1)
            if align_distance is not None and bool(invalid_mask.any()):
                align_distance = align_distance.clone()
                align_distance[invalid_mask] = 0.0
            if align_distance_neg is not None and bool(invalid_mask.any()):
                align_distance_neg = align_distance_neg.clone()
                align_distance_neg[invalid_mask] = 0.0

        kinematic_stats = self._kinematic_stats(x)
        kinematic_tokens = None
        kinematic_pooled = None
        kinematic_fuse_gate = None
        if self.enable_kinematic_stream and self.kinematic_stream is not None:
            kinematic_input = self.kinematic_builder.build_features(x_model)
            kinematic_tokens, kinematic_pooled = self.kinematic_stream(kinematic_input)

        if self.prompt_fusion is not None:
            fused = self.prompt_fusion(temporal_tokens, action_ids, kinematic_stats=kinematic_stats)
            pooled = fused.mean(dim=1)
        else:
            fused = temporal_tokens
            pooled = fused.mean(dim=1) if self.align_mode != "none" else pooled_or_z

        # Merge VIB latent only when the variational branch is active.
        if mu is not None and logvar is not None and self.prompt_fusion is not None:
            pooled = self.merge(torch.cat([pooled, pooled_or_z], dim=-1))

        if (
            self.align_injection_mode == "bypass_concat"
            and isinstance(align_side_feature, torch.Tensor)
            and self.align_side_proj is not None
        ):
            pooled = pooled + self.align_side_proj(align_side_feature)

        if isinstance(kinematic_pooled, torch.Tensor):
            if self.kinematic_only:
                pooled = kinematic_pooled
                if isinstance(kinematic_tokens, torch.Tensor):
                    fused = kinematic_tokens
            else:
                pooled, kinematic_fuse_gate = self._fuse_pooled_streams(
                    pooled_coord=pooled,
                    pooled_kin=kinematic_pooled,
                )

        temporal_violation_logits = None
        temporal_violation_topk_logits = None
        temporal_violation_topk_indices = None
        explicit_violation_features = None
        explicit_violation_embed = None
        if (
            self.enable_temporal_violation_head
            and self.temporal_violation_head is not None
            and isinstance(fused, torch.Tensor)
            and fused.ndim == 3
        ):
            temporal_violation_logits = self.temporal_violation_head(fused)
            if (
                temporal_violation_logits.ndim == 3
                and int(temporal_violation_logits.shape[1]) > 0
            ):
                t = int(temporal_violation_logits.shape[1])
                k = int(round(float(t) * float(self.temporal_violation_topk_ratio)))
                k = max(1, min(t, k))
                topk_vals, topk_idx = torch.topk(temporal_violation_logits, k=k, dim=1)
                temporal_violation_topk_logits = topk_vals.mean(dim=1)
                temporal_violation_topk_indices = topk_idx
        if self.enable_explicit_violation_features and self.explicit_violation_proj is not None:
            explicit_violation_features = self._extract_explicit_violation_features(x_model)
            explicit_violation_embed = self.explicit_violation_proj(
                explicit_violation_features * float(self.explicit_violation_feature_scale)
            )

        score_feature_for_violation: Optional[torch.Tensor] = None
        if self.score_head_type in {"direct", "mlp"}:
            pooled_in = pooled if self.score_head_use_pooled else None
            aux_parts = []
            if self.score_head_use_kinematic_aux:
                aux_parts.append(kinematic_stats)
            if self.score_head_action_embed is not None:
                aux_parts.append(self.score_head_action_embed(action_ids))
            if (
                self.align_injection_mode == "bypass_concat"
                and isinstance(align_side_feature, torch.Tensor)
                and int(self.align_bypass_dim) > 0
            ):
                aux_parts.append(align_side_feature)
            aux = torch.cat(aux_parts, dim=-1) if aux_parts else None
            feature_parts = []
            if pooled_in is not None:
                feature_parts.append(pooled_in)
            if aux is not None:
                feature_parts.append(aux)
            if feature_parts:
                score_feature_for_violation = (
                    torch.cat(feature_parts, dim=-1) if len(feature_parts) > 1 else feature_parts[0]
                )
            coarse_logits, subgrade_logits, score = self.coarse_fine(pooled_in, aux=aux)
        else:
            coarse_logits, subgrade_logits, score = self.coarse_fine(pooled)
            score_feature_for_violation = pooled

        violation_features = score_feature_for_violation
        if violation_features is None:
            violation_features = pooled
        if isinstance(explicit_violation_embed, torch.Tensor):
            violation_features = torch.cat([violation_features, explicit_violation_embed], dim=-1)
        global_violation_logits = self.violation(violation_features)
        if self.enable_action_specific_violation_head and isinstance(self.violation_action_heads, nn.ModuleList):
            per_action_logits = torch.stack([head(violation_features) for head in self.violation_action_heads], dim=1)
            max_action_idx = int(per_action_logits.shape[1] - 1)
            safe_action_ids = action_ids.clamp(min=0, max=max_action_idx)
            gather_idx = safe_action_ids.view(-1, 1, 1).expand(-1, 1, int(per_action_logits.shape[2]))
            violation_logits = torch.gather(per_action_logits, dim=1, index=gather_idx).squeeze(1)
            if self.action_specific_violation_use_global_residual:
                violation_logits = violation_logits + global_violation_logits
        else:
            violation_logits = global_violation_logits
        if isinstance(temporal_violation_topk_logits, torch.Tensor):
            violation_logits = violation_logits + float(self.temporal_violation_alpha) * temporal_violation_topk_logits
        violation_active_mask = None
        if (
            self.enable_action_violation_mask
            and isinstance(self.action_violation_mask_tensor, torch.Tensor)
            and self.action_violation_mask_tensor.ndim == 2
            and int(self.action_violation_mask_tensor.shape[1]) == int(violation_logits.shape[1])
            and int(self.action_violation_mask_tensor.shape[0]) > 0
        ):
            max_idx = int(self.action_violation_mask_tensor.shape[0] - 1)
            safe_action_ids = action_ids.clamp(min=0, max=max_idx)
            violation_active_mask = self.action_violation_mask_tensor.index_select(0, safe_action_ids).to(
                device=violation_logits.device,
                dtype=violation_logits.dtype,
            )
            fill = float(self.action_violation_mask_logit_fill)
            if fill < 0.0:
                violation_logits = torch.where(
                    violation_active_mask > 0.5,
                    violation_logits,
                    torch.full_like(violation_logits, fill),
                )

        ssl_emb = F.normalize(self.ssl_projector(pooled), dim=-1)
        out = {
            "coarse_logits": coarse_logits,
            "subgrade_logits": subgrade_logits,
            "score": score,
            "violation_logits": violation_logits,
            "ssl_emb": ssl_emb,
            "mu": mu,
            "logvar": logvar,
        }
        if joint_gate is not None:
            out["joint_gate"] = joint_gate
        if kinematic_fuse_gate is not None:
            out["kinematic_fuse_gate"] = kinematic_fuse_gate
        if temporal_violation_logits is not None:
            out["violation_temporal_logits"] = temporal_violation_logits
        if temporal_violation_topk_logits is not None:
            out["violation_temporal_topk_logits"] = temporal_violation_topk_logits
        if temporal_violation_topk_indices is not None:
            out["violation_temporal_topk_indices"] = temporal_violation_topk_indices
        if explicit_violation_features is not None:
            out["explicit_violation_features"] = explicit_violation_features
        if explicit_violation_embed is not None:
            out["explicit_violation_embed_norm"] = explicit_violation_embed.norm(p=2, dim=-1)
        if violation_active_mask is not None:
            out["violation_active_mask"] = violation_active_mask
        if align_distance is not None:
            out["align_distance"] = align_distance
        if align_distance_neg is not None:
            out["align_distance_neg"] = align_distance_neg
        if align_gate is not None:
            out["align_gate"] = align_gate
        if align_a_sim is not None:
            out["align_a_sim"] = align_a_sim
        if align_a_dev is not None:
            out["align_a_dev"] = align_a_dev
        if (
            isinstance(align_a_sim, torch.Tensor)
            and isinstance(align_a_dev, torch.Tensor)
            and align_a_sim.ndim == 3
            and align_a_dev.ndim == 3
            and tuple(align_a_sim.shape) == tuple(align_a_dev.shape)
        ):
            sim_arg = align_a_sim.argmax(dim=-1)
            dev_arg = align_a_dev.argmax(dim=-1)
            out["sim_dev_argmax_match"] = (sim_arg == dev_arg).float().mean(dim=1)
            out["sim_dev_l1"] = (align_a_sim - align_a_dev).abs().mean(dim=(1, 2))
        if aligned_tokens is not None:
            out["aligned_tokens"] = aligned_tokens
        if deviation_tokens is not None:
            out["deviation_tokens"] = deviation_tokens
        if not self.enable_internal_heads:
            return out

        if self.phase_head is None or self.factor_head is None:
            raise RuntimeError("Internal heads are enabled but not initialized.")

        phase_out = self.phase_head(fused)
        factor_out = self.factor_head(pooled)
        factor_scores = factor_out["factor_scores"]

        dataset_delta = pooled.new_zeros((pooled.shape[0], 1))
        score_with_delta = score
        if self.dataset_heads is not None:
            ds_ids = self._normalize_dataset_ids(dataset_ids, size=int(pooled.shape[0]))
            ds_out = self.dataset_heads(pooled, dataset_ids=ds_ids)
            dataset_delta = ds_out["dataset_score_delta"]
            score_with_delta = torch.clamp(score + dataset_delta[:, 0], 0.0, 1.0)

        # error_features is a compact intermediate representation for downstream diagnostics.
        error_features = torch.cat([factor_scores, torch.sigmoid(violation_logits)], dim=-1)
        out.update(
            {
                "score_base": score,
                "score": score_with_delta,
                "phase_logits": phase_out["phase_logits"],
                "phase_attention": phase_out["phase_attention"],
                "phase_feature": phase_out["phase_feature"],
                "factor_scores": factor_scores,
                "dataset_score_delta": dataset_delta,
                "dataset_head_active": bool(self.dataset_heads is not None),
                "error_features": error_features,
            }
        )
        return out
