from typing import Dict, List, Sequence

import torch
import torch.nn as nn


class DatasetResidualHeads(nn.Module):
    """
    Lightweight dataset-specific residual heads.

    A default head is always available. If a dataset id is not registered,
    fallback to the default head.
    """

    def __init__(
        self,
        hidden_dim: int,
        dataset_ids: Sequence[str],
        out_dim: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if int(out_dim) <= 0:
            raise ValueError("out_dim must be > 0")
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.dropout = float(dropout)

        unique_ids = sorted({str(x).strip() for x in dataset_ids if str(x).strip()})
        self.dataset_ids: List[str] = unique_ids

        self.default_head = self._build_head()
        self.heads = nn.ModuleDict({dataset_id: self._build_head() for dataset_id in unique_ids})

    def _build_head(self) -> nn.Module:
        mid = max(16, self.hidden_dim // 2)
        return nn.Sequential(
            nn.Linear(self.hidden_dim, mid),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(mid, self.out_dim),
        )

    def forward(self, pooled_feature: torch.Tensor, dataset_ids: Sequence[str]) -> Dict[str, torch.Tensor]:
        if pooled_feature.ndim != 2:
            raise ValueError(f"Expected pooled_feature [B, D], got {tuple(pooled_feature.shape)}")
        bsz = int(pooled_feature.shape[0])
        if not isinstance(dataset_ids, (list, tuple)):
            dataset_ids = ["unknown"] * bsz

        out = pooled_feature.new_zeros((bsz, self.out_dim))
        group_index: Dict[str, List[int]] = {}
        for i in range(bsz):
            ds = str(dataset_ids[i]).strip() if i < len(dataset_ids) else "unknown"
            group_index.setdefault(ds, []).append(i)

        for ds, idx_list in group_index.items():
            head = self.heads[ds] if ds in self.heads else self.default_head
            idx = torch.tensor(idx_list, dtype=torch.long, device=pooled_feature.device)
            feat = pooled_feature.index_select(0, idx)
            out.index_copy_(0, idx, head(feat))

        return {
            "dataset_score_delta": out,
        }
