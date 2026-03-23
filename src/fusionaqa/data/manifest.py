from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from fusionaqa.data.schema import (
    build_action_uid,
    merge_targets_from_row,
    normalize_split,
    sanitize_target_mask,
)


@dataclass
class AQASample:
    sample_id: str
    path: str
    action: int
    score: float = 0.0
    split: str = "train"
    quality_bin: int = 0
    violations: Optional[List[int]] = field(default_factory=list)
    dataset: str = "unknown"
    action_uid: str = ""
    dataset_id: str = "unknown"
    targets: Dict[str, Any] = field(default_factory=dict)
    target_mask: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.split = normalize_split(self.split)

        if not self.dataset_id:
            self.dataset_id = self.dataset or "unknown"
        if not self.dataset:
            self.dataset = self.dataset_id
        if not self.action_uid:
            self.action_uid = build_action_uid(self.dataset_id, self.action)

        row = {
            "targets": self.targets,
            "score": self.score,
            "quality_bin": self.quality_bin,
            "violations": list(self.violations or []),
        }
        self.targets = merge_targets_from_row(row)
        self.target_mask = sanitize_target_mask(self.target_mask, self.targets)

        if not isinstance(self.meta, dict):
            self.meta = {}
