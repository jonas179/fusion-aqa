from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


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
        if not self.dataset_id:
            self.dataset_id = self.dataset or "unknown"
        if not self.action_uid:
            self.action_uid = f"{self.dataset_id}:{int(self.action)}"

        if not self.targets:
            self.targets = {
                "score": float(self.score),
                "quality_bin": int(self.quality_bin),
                "violations": list(self.violations or []),
            }

        if not self.target_mask:
            self.target_mask = {
                "score": 1.0 if "score" in self.targets else 0.0,
                "quality_bin": 1.0 if "quality_bin" in self.targets else 0.0,
                "subgrade_bin": 1.0 if "subgrade_bin" in self.targets else 0.0,
                "violations": 1.0 if "violations" in self.targets else 0.0,
                "rank": 1.0 if "score" in self.targets else 0.0,
            }
