from typing import Dict, List, Optional

import numpy as np
import torch

from fusionaqa.data.skeleton_io import load_skeleton, normalize_skeleton, temporal_resample
from fusionaqa.feedback.report import compose_feedback
from fusionaqa.feedback.rules import analyze_motion_rules
from fusionaqa.modeling.model import FusionAQAModel


class AQAPipeline:
    def __init__(self, cfg: Dict, checkpoint_path: str, device: str = "cpu") -> None:
        self.cfg = cfg
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.model = FusionAQAModel(cfg).to(self.device)
        smin, smax = cfg["data"].get("score_range", [0.0, 1.0])
        self.score_min = float(smin)
        self.score_max = float(smax)
        self.score_den = max(1e-6, self.score_max - self.score_min)
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.model.eval()

    def _default_thresholds(self, num_classes: int, mode: str) -> np.ndarray:
        serving_cfg = self.cfg.get("serving", {})
        default_key = "detect_thresholds" if str(mode).lower() == "detect" else "stable_thresholds"
        raw = serving_cfg.get(default_key)
        if isinstance(raw, (list, tuple)) and len(raw) > 0:
            vals = [float(x) for x in raw]
        else:
            vals = [0.5] * max(1, num_classes)
        if len(vals) < num_classes:
            vals = vals + [0.5] * (num_classes - len(vals))
        return np.asarray(vals[:num_classes], dtype=np.float32)

    def _resolve_thresholds(
        self,
        num_classes: int,
        mode: str,
        violation_thresholds: Optional[List[float]],
    ) -> np.ndarray:
        if isinstance(violation_thresholds, (list, tuple)) and len(violation_thresholds) > 0:
            vals = [float(x) for x in violation_thresholds]
            if len(vals) < num_classes:
                vals = vals + [0.5] * (num_classes - len(vals))
            return np.asarray(vals[:num_classes], dtype=np.float32)
        return self._default_thresholds(num_classes=num_classes, mode=mode)

    @torch.no_grad()
    def infer(
        self,
        sample_path: str,
        action_id: int,
        use_llm: bool = False,
        mode: str = "stable",
        violation_thresholds: Optional[List[float]] = None,
    ) -> Dict:
        seq = normalize_skeleton(load_skeleton(sample_path))
        seq_rs = temporal_resample(seq, self.cfg["data"]["sequence_length"])

        x = torch.from_numpy(seq_rs).unsqueeze(0).to(self.device)  # [1, T, J, C]
        action = torch.tensor([action_id], dtype=torch.long, device=self.device)

        out = self.model(x, action)
        coarse_bin = int(torch.argmax(out["coarse_logits"], dim=-1).item())
        score_norm = float(out["score"].item())
        score = float(self.score_min + score_norm * self.score_den)
        violation_probs_np = torch.sigmoid(out["violation_logits"]).squeeze(0).detach().cpu().numpy().astype(np.float32)
        violation_classes = list(self.cfg.get("data", {}).get("violation_classes", []))
        if len(violation_classes) < int(violation_probs_np.shape[0]):
            violation_classes = violation_classes + [
                f"violation_{i}" for i in range(len(violation_classes), int(violation_probs_np.shape[0]))
            ]
        violation_classes = violation_classes[: int(violation_probs_np.shape[0])]

        thresholds_np = self._resolve_thresholds(
            num_classes=int(violation_probs_np.shape[0]),
            mode=mode,
            violation_thresholds=violation_thresholds,
        )
        pred_idx = np.where(violation_probs_np >= thresholds_np)[0].tolist()
        pred_labels = [str(violation_classes[i]) for i in pred_idx]
        pred_probs = [float(violation_probs_np[i]) for i in pred_idx]

        rule_analysis = analyze_motion_rules(seq_rs, action_id=action_id)
        structured = {
            "sample_path": sample_path,
            "predictions": {
                "score": score,
                "score_norm": score_norm,
                "coarse_bin": coarse_bin,
                "mode": str(mode),
                "violation_classes": violation_classes,
                "violation_thresholds": [float(x) for x in thresholds_np.tolist()],
                "violation_probs": [float(x) for x in violation_probs_np.tolist()],
                "pred_violation_labels": pred_labels,
                "pred_violation_probs": pred_probs,
            },
            "rule_analysis": rule_analysis,
        }
        feedback = compose_feedback(structured, use_llm=use_llm)
        return {
            "structured": structured,
            "feedback": feedback,
        }
