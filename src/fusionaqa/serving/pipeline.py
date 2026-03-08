from typing import Dict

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

    @torch.no_grad()
    def infer(self, sample_path: str, action_id: int, use_llm: bool = False) -> Dict:
        seq = normalize_skeleton(load_skeleton(sample_path))
        seq_rs = temporal_resample(seq, self.cfg["data"]["sequence_length"])

        x = torch.from_numpy(seq_rs).unsqueeze(0).to(self.device)  # [1, T, J, C]
        action = torch.tensor([action_id], dtype=torch.long, device=self.device)

        out = self.model(x, action)
        coarse_bin = int(torch.argmax(out["coarse_logits"], dim=-1).item())
        score_norm = float(out["score"].item())
        score = float(self.score_min + score_norm * self.score_den)
        violation_probs = torch.sigmoid(out["violation_logits"]).squeeze(0).detach().cpu().numpy().tolist()

        rule_analysis = analyze_motion_rules(seq_rs, action_id=action_id)
        structured = {
            "sample_path": sample_path,
            "predictions": {
                "score": score,
                "score_norm": score_norm,
                "coarse_bin": coarse_bin,
                "violation_probs": violation_probs,
            },
            "rule_analysis": rule_analysis,
        }
        feedback = compose_feedback(structured, use_llm=use_llm)
        return {
            "structured": structured,
            "feedback": feedback,
        }
