import argparse
import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.serving.pipeline import AQAPipeline
from fusionaqa.utils.io import load_yaml


def _parse_thresholds_csv(raw: str) -> List[float]:
    vals = [x.strip() for x in str(raw or "").split(",") if x.strip()]
    out: List[float] = []
    for v in vals:
        out.append(float(v))
    return out


def _load_thresholds_from_profile(profile_path: str) -> List[float]:
    with open(profile_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    raw = payload.get("thresholds", [])
    if not isinstance(raw, list):
        return []
    out: List[float] = []
    for v in raw:
        out.append(float(v))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference and feedback generation")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--sample_path", required=True, type=str)
    parser.add_argument("--action_id", required=True, type=int)
    parser.add_argument("--use_llm", action="store_true")
    parser.add_argument("--mode", default="stable", choices=["stable", "detect"], type=str)
    parser.add_argument(
        "--threshold_profile_json",
        default="",
        type=str,
        help="Optional threshold profile json from tune_violation_thresholds.py",
    )
    parser.add_argument(
        "--violation_thresholds",
        default="",
        type=str,
        help="Optional comma-separated thresholds, e.g. 0.1,0.3,0.2,0.25",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    pipe = AQAPipeline(cfg=cfg, checkpoint_path=args.checkpoint, device=cfg.get("device", "cpu"))

    thresholds: List[float] = []
    if str(args.threshold_profile_json).strip():
        thresholds = _load_thresholds_from_profile(args.threshold_profile_json)
    if str(args.violation_thresholds).strip():
        thresholds = _parse_thresholds_csv(args.violation_thresholds)

    result = pipe.infer(
        sample_path=args.sample_path,
        action_id=args.action_id,
        use_llm=args.use_llm,
        mode=args.mode,
        violation_thresholds=thresholds if thresholds else None,
    )
    print("Structured result:")
    print(json.dumps(result["structured"], ensure_ascii=False, indent=2))
    print("\nFeedback:")
    print(result["feedback"])


if __name__ == "__main__":
    main()

