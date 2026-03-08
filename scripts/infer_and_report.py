import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.serving.pipeline import AQAPipeline
from fusionaqa.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference and feedback generation")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--sample_path", required=True, type=str)
    parser.add_argument("--action_id", required=True, type=int)
    parser.add_argument("--use_llm", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    pipe = AQAPipeline(cfg=cfg, checkpoint_path=args.checkpoint, device=cfg.get("device", "cpu"))
    result = pipe.infer(sample_path=args.sample_path, action_id=args.action_id, use_llm=args.use_llm)
    print("Structured result:")
    print(json.dumps(result["structured"], ensure_ascii=False, indent=2))
    print("\nFeedback:")
    print(result["feedback"])


if __name__ == "__main__":
    main()

