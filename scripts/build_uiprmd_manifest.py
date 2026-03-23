import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.adapters.uiprmd import build_uiprmd_manifest_rows
from fusionaqa.utils.io import save_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build UI-PRMD manifest for FusionAQA")
    parser.add_argument("--uiprmd_root", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--num_bins", default=5, type=int)
    args = parser.parse_args()

    rows = build_uiprmd_manifest_rows(args.uiprmd_root, num_bins=args.num_bins)
    output_parent = Path(args.output).resolve().parent
    data_root = Path(args.uiprmd_root).resolve()
    for row in rows:
        abs_p = (data_root / row["path"]).resolve()
        try:
            rel = abs_p.relative_to(output_parent)
            row["path"] = str(rel).replace("\\", "/")
        except Exception:
            row["path"] = str(abs_p)
    save_jsonl(args.output, rows)

    n_train = sum(1 for r in rows if r["split"] == "train")
    n_val = sum(1 for r in rows if r["split"] == "val")
    n_test = sum(1 for r in rows if r["split"] == "test")
    print(f"Saved: {args.output}")
    print(f"Total: {len(rows)} | train={n_train} val={n_val} test={n_test}")


if __name__ == "__main__":
    main()
