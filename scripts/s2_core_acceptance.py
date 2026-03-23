import argparse
import copy
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusionaqa.data.datasets import create_dataloaders
from fusionaqa.utils.io import load_yaml, save_json


def _to_dataset_list(raw_dataset_ids: Any, size: int) -> List[str]:
    if isinstance(raw_dataset_ids, (list, tuple)):
        out = [str(x) for x in raw_dataset_ids]
    else:
        out = []
    if len(out) < size:
        out.extend(["unknown"] * (size - len(out)))
    return out[:size]


def _score_mask(batch: Dict[str, Any]) -> torch.Tensor:
    score = batch["score"]
    size = int(score.shape[0])
    target_mask = batch.get("target_mask")
    if isinstance(target_mask, dict):
        m = target_mask.get("score")
        if m is None:
            m = target_mask.get("fine")
        if m is not None:
            return m.float().view(-1)[:size]
    return torch.ones(size, dtype=torch.float32)


def _collect_scores(loader: torch.utils.data.DataLoader) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    all_scores: List[float] = []
    by_dataset: Dict[str, List[float]] = defaultdict(list)
    for batch in loader:
        y = batch["score_raw"] if "score_raw" in batch else batch["score"]
        y = y.view(-1).float()
        m = _score_mask(batch)
        ds = _to_dataset_list(batch.get("dataset_id"), size=int(y.shape[0]))
        for i in range(int(y.shape[0])):
            if float(m[i].item()) <= 0.5:
                continue
            s = float(y[i].item())
            all_scores.append(s)
            by_dataset[ds[i]].append(s)
    out_by = {k: np.array(v, dtype=np.float32) for k, v in by_dataset.items()}
    return np.array(all_scores, dtype=np.float32), out_by


def _build_constant_baseline(cfg: Dict[str, Any], manifest: str) -> Dict[str, Any]:
    loaders = create_dataloaders(cfg, manifest)
    train_scores, train_by_dataset = _collect_scores(loaders["train"])
    test_scores, test_by_dataset = _collect_scores(loaders["test"])
    global_mean = float(train_scores.mean()) if train_scores.size else 0.0
    global_mae = float(np.abs(test_scores - global_mean).mean()) if test_scores.size else 0.0

    by_dataset: Dict[str, Dict[str, float]] = {}
    for ds, test_vals in test_by_dataset.items():
        train_vals = train_by_dataset.get(ds, np.array([], dtype=np.float32))
        ds_mean = float(train_vals.mean()) if train_vals.size else global_mean
        ds_mae = float(np.abs(test_vals - ds_mean).mean()) if test_vals.size else 0.0
        by_dataset[ds] = {
            "train_mean": ds_mean,
            "test_num_samples": int(test_vals.size),
            "test_mae": ds_mae,
            "test_std": float(test_vals.std()) if test_vals.size else 0.0,
        }
    return {
        "global_train_mean": global_mean,
        "global_test_mae": global_mae,
        "global_test_std": float(test_scores.std()) if test_scores.size else 0.0,
        "global_test_num_samples": int(test_scores.size),
        "by_dataset": by_dataset,
    }


def _run_cmd(cmd: List[str], cwd: Path) -> None:
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _write_cfg(path: Path, cfg: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def _summarize_runs(run_rows: List[Dict[str, Any]], baseline: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    if not run_rows:
        return {
            "pass": False,
            "reason": "no_runs",
            "checks": {},
            "aggregate": {},
        }

    maes = np.array([float(r["overall"]["mae"]) for r in run_rows], dtype=np.float32)
    sprs = np.array([float(r["overall"]["spearman"]) for r in run_rows], dtype=np.float32)
    prs = np.array([float(r["overall"]["pearson"]) for r in run_rows], dtype=np.float32)
    vf1 = np.array([float(r["overall"].get("violation_f1", 0.0)) for r in run_rows], dtype=np.float32)
    pred_std_ratio = np.array([float(r["overall"].get("score_pred_std_ratio", 0.0)) for r in run_rows], dtype=np.float32)

    baseline_mae = float(baseline["global_test_mae"])
    mae_gain = baseline_mae - float(maes.mean())

    checks = {
        "mae_better_than_global_mean": bool(mae_gain >= float(args.min_mae_gain_vs_global_mean)),
        "spearman_stability": bool(float(sprs.std()) <= float(args.max_spearman_std)),
        "mean_spearman_floor": bool(float(sprs.mean()) >= float(args.min_mean_spearman)),
        "pred_std_ratio_floor": bool(float(pred_std_ratio.mean()) >= float(args.min_pred_std_ratio)),
    }

    return {
        "pass": bool(all(checks.values())),
        "checks": checks,
        "aggregate": {
            "num_runs": int(len(run_rows)),
            "mae_mean": float(maes.mean()),
            "mae_std": float(maes.std()),
            "spearman_mean": float(sprs.mean()),
            "spearman_std": float(sprs.std()),
            "pearson_mean": float(prs.mean()),
            "pearson_std": float(prs.std()),
            "violation_f1_mean": float(vf1.mean()),
            "violation_f1_std": float(vf1.std()),
            "pred_std_ratio_mean": float(pred_std_ratio.mean()),
            "pred_std_ratio_std": float(pred_std_ratio.std()),
            "global_mean_baseline_mae": baseline_mae,
            "mae_gain_vs_global_mean": mae_gain,
        },
    }


def _render_markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# S2-Core 验收报告")
    lines.append("")
    lines.append(f"- pass: `{payload['summary']['pass']}`")
    lines.append("")
    lines.append("## Aggregates")
    agg = payload["summary"]["aggregate"]
    if agg:
        lines.append(f"- runs: `{agg['num_runs']}`")
        lines.append(f"- mae_mean/std: `{agg['mae_mean']:.6f} / {agg['mae_std']:.6f}`")
        lines.append(f"- spearman_mean/std: `{agg['spearman_mean']:.6f} / {agg['spearman_std']:.6f}`")
        lines.append(f"- pearson_mean/std: `{agg['pearson_mean']:.6f} / {agg['pearson_std']:.6f}`")
        lines.append(f"- violation_f1_mean/std: `{agg['violation_f1_mean']:.6f} / {agg['violation_f1_std']:.6f}`")
        lines.append(f"- pred_std_ratio_mean/std: `{agg['pred_std_ratio_mean']:.6f} / {agg['pred_std_ratio_std']:.6f}`")
        lines.append(f"- baseline_global_mean_mae: `{agg['global_mean_baseline_mae']:.6f}`")
        lines.append(f"- mae_gain_vs_global_mean: `{agg['mae_gain_vs_global_mean']:.6f}`")
    lines.append("")
    lines.append("## Checks")
    for k, v in payload["summary"].get("checks", {}).items():
        lines.append(f"- {k}: `{v}`")
    lines.append("")
    lines.append("## Per-Run")
    lines.append("| seed | mae | spearman | pearson | violation_f1 | pred_std_ratio |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for row in payload["runs"]:
        o = row["overall"]
        lines.append(
            f"| {row['seed']} | {float(o['mae']):.6f} | {float(o['spearman']):.6f} | "
            f"{float(o['pearson']):.6f} | {float(o.get('violation_f1', 0.0)):.6f} | "
            f"{float(o.get('score_pred_std_ratio', 0.0)):.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S2-Core acceptance suite")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--output_root", required=True, type=str)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], type=str)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--reuse_existing", action="store_true")
    parser.add_argument("--min_mae_gain_vs_global_mean", type=float, default=0.005)
    parser.add_argument("--max_spearman_std", type=float, default=0.03)
    parser.add_argument("--min_mean_spearman", type=float, default=0.0)
    parser.add_argument("--min_pred_std_ratio", type=float, default=0.25)
    args = parser.parse_args()

    base_cfg = load_yaml(args.config)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    baseline = _build_constant_baseline(base_cfg, args.manifest)
    runs: List[Dict[str, Any]] = []

    for seed in args.seeds:
        run_dir = out_root / f"seed_{seed}"
        cfg_seed = copy.deepcopy(base_cfg)
        cfg_seed["seed"] = int(seed)
        cfg_path = run_dir / "config_used.yaml"
        eval_json = run_dir / f"eval_{args.split}.json"
        _write_cfg(cfg_path, cfg_seed)

        best_ckpt = run_dir / "best.pt"
        if not args.skip_train:
            if not (args.reuse_existing and best_ckpt.exists()):
                _run_cmd(
                    [
                        sys.executable,
                        "scripts/train_aqa.py",
                        "--config",
                        str(cfg_path),
                        "--manifest",
                        args.manifest,
                        "--output_dir",
                        str(run_dir),
                    ],
                    cwd=ROOT,
                )

        _run_cmd(
            [
                sys.executable,
                "scripts/evaluate.py",
                "--config",
                str(cfg_path),
                "--manifest",
                args.manifest,
                "--checkpoint",
                str(best_ckpt),
                "--split",
                args.split,
                "--output_json",
                str(eval_json),
                "--export_internal_stats",
            ],
            cwd=ROOT,
        )
        with open(eval_json, "r", encoding="utf-8") as f:
            metrics_payload = json.load(f)
        runs.append(
            {
                "seed": int(seed),
                "run_dir": str(run_dir),
                "overall": metrics_payload["metrics"]["overall"],
                "by_dataset": metrics_payload["metrics"].get("by_dataset", {}),
                "internal_stats": metrics_payload["metrics"].get("internal_stats", {}),
            }
        )

    summary = _summarize_runs(runs, baseline=baseline, args=args)
    payload = {
        "config": args.config,
        "manifest": args.manifest,
        "split": args.split,
        "seeds": [int(s) for s in args.seeds],
        "baseline": baseline,
        "runs": runs,
        "summary": summary,
    }

    summary_json = out_root / "s2_core_acceptance_summary.json"
    summary_md = out_root / "s2_core_acceptance_summary.md"
    save_json(str(summary_json), payload)
    summary_md.write_text(_render_markdown(payload), encoding="utf-8")

    print(f"Saved: {summary_json}")
    print(f"Saved: {summary_md}")
    print(f"S2-Core acceptance pass={summary['pass']}")


if __name__ == "__main__":
    main()
