import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _metric_stats(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    vals = [_safe_float(r.get(key, np.nan), default=np.nan) for r in rows]
    vals = np.array([v for v in vals if np.isfinite(v)], dtype=np.float32)
    if vals.size == 0:
        return {"mean": 0.0, "std": 0.0}
    return {"mean": float(vals.mean()), "std": float(vals.std())}


def _collect_overall_runs(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in payload.get("runs", []):
        overall = r.get("overall", {})
        if isinstance(overall, dict):
            out.append(overall)
    return out


def _collect_dataset_rows(payload: Dict[str, Any], dataset_id: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in payload.get("runs", []):
        by_ds = r.get("by_dataset", {})
        if not isinstance(by_ds, dict):
            continue
        item = by_ds.get(dataset_id)
        if isinstance(item, dict):
            out.append(item)
    return out


def _build_model_row(summary_path: str) -> Dict[str, Any]:
    with open(summary_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    overall_rows = _collect_overall_runs(payload)
    if not overall_rows:
        raise RuntimeError(f"No runs found in summary: {summary_path}")

    baseline_mae = _safe_float(payload.get("baseline", {}).get("global_test_mae", np.nan), default=np.nan)
    reg = {
        "mae": _metric_stats(overall_rows, "mae"),
        "spearman": _metric_stats(overall_rows, "spearman"),
        "pearson": _metric_stats(overall_rows, "pearson"),
        "pred_std_ratio": _metric_stats(overall_rows, "score_pred_std_ratio"),
    }
    cls = {
        "quality_acc": _metric_stats(overall_rows, "quality_acc"),
        "quality_macro_f1": _metric_stats(overall_rows, "quality_macro_f1"),
        "violation_acc": _metric_stats(overall_rows, "violation_acc"),
        "violation_f1": _metric_stats(overall_rows, "violation_f1"),
    }

    by_dataset: Dict[str, Dict[str, Dict[str, float]]] = {}
    dataset_ids = set()
    for r in payload.get("runs", []):
        by_ds = r.get("by_dataset", {})
        if isinstance(by_ds, dict):
            dataset_ids.update(by_ds.keys())
    for ds in sorted(dataset_ids):
        ds_rows = _collect_dataset_rows(payload, ds)
        by_dataset[ds] = {
            "mae": _metric_stats(ds_rows, "mae"),
            "spearman": _metric_stats(ds_rows, "spearman"),
            "quality_acc": _metric_stats(ds_rows, "quality_acc"),
            "violation_f1": _metric_stats(ds_rows, "violation_f1"),
        }

    return {
        "summary_path": summary_path,
        "name": str(Path(summary_path).parent.name),
        "config": payload.get("config", ""),
        "num_runs": int(len(payload.get("runs", []))),
        "baseline_mae": baseline_mae,
        "regression": reg,
        "classification": cls,
        "by_dataset": by_dataset,
    }


def _rank_score(row: Dict[str, Any]) -> float:
    # Lower is better for score. MAE dominates, then preference for higher Spearman
    # and higher prediction variance ratio.
    mae = row["regression"]["mae"]["mean"]
    spr = row["regression"]["spearman"]["mean"]
    spr_std = row["regression"]["spearman"]["std"]
    std_ratio = row["regression"]["pred_std_ratio"]["mean"]
    return float(mae - 0.05 * spr + 0.02 * spr_std - 0.01 * std_ratio)


def _render_md(rows: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("# S2 双轨测评对比")
    lines.append("")
    lines.append("## Overall")
    lines.append("| suite | config | runs | mae(mean/std) | spearman(mean/std) | pred_std_ratio(mean/std) | quality_acc(mean/std) | violation_f1(mean/std) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['name']} | `{r['config']}` | {r['num_runs']} | "
            f"{r['regression']['mae']['mean']:.6f}/{r['regression']['mae']['std']:.6f} | "
            f"{r['regression']['spearman']['mean']:.6f}/{r['regression']['spearman']['std']:.6f} | "
            f"{r['regression']['pred_std_ratio']['mean']:.6f}/{r['regression']['pred_std_ratio']['std']:.6f} | "
            f"{r['classification']['quality_acc']['mean']:.6f}/{r['classification']['quality_acc']['std']:.6f} | "
            f"{r['classification']['violation_f1']['mean']:.6f}/{r['classification']['violation_f1']['std']:.6f} |"
        )
    lines.append("")
    lines.append("## By Dataset")
    for ds in sorted({k for r in rows for k in r["by_dataset"].keys()}):
        lines.append(f"### {ds}")
        lines.append("| suite | mae(mean) | spearman(mean) | quality_acc(mean) | violation_f1(mean) |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in rows:
            item = r["by_dataset"].get(ds, {})
            lines.append(
                f"| {r['name']} | "
                f"{item.get('mae', {}).get('mean', 0.0):.6f} | "
                f"{item.get('spearman', {}).get('mean', 0.0):.6f} | "
                f"{item.get('quality_acc', {}).get('mean', 0.0):.6f} | "
                f"{item.get('violation_f1', {}).get('mean', 0.0):.6f} |"
            )
        lines.append("")

    sorted_rows = sorted(rows, key=_rank_score)
    best = sorted_rows[0]
    lines.append("## Template Recommendation")
    lines.append(
        f"- recommended_suite: `{best['name']}` "
        f"(mae_mean={best['regression']['mae']['mean']:.6f}, "
        f"spearman_mean={best['regression']['spearman']['mean']:.6f}, "
        f"pred_std_ratio_mean={best['regression']['pred_std_ratio']['mean']:.6f})"
    )
    lines.append("- note: this is an engineering ranking score for template selection, not paper-level SOTA ranking.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare S2 suites in dual-track metrics")
    parser.add_argument("--summaries", nargs="+", required=True, type=str)
    parser.add_argument("--output_json", required=True, type=str)
    parser.add_argument("--output_md", required=True, type=str)
    args = parser.parse_args()

    rows = [_build_model_row(p) for p in args.summaries]
    rows = sorted(rows, key=lambda x: x["name"])

    payload = {"rows": rows, "recommended_suite": sorted(rows, key=_rank_score)[0]["name"]}

    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    out_md.write_text(_render_md(rows), encoding="utf-8")

    print(f"Saved: {out_json}")
    print(f"Saved: {out_md}")
    print(f"Recommended suite: {payload['recommended_suite']}")


if __name__ == "__main__":
    main()
