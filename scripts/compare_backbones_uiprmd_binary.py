import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Tuple


def _safe_float(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def _fmt(mean_v: float, std_v: float) -> str:
    return f"{mean_v:.6f} +/- {std_v:.6f}"


def _run_once(
    manifest: str,
    output_dir: Path,
    backbone: str,
    action_id: int,
    seed: int,
    epochs: int,
    batch_size: int,
    num_workers: int,
    lr: float,
    weight_decay: float,
    sequence_length: int,
    joints: int,
    device: str,
    hidden_dim: int,
    num_layers: int,
) -> Tuple[bool, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "scripts/train_infogcn_cls.py",
        "--manifest",
        manifest,
        "--output_dir",
        str(output_dir),
        "--dataset",
        "uiprmd",
        "--label_mode",
        "uiprmd_binary",
        "--backbone",
        str(backbone),
        "--action_id",
        str(int(action_id)),
        "--sequence_length",
        str(int(sequence_length)),
        "--joints",
        str(int(joints)),
        "--batch_size",
        str(int(batch_size)),
        "--num_workers",
        str(int(num_workers)),
        "--epochs",
        str(int(epochs)),
        "--lr",
        str(float(lr)),
        "--weight_decay",
        str(float(weight_decay)),
        "--seed",
        str(int(seed)),
        "--device",
        str(device),
        "--dropout",
        "0.1",
        "--noise_ratio",
        "0.0",
        "--k_hop",
        "1",
        "--hidden_dim",
        str(int(hidden_dim)),
        "--num_layers",
        str(int(num_layers)),
    ]
    log_path = output_dir / "train.log"
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        return False, f"train failed: backbone={backbone} action={action_id} seed={seed}"
    summary_path = output_dir / "summary.json"
    if not summary_path.exists():
        return False, f"missing summary.json: backbone={backbone} action={action_id} seed={seed}"
    return True, ""


def _load_metric(summary_path: Path) -> Dict:
    return json.loads(summary_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare InfoGCN and GraphTemporal on UI-PRMD action-wise binary protocol.")
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--output_root", required=True, type=str)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--actions", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--backbones", nargs="+", type=str, default=["infogcn", "graph_temporal"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--sequence_length", type=int, default=120)
    parser.add_argument("--joints", type=int, default=22)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    errors: List[str] = []
    records: List[Dict] = []

    total_runs = len(args.backbones) * len(args.actions) * len(args.seeds)
    cur = 0
    for backbone in args.backbones:
        for action_id in args.actions:
            for seed in args.seeds:
                cur += 1
                run_dir = output_root / str(backbone) / f"action_{int(action_id)}" / f"seed_{int(seed)}"
                print(
                    f"[{cur}/{total_runs}] run backbone={backbone} action={action_id} seed={seed} -> {run_dir}",
                    flush=True,
                )
                ok, err = _run_once(
                    manifest=args.manifest,
                    output_dir=run_dir,
                    backbone=str(backbone),
                    action_id=int(action_id),
                    seed=int(seed),
                    epochs=int(args.epochs),
                    batch_size=int(args.batch_size),
                    num_workers=int(args.num_workers),
                    lr=float(args.lr),
                    weight_decay=float(args.weight_decay),
                    sequence_length=int(args.sequence_length),
                    joints=int(args.joints),
                    device=str(args.device),
                    hidden_dim=int(args.hidden_dim),
                    num_layers=int(args.num_layers),
                )
                if not ok:
                    errors.append(err)
                    print(f"  !! {err}", flush=True)
                    continue

                summary = _load_metric(run_dir / "summary.json")
                test_metric = summary.get("test_metric", {})
                records.append(
                    {
                        "backbone": str(backbone),
                        "action_id": int(action_id),
                        "seed": int(seed),
                        "test_acc": _safe_float(test_metric.get("accuracy"), 0.0),
                        "test_macro_f1": _safe_float(test_metric.get("macro_f1"), 0.0),
                        "test_num_samples": int(test_metric.get("num_samples", 0)),
                    }
                )

    by_backbone_action: Dict[str, Dict[int, Dict[str, float]]] = {}
    for b in args.backbones:
        by_backbone_action[str(b)] = {}
        for a in args.actions:
            sub = [r for r in records if r["backbone"] == str(b) and int(r["action_id"]) == int(a)]
            if not sub:
                by_backbone_action[str(b)][int(a)] = {
                    "acc_mean": 0.0,
                    "acc_std": 0.0,
                    "macro_f1_mean": 0.0,
                    "macro_f1_std": 0.0,
                    "num_runs": 0,
                }
                continue
            accs = [_safe_float(x["test_acc"]) for x in sub]
            f1s = [_safe_float(x["test_macro_f1"]) for x in sub]
            by_backbone_action[str(b)][int(a)] = {
                "acc_mean": mean(accs),
                "acc_std": pstdev(accs) if len(accs) > 1 else 0.0,
                "macro_f1_mean": mean(f1s),
                "macro_f1_std": pstdev(f1s) if len(f1s) > 1 else 0.0,
                "num_runs": len(sub),
            }

    aggregate: Dict[str, Dict[str, float]] = {}
    for b in args.backbones:
        b_str = str(b)
        vals = [by_backbone_action[b_str][int(a)]["acc_mean"] for a in args.actions if by_backbone_action[b_str][int(a)]["num_runs"] > 0]
        f1_vals = [
            by_backbone_action[b_str][int(a)]["macro_f1_mean"] for a in args.actions if by_backbone_action[b_str][int(a)]["num_runs"] > 0
        ]
        aggregate[b_str] = {
            "action_mean_acc": mean(vals) if vals else 0.0,
            "action_std_acc": pstdev(vals) if len(vals) > 1 else 0.0,
            "action_mean_macro_f1": mean(f1_vals) if f1_vals else 0.0,
            "action_std_macro_f1": pstdev(f1_vals) if len(f1_vals) > 1 else 0.0,
            "num_actions_covered": len(vals),
        }

    summary = {
        "manifest": str(Path(args.manifest).resolve()),
        "output_root": str(output_root),
        "settings": {
            "seeds": list(args.seeds),
            "actions": list(args.actions),
            "backbones": list(args.backbones),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "device": str(args.device),
        },
        "aggregate": aggregate,
        "by_backbone_action": by_backbone_action,
        "records": records,
        "errors": errors,
        # Existing EGCN reference in this repo's report (cv_rd + MultiModal MLE).
        "egcn_reference": {
            "uiprmd_action_mean_acc": 0.918050,
            "source": "reports/S2_分类对比_20260310.md",
            "note": "Protocol still not perfectly matched; this is reference only.",
        },
    }
    json_path = output_root / "backbone_compare_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    lines.append("# UI-PRMD 动作级二分类主干对比（InfoGCN vs GraphTemporal）")
    lines.append("")
    lines.append(f"- manifest: `{summary['manifest']}`")
    lines.append(f"- actions: `{list(args.actions)}`")
    lines.append(f"- seeds: `{list(args.seeds)}`")
    lines.append(f"- epochs: `{int(args.epochs)}`")
    lines.append(f"- batch_size: `{int(args.batch_size)}`")
    lines.append("")
    lines.append("## 聚合结果（按 action 先求均值，再跨 action 平均）")
    for b in args.backbones:
        b_str = str(b)
        a = aggregate.get(b_str, {})
        lines.append(
            f"- {b_str}: "
            f"action_mean_acc={_fmt(_safe_float(a.get('action_mean_acc')), _safe_float(a.get('action_std_acc')))}, "
            f"action_mean_macro_f1={_fmt(_safe_float(a.get('action_mean_macro_f1')), _safe_float(a.get('action_std_macro_f1')))}, "
            f"covered_actions={int(a.get('num_actions_covered', 0))}"
        )
    lines.append("")
    lines.append("## 每个动作（acc, mean +/- std）")
    for action_id in args.actions:
        row = [f"- action {int(action_id)}:"]
        for b in args.backbones:
            b_str = str(b)
            m = by_backbone_action[b_str][int(action_id)]
            row.append(f"{b_str}={_fmt(m['acc_mean'], m['acc_std'])}")
        lines.append(" ".join(row))
    lines.append("")
    lines.append("## EGCN 参考")
    lines.append("- EGCN UI-PRMD mean acc (report reference): `0.918050`")
    lines.append("")
    if errors:
        lines.append("## 运行错误")
        for e in errors:
            lines.append(f"- {e}")

    md_path = output_root / "backbone_compare_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
