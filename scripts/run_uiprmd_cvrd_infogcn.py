import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]


def _safe_float(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _run_cmd(cmd: List[str], env: Dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return int(p.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run UI-PRMD cv_rd (folds x seeds) with InfoGCN and aggregate Spearman.")
    parser.add_argument("--manifest_dir", required=True, type=str, help="Directory containing uiprmd_cvrd_fold*.jsonl")
    parser.add_argument("--output_root", required=True, type=str)
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--sequence_length", type=int, default=120)
    parser.add_argument("--joints", type=int, default=22)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cuda_visible_devices", type=str, default="")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num_heads", type=int, default=3)
    parser.add_argument("--noise_ratio", type=float, default=0.0)
    parser.add_argument("--k_hop", type=int, default=1)
    parser.add_argument("--cls_head_type", type=str, default="native", choices=["native", "linear", "mlp"])
    parser.add_argument("--cls_hidden_dim", type=int, default=256)
    parser.add_argument("--cls_action_emb_dim", type=int, default=0)
    parser.add_argument("--cls_use_kinematic_aux", action="store_true")
    parser.add_argument("--num_actions", type=int, default=10)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--use_uiprmd_angles", action="store_true")
    parser.add_argument("--disable_normalize", action="store_true")
    parser.add_argument("--scheduler", type=str, default="none", choices=["none", "plateau", "cosine"])
    parser.add_argument("--lr_patience", type=int, default=2)
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--early_stop_patience", type=int, default=-1)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0)
    parser.add_argument("--checkpoint", type=str, default="best.pt", choices=["best.pt", "last.pt"])
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    train_py = str((ROOT / "scripts" / "train_infogcn_cls.py").resolve())
    eval_py = str((ROOT / "scripts" / "evaluate_binary_spearman.py").resolve())

    env = os.environ.copy()
    if str(args.cuda_visible_devices).strip():
        env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices).strip()

    records: List[Dict] = []
    errors: List[str] = []

    total = len(args.folds) * len(args.seeds)
    cur = 0
    for fold in args.folds:
        manifest = manifest_dir / f"uiprmd_cvrd_fold{int(fold)}.jsonl"
        if not manifest.exists():
            errors.append(f"missing manifest for fold={fold}: {manifest}")
            continue
        for seed in args.seeds:
            cur += 1
            run_dir = output_root / f"fold_{int(fold)}" / f"seed_{int(seed)}"
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"[{cur}/{total}] fold={fold} seed={seed} -> {run_dir}", flush=True)

            train_cmd = [
                py,
                train_py,
                "--manifest",
                str(manifest),
                "--output_dir",
                str(run_dir),
                "--dataset",
                "uiprmd",
                "--label_mode",
                "uiprmd_binary",
                "--backbone",
                "infogcn",
                "--action_id",
                "-1",
                "--sequence_length",
                str(int(args.sequence_length)),
                "--joints",
                str(int(args.joints)),
                "--batch_size",
                str(int(args.batch_size)),
                "--num_workers",
                str(int(args.num_workers)),
                "--epochs",
                str(int(args.epochs)),
                "--lr",
                str(float(args.lr)),
                "--weight_decay",
                str(float(args.weight_decay)),
                "--seed",
                str(int(seed)),
                "--device",
                str(args.device),
                "--dropout",
                str(float(args.dropout)),
                "--noise_ratio",
                str(float(args.noise_ratio)),
                "--k_hop",
                str(int(args.k_hop)),
                "--num_heads",
                str(int(args.num_heads)),
                "--cls_head_type",
                str(args.cls_head_type),
                "--cls_hidden_dim",
                str(int(args.cls_hidden_dim)),
                "--cls_action_emb_dim",
                str(int(args.cls_action_emb_dim)),
                "--num_actions",
                str(int(args.num_actions)),
                "--grad_clip",
                str(float(args.grad_clip)),
                "--scheduler",
                str(args.scheduler),
                "--lr_patience",
                str(int(args.lr_patience)),
                "--lr_factor",
                str(float(args.lr_factor)),
                "--min_lr",
                str(float(args.min_lr)),
                "--early_stop_patience",
                str(int(args.early_stop_patience)),
                "--early_stop_min_delta",
                str(float(args.early_stop_min_delta)),
            ]
            if bool(args.use_uiprmd_angles):
                train_cmd.append("--use_uiprmd_angles")
            if bool(args.disable_normalize):
                train_cmd.append("--disable_normalize")
            if bool(args.cls_use_kinematic_aux):
                train_cmd.append("--cls_use_kinematic_aux")

            rc = _run_cmd(train_cmd, env=env, log_path=run_dir / "train.log")
            if rc != 0:
                errors.append(f"train failed: fold={fold} seed={seed} rc={rc}")
                continue

            eval_cmd = [
                py,
                eval_py,
                "--run_dir",
                str(run_dir),
                "--checkpoint",
                str(args.checkpoint),
                "--split",
                "test",
                "--device",
                "cpu",
                "--output_name",
                "binary_spearman_eval.json",
            ]
            rc = _run_cmd(eval_cmd, env=env, log_path=run_dir / "eval.log")
            if rc != 0:
                errors.append(f"eval failed: fold={fold} seed={seed} rc={rc}")
                continue

            ev_path = run_dir / "binary_spearman_eval.json"
            if not ev_path.exists():
                errors.append(f"missing eval json: fold={fold} seed={seed}")
                continue
            ev = json.loads(ev_path.read_text(encoding="utf-8"))
            records.append(
                {
                    "fold": int(fold),
                    "seed": int(seed),
                    "run_dir": str(run_dir),
                    "accuracy": _safe_float(ev.get("accuracy"), 0.0),
                    "macro_f1": _safe_float(ev.get("macro_f1"), 0.0),
                    "spearman_prob_label": _safe_float(ev.get("spearman_prob_label"), 0.0),
                    "num_samples": int(ev.get("num_samples", 0)),
                }
            )

    fold_summary: Dict[str, Dict] = {}
    for fold in args.folds:
        sub = [r for r in records if int(r["fold"]) == int(fold)]
        if not sub:
            fold_summary[f"fold_{int(fold)}"] = {"num_runs": 0}
            continue
        acc = [float(r["accuracy"]) for r in sub]
        f1 = [float(r["macro_f1"]) for r in sub]
        sp = [float(r["spearman_prob_label"]) for r in sub]
        fold_summary[f"fold_{int(fold)}"] = {
            "num_runs": len(sub),
            "accuracy_mean": float(sum(acc) / len(acc)),
            "accuracy_std": float(statistics.pstdev(acc) if len(acc) > 1 else 0.0),
            "macro_f1_mean": float(sum(f1) / len(f1)),
            "macro_f1_std": float(statistics.pstdev(f1) if len(f1) > 1 else 0.0),
            "spearman_mean": float(sum(sp) / len(sp)),
            "spearman_std": float(statistics.pstdev(sp) if len(sp) > 1 else 0.0),
        }

    overall_acc = [float(r["accuracy"]) for r in records]
    overall_f1 = [float(r["macro_f1"]) for r in records]
    overall_sp = [float(r["spearman_prob_label"]) for r in records]
    overall = {
        "num_runs": len(records),
        "accuracy_mean": float(sum(overall_acc) / len(overall_acc)) if overall_acc else 0.0,
        "accuracy_std": float(statistics.pstdev(overall_acc) if len(overall_acc) > 1 else 0.0),
        "macro_f1_mean": float(sum(overall_f1) / len(overall_f1)) if overall_f1 else 0.0,
        "macro_f1_std": float(statistics.pstdev(overall_f1) if len(overall_f1) > 1 else 0.0),
        "spearman_mean": float(sum(overall_sp) / len(overall_sp)) if overall_sp else 0.0,
        "spearman_std": float(statistics.pstdev(overall_sp) if len(overall_sp) > 1 else 0.0),
        "spearman_best": float(max(overall_sp)) if overall_sp else 0.0,
    }

    out = {
        "manifest_dir": str(manifest_dir),
        "output_root": str(output_root),
        "settings": vars(args),
        "overall": overall,
        "by_fold": fold_summary,
        "records": records,
        "errors": errors,
        "egcn_reference": {
            "uiprmd_binary_spearman_cv_rd_mul": 0.764077,
            "note": "Reference extracted from local EGCN result.pkl statistics.",
        },
    }
    out_json = output_root / "cvrd_summary.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines: List[str] = []
    lines.append("# UI-PRMD cv_rd 协议复验（InfoGCN, binary）")
    lines.append("")
    lines.append(f"- output_root: `{output_root}`")
    lines.append(f"- folds: `{list(args.folds)}`")
    lines.append(f"- seeds: `{list(args.seeds)}`")
    lines.append(f"- use_uiprmd_angles: `{bool(args.use_uiprmd_angles)}`")
    lines.append(f"- cls_head_type: `{str(args.cls_head_type)}`")
    lines.append(f"- cls_action_emb_dim: `{int(args.cls_action_emb_dim)}`")
    lines.append(f"- cls_use_kinematic_aux: `{bool(args.cls_use_kinematic_aux)}`")
    lines.append("")
    lines.append("## Overall")
    lines.append(f"- runs: `{overall['num_runs']}`")
    lines.append(f"- accuracy: `{overall['accuracy_mean']:.6f} +/- {overall['accuracy_std']:.6f}`")
    lines.append(f"- macro_f1: `{overall['macro_f1_mean']:.6f} +/- {overall['macro_f1_std']:.6f}`")
    lines.append(f"- spearman: `{overall['spearman_mean']:.6f} +/- {overall['spearman_std']:.6f}`")
    lines.append(f"- best_spearman: `{overall['spearman_best']:.6f}`")
    ref = 0.764077
    lines.append(f"- gap_to_EGCN_ref(mean): `{ref - overall['spearman_mean']:.6f}`")
    lines.append(f"- gap_to_EGCN_ref(best): `{ref - overall['spearman_best']:.6f}`")
    lines.append("")
    lines.append("## By Fold")
    for fk in sorted(fold_summary.keys()):
        f = fold_summary[fk]
        if int(f.get("num_runs", 0)) == 0:
            lines.append(f"- {fk}: `no runs`")
            continue
        lines.append(
            f"- {fk}: acc=`{f['accuracy_mean']:.6f} +/- {f['accuracy_std']:.6f}`, "
            f"f1=`{f['macro_f1_mean']:.6f} +/- {f['macro_f1_std']:.6f}`, "
            f"sp=`{f['spearman_mean']:.6f} +/- {f['spearman_std']:.6f}`"
        )
    if errors:
        lines.append("")
        lines.append("## Errors")
        for e in errors:
            lines.append(f"- {e}")

    out_md = output_root / "cvrd_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {out_json}")
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
