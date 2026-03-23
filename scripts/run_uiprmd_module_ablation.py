import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]


VARIANT_PRESETS: Dict[str, Dict[str, object]] = {
    "native": {
        "cls_head_type": "native",
        "cls_hidden_dim": 256,
        "cls_action_emb_dim": 0,
        "cls_use_kinematic_aux": False,
        "num_actions": 10,
        "note": "InfoGCN native classifier only",
    },
    "linear": {
        "cls_head_type": "linear",
        "cls_hidden_dim": 256,
        "cls_action_emb_dim": 0,
        "cls_use_kinematic_aux": False,
        "num_actions": 10,
        "note": "Replace native head with linear head",
    },
    "linear_actionemb": {
        "cls_head_type": "linear",
        "cls_hidden_dim": 256,
        "cls_action_emb_dim": 8,
        "cls_use_kinematic_aux": False,
        "num_actions": 10,
        "note": "Linear head + action embedding",
    },
    "linear_kin": {
        "cls_head_type": "linear",
        "cls_hidden_dim": 256,
        "cls_action_emb_dim": 0,
        "cls_use_kinematic_aux": True,
        "num_actions": 10,
        "note": "Linear head + kinematic auxiliary stats",
    },
    "linear_actionemb_kin": {
        "cls_head_type": "linear",
        "cls_hidden_dim": 256,
        "cls_action_emb_dim": 8,
        "cls_use_kinematic_aux": True,
        "num_actions": 10,
        "note": "Linear head + action embedding + kinematic auxiliary stats",
    },
    "mlp_actionemb_kin": {
        "cls_head_type": "mlp",
        "cls_hidden_dim": 256,
        "cls_action_emb_dim": 8,
        "cls_use_kinematic_aux": True,
        "num_actions": 10,
        "note": "MLP head + action embedding + kinematic auxiliary stats",
    },
}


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
    parser = argparse.ArgumentParser(description="Stage-wise module ablation on UI-PRMD cv_rd protocol.")
    parser.add_argument("--manifest_dir", required=True, type=str)
    parser.add_argument("--output_root", required=True, type=str)
    parser.add_argument("--variants", nargs="+", type=str, default=list(VARIANT_PRESETS.keys()))
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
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
    parser.add_argument("--resume", action="store_true", help="Skip variants with existing cvrd_summary.json.")
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    unknown = [v for v in args.variants if v not in VARIANT_PRESETS]
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}. Available: {sorted(VARIANT_PRESETS.keys())}")

    py = sys.executable
    runner_py = str((ROOT / "scripts" / "run_uiprmd_cvrd_infogcn.py").resolve())
    env = os.environ.copy()
    if str(args.cuda_visible_devices).strip():
        env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices).strip()

    records: List[Dict[str, object]] = []
    errors: List[str] = []

    for idx, variant in enumerate(args.variants, start=1):
        cfg = VARIANT_PRESETS[str(variant)]
        out_dir = output_root / str(variant)
        summary_path = out_dir / "cvrd_summary.json"
        print(f"[{idx}/{len(args.variants)}] variant={variant} -> {out_dir}", flush=True)

        if bool(args.resume) and summary_path.exists():
            print(f"  resume hit: {summary_path}", flush=True)
            summary_obj = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            cmd = [
                py,
                runner_py,
                "--manifest_dir",
                str(manifest_dir),
                "--output_root",
                str(out_dir),
                "--folds",
                *[str(int(x)) for x in args.folds],
                "--seeds",
                *[str(int(x)) for x in args.seeds],
                "--epochs",
                str(int(args.epochs)),
                "--batch_size",
                str(int(args.batch_size)),
                "--lr",
                str(float(args.lr)),
                "--weight_decay",
                str(float(args.weight_decay)),
                "--sequence_length",
                str(int(args.sequence_length)),
                "--joints",
                str(int(args.joints)),
                "--device",
                str(args.device),
                "--num_workers",
                str(int(args.num_workers)),
                "--dropout",
                str(float(args.dropout)),
                "--num_heads",
                str(int(args.num_heads)),
                "--noise_ratio",
                str(float(args.noise_ratio)),
                "--k_hop",
                str(int(args.k_hop)),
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
                "--checkpoint",
                str(args.checkpoint),
                "--cls_head_type",
                str(cfg["cls_head_type"]),
                "--cls_hidden_dim",
                str(int(cfg["cls_hidden_dim"])),
                "--cls_action_emb_dim",
                str(int(cfg["cls_action_emb_dim"])),
                "--num_actions",
                str(int(cfg["num_actions"])),
            ]
            if str(args.cuda_visible_devices).strip():
                cmd.extend(["--cuda_visible_devices", str(args.cuda_visible_devices).strip()])
            if bool(args.use_uiprmd_angles):
                cmd.append("--use_uiprmd_angles")
            if bool(args.disable_normalize):
                cmd.append("--disable_normalize")
            if bool(cfg["cls_use_kinematic_aux"]):
                cmd.append("--cls_use_kinematic_aux")

            rc = _run_cmd(cmd, env=env, log_path=out_dir / "ablation_variant.log")
            if rc != 0:
                err = f"variant failed: {variant} rc={rc}"
                errors.append(err)
                print(f"  !! {err}", flush=True)
                continue
            if not summary_path.exists():
                err = f"missing summary for variant={variant}: {summary_path}"
                errors.append(err)
                print(f"  !! {err}", flush=True)
                continue
            summary_obj = json.loads(summary_path.read_text(encoding="utf-8"))

        overall = summary_obj.get("overall", {}) if isinstance(summary_obj, dict) else {}
        records.append(
            {
                "variant": str(variant),
                "note": str(cfg["note"]),
                "run_root": str(out_dir),
                "num_runs": int(overall.get("num_runs", 0)),
                "accuracy_mean": _safe_float(overall.get("accuracy_mean"), 0.0),
                "accuracy_std": _safe_float(overall.get("accuracy_std"), 0.0),
                "macro_f1_mean": _safe_float(overall.get("macro_f1_mean"), 0.0),
                "macro_f1_std": _safe_float(overall.get("macro_f1_std"), 0.0),
                "spearman_mean": _safe_float(overall.get("spearman_mean"), 0.0),
                "spearman_std": _safe_float(overall.get("spearman_std"), 0.0),
                "spearman_best": _safe_float(overall.get("spearman_best"), 0.0),
                "settings": cfg,
            }
        )

    ranked = sorted(records, key=lambda x: float(x.get("spearman_mean", 0.0)), reverse=True)
    baseline = next((r for r in records if str(r.get("variant")) == "native"), None)
    baseline_sp = _safe_float(baseline.get("spearman_mean"), 0.0) if baseline else 0.0

    out = {
        "manifest_dir": str(manifest_dir),
        "output_root": str(output_root),
        "settings": vars(args),
        "records": records,
        "ranked_by_spearman": ranked,
        "baseline_variant": "native",
        "baseline_spearman_mean": baseline_sp,
        "errors": errors,
    }
    out_json = output_root / "ablation_summary.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines: List[str] = []
    lines.append("# UI-PRMD 模块逐步接入消融（cv_rd）")
    lines.append("")
    lines.append(f"- manifest_dir: `{manifest_dir}`")
    lines.append(f"- variants: `{list(args.variants)}`")
    lines.append(f"- folds: `{list(args.folds)}`")
    lines.append(f"- seeds: `{list(args.seeds)}`")
    lines.append(f"- epochs: `{int(args.epochs)}`")
    lines.append("")
    lines.append("## Ranking (by Spearman mean)")
    if not ranked:
        lines.append("- no valid results")
    else:
        for r in ranked:
            sp = _safe_float(r.get("spearman_mean"), 0.0)
            gap = sp - baseline_sp
            lines.append(
                f"- {r['variant']}: spearman={sp:.6f} +/- {_safe_float(r.get('spearman_std')):.6f}, "
                f"acc={_safe_float(r.get('accuracy_mean')):.6f}, "
                f"macro_f1={_safe_float(r.get('macro_f1_mean')):.6f}, "
                f"delta_vs_native={gap:+.6f}, runs={int(r.get('num_runs', 0))}"
            )
            lines.append(f"  note: {r['note']}")
    lines.append("")
    lines.append(f"- errors: `{len(errors)}`")
    for e in errors:
        lines.append(f"  - {e}")

    out_md = output_root / "ablation_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved: {out_json}")
    print(f"Saved: {out_md}")
    if ranked:
        best = ranked[0]
        print(
            f"Best variant: {best['variant']} | spearman={_safe_float(best.get('spearman_mean')):.6f} "
            f"+/- {_safe_float(best.get('spearman_std')):.6f}"
        )
    if errors:
        print(f"Errors: {len(errors)}")


if __name__ == "__main__":
    main()
