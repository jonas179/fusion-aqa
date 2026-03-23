import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _run(cmd: List[str], cwd: Path, env: Dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        f.write("CMD: " + " ".join(cmd) + "\n\n")
        f.flush()
        p = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=f, stderr=subprocess.STDOUT)
        return int(p.wait())


def _write_yaml(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run P2 ablation on current train_aqa pipeline. "
        "Default variants are A0/A1 (DACA excluded)."
    )
    parser.add_argument("--base_config", default="configs/p2_base_dualtrack.yaml", type=str)
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--template_bank", required=True, type=str)
    parser.add_argument("--template_bank_neg", default="", type=str)
    parser.add_argument("--output_dir", default="runs/p2_daca_ablation", type=str)
    parser.add_argument("--seeds", default="42,43,44", type=str)
    parser.add_argument("--epochs", default=12, type=int)
    parser.add_argument("--gpu", default="", type=str)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--align_weight", default=0.05, type=float)
    parser.add_argument("--a2_gate_entropy_weight", default=0.005, type=float)
    parser.add_argument(
        "--variants",
        default="A0_none,A1_softdtw",
        type=str,
        help="Comma-separated subset from: A0_none,A1_softdtw,A2_daca. "
        "Default excludes DACA to avoid interference.",
    )
    parser.add_argument(
        "--align_injection_mode",
        default="",
        type=str,
        help="Optional override for model.align_injection_mode",
    )
    parser.add_argument(
        "--daca_dev_mode",
        default="",
        type=str,
        help="Optional override for model.daca_dev_mode",
    )
    parser.add_argument(
        "--align_backbone_detach",
        default="",
        type=str,
        help="Optional override for loss.align_backbone_detach: true|false",
    )
    args = parser.parse_args()

    base_cfg_path = (ROOT / args.base_config).resolve()
    manifest = str((ROOT / args.manifest).resolve())
    template_bank = str((ROOT / args.template_bank).resolve())
    template_bank_neg = str((ROOT / args.template_bank_neg).resolve()) if str(args.template_bank_neg).strip() else ""
    out_root = (ROOT / args.output_dir).resolve()
    cfg_dir = out_root / "configs"
    out_root.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    with base_cfg_path.open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    seed_list = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    if args.smoke:
        seed_list = seed_list[:1]

    all_variants = {
        "A0_none": {"align_mode": "none", "align_weight": 0.0, "gate_entropy_weight": 0.0},
        "A1_softdtw": {
            "align_mode": "soft_dtw",
            "align_weight": float(max(0.0, args.align_weight)),
            "gate_entropy_weight": 0.0,
        },
        "A2_daca": {
            "align_mode": "daca",
            "align_weight": float(max(0.0, args.align_weight)),
            "gate_entropy_weight": float(max(0.0, args.a2_gate_entropy_weight)),
        },
    }
    requested = [v.strip() for v in str(args.variants).split(",") if v.strip()]
    if not requested:
        raise ValueError("No valid variants in --variants")
    invalid = [v for v in requested if v not in all_variants]
    if invalid:
        raise ValueError(
            f"Invalid variant(s) in --variants: {invalid}. "
            f"Expected subset of {list(all_variants.keys())}"
        )
    variants = {k: all_variants[k] for k in requested}

    if args.smoke:
        run_epochs = 1
    else:
        run_epochs = int(max(1, args.epochs))

    env = os.environ.copy()
    if str(args.gpu).strip():
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu).strip()

    records = []
    errors = []
    for variant_name, vp in variants.items():
        for seed in seed_list:
            cfg = json.loads(json.dumps(base_cfg))
            cfg["seed"] = int(seed)
            cfg["optim"]["epochs"] = int(run_epochs)
            cfg["model"]["align_mode"] = str(vp["align_mode"])
            cfg["model"]["enable_daca"] = bool(str(vp["align_mode"]) == "daca")
            if str(args.align_injection_mode).strip():
                cfg["model"]["align_injection_mode"] = str(args.align_injection_mode).strip().lower()
            if str(args.daca_dev_mode).strip():
                cfg["model"]["daca_dev_mode"] = str(args.daca_dev_mode).strip().lower()
            cfg["model"]["template_bank_path"] = template_bank
            if template_bank_neg:
                cfg["model"]["template_bank_neg_path"] = template_bank_neg
            cfg["loss"]["align_weight"] = float(vp["align_weight"])
            cfg["loss"]["gate_entropy_weight"] = float(vp["gate_entropy_weight"])
            if str(args.align_backbone_detach).strip():
                raw = str(args.align_backbone_detach).strip().lower()
                if raw in {"1", "true", "yes", "y", "on"}:
                    cfg["loss"]["align_backbone_detach"] = True
                elif raw in {"0", "false", "no", "n", "off"}:
                    cfg["loss"]["align_backbone_detach"] = False
                else:
                    raise ValueError(
                        "Invalid --align_backbone_detach value. Expected true|false."
                    )
            # P2 focuses on ranking/regression; do not gate best checkpoint by violation.
            if isinstance(cfg.get("eval"), dict):
                cfg["eval"].pop("min_violation_f1_for_best", None)

            cfg_path = cfg_dir / f"{variant_name}_s{seed}.yaml"
            _write_yaml(cfg_path, cfg)

            run_dir = out_root / f"{variant_name}_s{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            train_cmd = [
                sys.executable,
                str((ROOT / "scripts" / "train_aqa.py").resolve()),
                "--config",
                str(cfg_path),
                "--manifest",
                manifest,
                "--output_dir",
                str(run_dir),
            ]
            rc = _run(train_cmd, cwd=ROOT, env=env, log_path=run_dir / "train.log")
            if rc != 0:
                errors.append(f"train failed: {variant_name} seed={seed} rc={rc}")
                continue

            eval_json = run_dir / "eval_test.json"
            eval_cmd = [
                sys.executable,
                str((ROOT / "scripts" / "evaluate.py").resolve()),
                "--config",
                str(cfg_path),
                "--manifest",
                manifest,
                "--checkpoint",
                str(run_dir / "best.pt"),
                "--split",
                "test",
                "--output_json",
                str(eval_json),
                "--export_internal_stats",
            ]
            rc = _run(eval_cmd, cwd=ROOT, env=env, log_path=run_dir / "eval.log")
            if rc != 0 or not eval_json.exists():
                errors.append(f"eval failed: {variant_name} seed={seed} rc={rc}")
                continue

            payload = json.loads(eval_json.read_text(encoding="utf-8"))
            m = payload.get("metrics", {}).get("overall", {})
            i = payload.get("metrics", {}).get("internal_stats", {})
            records.append(
                {
                    "variant": variant_name,
                    "seed": int(seed),
                    "run_dir": str(run_dir),
                    "overall": m,
                    "internal_stats": i,
                }
            )

    by_variant: Dict[str, Dict[str, float]] = {}
    metrics = ["mae", "spearman", "pearson", "score_pred_std_ratio", "quality_acc", "violation_f1"]
    for name in variants.keys():
        subset = [r for r in records if r["variant"] == name]
        if not subset:
            continue
        row = {"n_runs": float(len(subset))}
        for k in metrics:
            vals = [float(s["overall"].get(k, 0.0)) for s in subset]
            row[f"{k}_mean"] = float(sum(vals) / max(1, len(vals)))
            row[f"{k}_min"] = float(min(vals))
            row[f"{k}_max"] = float(max(vals))
        gate_vals = [float(s["internal_stats"].get("align_gate_mean", 0.0)) for s in subset]
        row["align_gate_mean"] = float(sum(gate_vals) / max(1, len(gate_vals))) if gate_vals else 0.0
        by_variant[name] = row

    has_required_for_order = (
        "A2_daca" in by_variant and "A1_softdtw" in by_variant and "A0_none" in by_variant
    )
    summary = {
        "base_config": str(base_cfg_path),
        "manifest": manifest,
        "template_bank": template_bank,
        "template_bank_neg": template_bank_neg,
        "selected_variants": list(variants.keys()),
        "align_injection_mode": str(args.align_injection_mode).strip().lower(),
        "daca_dev_mode": str(args.daca_dev_mode).strip().lower(),
        "align_backbone_detach": str(args.align_backbone_detach).strip().lower(),
        "smoke": bool(args.smoke),
        "epochs": int(run_epochs),
        "seeds": seed_list,
        "records": records,
        "by_variant": by_variant,
        "errors": errors,
        "a2_gt_a1_gt_a0_spearman": (
            (
                by_variant["A2_daca"]["spearman_mean"]
                > by_variant["A1_softdtw"]["spearman_mean"]
                > by_variant["A0_none"]["spearman_mean"]
            )
            if has_required_for_order
            else None
        ),
    }

    out_json = out_root / "p2_daca_ablation_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {out_json}")
    if errors:
        print("Errors:")
        for e in errors:
            print("  -", e)
    else:
        print("Done without run-time errors.")


if __name__ == "__main__":
    main()
