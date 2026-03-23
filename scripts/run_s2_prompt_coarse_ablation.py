import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml


ROOT = Path(__file__).resolve().parents[1]


VARIANTS: List[Dict[str, Any]] = [
    {
        "name": "direct_no_pf",
        "note": "Direct score head, PromptFusion OFF",
        "patch": {
            "model": {
                "encoder_type": "graph_temporal",
                "enable_prompt_fusion": False,
                "score_head_type": "direct",
                "score_head_use_kinematic_aux": False,
                "score_head_action_emb_dim": 0,
                "use_variational_bottleneck": False,
            },
            "loss": {
                "coarse_weight": 0.0,
                "subgrade_weight": 0.0,
                "coarse_fine_consistency_weight": 0.0,
                "fine_weight": 1.0,
            },
        },
    },
    {
        "name": "direct_with_pf",
        "note": "Direct score head, PromptFusion ON",
        "patch": {
            "model": {
                "encoder_type": "graph_temporal",
                "enable_prompt_fusion": True,
                "score_head_type": "direct",
                "score_head_use_kinematic_aux": False,
                "score_head_action_emb_dim": 0,
                "use_variational_bottleneck": False,
            },
            "loss": {
                "coarse_weight": 0.0,
                "subgrade_weight": 0.0,
                "coarse_fine_consistency_weight": 0.0,
                "fine_weight": 1.0,
            },
        },
    },
    {
        "name": "coarsefine_no_pf",
        "note": "Coarse-to-fine head, PromptFusion OFF",
        "patch": {
            "model": {
                "encoder_type": "graph_temporal",
                "enable_prompt_fusion": False,
                "score_head_type": "prototype",
                "use_variational_bottleneck": False,
            },
            "loss": {
                "coarse_weight": 0.2,
                "subgrade_weight": 0.1,
                "coarse_fine_consistency_weight": 0.0,
                "fine_weight": 1.0,
            },
        },
    },
    {
        "name": "coarsefine_with_pf",
        "note": "Coarse-to-fine head, PromptFusion ON",
        "patch": {
            "model": {
                "encoder_type": "graph_temporal",
                "enable_prompt_fusion": True,
                "score_head_type": "prototype",
                "use_variational_bottleneck": False,
            },
            "loss": {
                "coarse_weight": 0.2,
                "subgrade_weight": 0.1,
                "coarse_fine_consistency_weight": 0.0,
                "fine_weight": 1.0,
            },
        },
    },
]


def _deep_update(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _run(cmd: List[str], cwd: Path, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT)
    return int(p.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablate PromptFusion and coarse/fine score head on S2 train_aqa pipeline.")
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--output_root", required=True, type=str)
    parser.add_argument("--base_config", default="configs/s2_core_v4_direct.yaml", type=str)
    parser.add_argument("--epochs", default=6, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--variants", nargs="+", default=[v["name"] for v in VARIANTS], type=str)
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    base_cfg_path = Path(args.base_config)
    if not base_cfg_path.is_absolute():
        base_cfg_path = (ROOT / base_cfg_path).resolve()
    base_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))

    variant_map = {str(v["name"]): v for v in VARIANTS}
    unknown = [x for x in args.variants if x not in variant_map]
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}. Available: {sorted(variant_map.keys())}")

    records: List[Dict[str, Any]] = []
    errors: List[str] = []
    py = sys.executable

    for idx, vname in enumerate(args.variants, start=1):
        v = variant_map[str(vname)]
        run_dir = output_root / str(vname)
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{idx}/{len(args.variants)}] {vname} -> {run_dir}", flush=True)

        cfg = copy.deepcopy(base_cfg)
        cfg["seed"] = int(args.seed)
        cfg["device"] = str(args.device)
        cfg.setdefault("optim", {})
        cfg["optim"]["epochs"] = int(args.epochs)
        _deep_update(cfg, v["patch"])
        cfg_path = run_dir / "config_used.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

        train_cmd = [
            py,
            str((ROOT / "scripts" / "train_aqa.py").resolve()),
            "--config",
            str(cfg_path),
            "--manifest",
            str(Path(args.manifest).resolve()),
            "--output_dir",
            str(run_dir),
        ]
        rc = _run(train_cmd, cwd=ROOT, log_path=run_dir / "train.log")
        if rc != 0:
            errors.append(f"train failed: {vname} rc={rc}")
            continue

        ckpt = run_dir / "best.pt"
        eval_json = run_dir / "eval_test.json"
        eval_cmd = [
            py,
            str((ROOT / "scripts" / "evaluate.py").resolve()),
            "--config",
            str(cfg_path),
            "--manifest",
            str(Path(args.manifest).resolve()),
            "--checkpoint",
            str(ckpt),
            "--split",
            "test",
            "--output_json",
            str(eval_json),
            "--export_internal_stats",
        ]
        rc = _run(eval_cmd, cwd=ROOT, log_path=run_dir / "eval.log")
        if rc != 0:
            errors.append(f"eval failed: {vname} rc={rc}")
            continue
        if not eval_json.exists():
            errors.append(f"missing eval json: {vname}")
            continue

        payload = json.loads(eval_json.read_text(encoding="utf-8"))
        overall = payload.get("metrics", {}).get("overall", {})
        records.append(
            {
                "variant": str(vname),
                "note": str(v["note"]),
                "run_dir": str(run_dir),
                "mae": _safe_float(overall.get("mae"), 0.0),
                "spearman": _safe_float(overall.get("spearman"), 0.0),
                "pearson": _safe_float(overall.get("pearson"), 0.0),
                "quality_acc": _safe_float(overall.get("quality_acc"), 0.0),
                "violation_f1": _safe_float(overall.get("violation_f1"), 0.0),
                "score_pred_std_ratio": _safe_float(overall.get("score_pred_std_ratio"), 0.0),
            }
        )

    ranked = sorted(records, key=lambda x: float(x.get("spearman", 0.0)), reverse=True)
    out = {
        "manifest": str(Path(args.manifest).resolve()),
        "base_config": str(base_cfg_path),
        "settings": vars(args),
        "records": records,
        "ranked_by_spearman": ranked,
        "errors": errors,
    }
    out_json = output_root / "prompt_coarse_ablation_summary.json"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines: List[str] = []
    lines.append("# S2 PromptFusion + 粗细评分 消融")
    lines.append("")
    lines.append(f"- manifest: `{out['manifest']}`")
    lines.append(f"- base_config: `{out['base_config']}`")
    lines.append(f"- epochs: `{int(args.epochs)}`")
    lines.append(f"- seed: `{int(args.seed)}`")
    lines.append("")
    lines.append("## Ranking (by Spearman)")
    if not ranked:
        lines.append("- no successful runs")
    else:
        for r in ranked:
            lines.append(
                f"- {r['variant']}: spearman={r['spearman']:.6f}, "
                f"mae={r['mae']:.6f}, pearson={r['pearson']:.6f}, "
                f"quality_acc={r['quality_acc']:.6f}, violation_f1={r['violation_f1']:.6f}, "
                f"pred_std_ratio={r['score_pred_std_ratio']:.6f}"
            )
            lines.append(f"  note: {r['note']}")
    lines.append("")
    lines.append(f"- errors: `{len(errors)}`")
    for e in errors:
        lines.append(f"  - {e}")

    out_md = output_root / "prompt_coarse_ablation_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {out_json}")
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
