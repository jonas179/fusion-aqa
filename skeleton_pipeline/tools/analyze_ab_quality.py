# -*- coding: utf-8 -*-
"""
analyze_ab_quality.py
对 A/B 样本做“边界质量抽检”：
1) 基于 V2 指标计算风险分数，优先抽取最容易出问题的 A/B；
2) 可选渲染 overlay 视频，做最终人工复核。

示例：
    python tools/analyze_ab_quality.py --dataset fitness_aqa --action OHP --split train --n-a 20 --n-b 20
    python tools/analyze_ab_quality.py --dataset fitness_aqa --action OHP --split train --n-a 15 --n-b 15 --render
"""
import argparse
import os
import sys
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config_gpu as cfg_gpu


def _sanitize_run_tag(tag: str) -> str:
    s = str(tag or "").strip()
    bad = '<>:"/\\|?*'
    for ch in bad:
        s = s.replace(ch, "_")
    return s


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def _latest_audit_markers(dataset: str) -> tuple[str, str]:
    root = cfg_gpu.DATA_ROOT_GPU
    qpath = _read_text(os.path.join(root, f"_latest_quality_report_{dataset}.txt"))
    epath = _read_text(os.path.join(root, f"_latest_extract_report_{dataset}.txt"))
    if not (qpath and os.path.exists(qpath)):
        qpath = ""
    if not (epath and os.path.exists(epath)):
        epath = ""
    return qpath, epath


def _latest_run_tag(dataset: str) -> str:
    runs_root = os.path.join(cfg_gpu.DATA_ROOT_GPU, "runs")
    marker_candidates = [
        os.path.join(runs_root, f"_latest_run_tag_{dataset}.txt"),
        os.path.join(runs_root, "_latest_run_tag.txt"),
    ]
    for p in marker_candidates:
        tag = _sanitize_run_tag(_read_text(p))
        if tag:
            return tag
    return ""


def _run_tag_report_paths(dataset: str, run_tag: str) -> tuple[str, str]:
    root = os.path.join(cfg_gpu.DATA_ROOT_GPU, "runs", run_tag)
    if dataset == "llsp":
        return (
            os.path.join(root, "LLSP", "quality_report_v2.csv"),
            os.path.join(root, "LLSP", "extract_report_gpu.csv"),
        )
    return (
        os.path.join(root, "FitnessAQA", "quality_report_v2.csv"),
        os.path.join(root, "FitnessAQA", "extract_report_gpu.csv"),
    )


def _resolve_quality_report(dataset: str, custom: Optional[str], run_tag: str) -> str:
    if custom:
        return custom
    if run_tag:
        qpath, _ = _run_tag_report_paths(dataset, run_tag)
        if os.path.exists(qpath):
            return qpath
    return (
        cfg_gpu.LLSP_QUALITY_REPORT_V2_GPU
        if dataset == "llsp"
        else cfg_gpu.FAQA_QUALITY_REPORT_V2_GPU
    )


def _resolve_extract_report(dataset: str, custom: Optional[str], run_tag: str) -> str:
    if custom:
        return custom
    if run_tag:
        _, epath = _run_tag_report_paths(dataset, run_tag)
        if os.path.exists(epath):
            return epath
    return (
        cfg_gpu.LLSP_EXTRACT_REPORT_GPU
        if dataset == "llsp"
        else cfg_gpu.FAQA_EXTRACT_REPORT_GPU
    )


def _filter_scope(df: pd.DataFrame, dataset: str, action: Optional[str], split: Optional[str]) -> pd.DataFrame:
    out = df.copy()
    if dataset == "fitness_aqa":
        out = out[out["dataset"].isin(["FitnessAQA_OHP", "FitnessAQA_Squat"])]
        if action == "OHP":
            out = out[out["dataset"] == "FitnessAQA_OHP"]
        elif action == "Squat":
            out = out[out["dataset"] == "FitnessAQA_Squat"]
    else:
        out = out[out["dataset"] == "LLSP"]
    if split:
        out = out[out["split"] == split]
    return out


def _clip01(x: pd.Series) -> pd.Series:
    return x.clip(lower=0.0, upper=1.0)


def add_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    vfr_bad = _clip01((0.98 - out["valid_frame_ratio"].fillna(0.0)) / 0.98)
    cjv_bad = _clip01((0.95 - out["critical_joint_visible_ratio"].fillna(0.0)) / 0.95)
    bone_bad = _clip01(out["bone_len_cv"].fillna(0.0) / 0.18)
    angle_bad = _clip01(out["impossible_angle_rate"].fillna(0.0) / 0.15)
    jerk_bad = _clip01(out["jerk_p95_norm"].fillna(0.0) / 3000.0)

    # 与 D 判定主因同向：vfr/cjv/imp_angle/bone_cv 优先，jerk 次之
    out["ab_risk_score"] = (
        0.30 * vfr_bad
        + 0.25 * cjv_bad
        + 0.20 * angle_bad
        + 0.20 * bone_bad
        + 0.05 * jerk_bad
    )
    return out


def _risk_stats(df: pd.DataFrame, grade: str) -> str:
    sub = df[df["grade"] == grade]
    if len(sub) == 0:
        return f"{grade}: 0"
    s = sub["ab_risk_score"]
    return (
        f"{grade}: {len(sub)} | risk mean={float(s.mean()):.3f}, "
        f"p50={float(s.quantile(0.5)):.3f}, p90={float(s.quantile(0.9)):.3f}"
    )


def _pick_hard_cases(df: pd.DataFrame, grade: str, n: int) -> pd.DataFrame:
    sub = df[df["grade"] == grade].copy()
    if len(sub) == 0 or n <= 0:
        return sub.iloc[0:0].copy()
    sub = sub.sort_values(
        ["ab_risk_score", "video_name"],
        ascending=[False, True]
    )
    return sub.head(min(n, len(sub))).copy()


def main():
    parser = argparse.ArgumentParser(description="A/B 边界质量抽检（优先高风险样本）")
    parser.add_argument("--dataset", choices=["fitness_aqa", "llsp"], default="fitness_aqa")
    parser.add_argument("--action", choices=["OHP", "Squat"], default=None, help="仅 fitness_aqa 生效")
    parser.add_argument("--split", choices=["train", "valid", "test"], default=None)
    parser.add_argument("--quality-report", type=str, default=None)
    parser.add_argument("--extract-report", type=str, default=None)
    parser.add_argument("--run-tag", type=str, default="", help="运行标签；为空则默认读取最近一次运行")
    parser.add_argument("--n-a", type=int, default=20, help="抽检 A 样本数（按风险降序）")
    parser.add_argument("--n-b", type=int, default=20, help="抽检 B 样本数（按风险降序）")
    parser.add_argument("--render", action="store_true", help="同时输出 overlay 视频")
    parser.add_argument("--conf-thr", type=float, default=0.05)
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    run_tag = _sanitize_run_tag(args.run_tag)
    marker_q, marker_e = _latest_audit_markers(args.dataset)
    if args.quality_report:
        qpath = args.quality_report
        source_q = "custom"
    elif run_tag:
        qpath = _resolve_quality_report(args.dataset, None, run_tag)
        source_q = "run-tag"
    elif marker_q:
        qpath = marker_q
        source_q = "latest-audit-marker"
    else:
        run_tag = _latest_run_tag(args.dataset)
        if run_tag:
            print(f"[AB] auto run tag: {run_tag}")
            qpath = _resolve_quality_report(args.dataset, None, run_tag)
            source_q = "auto-run-tag"
        else:
            qpath = _resolve_quality_report(args.dataset, None, "")
            source_q = "legacy-default"

    print(f"[AB] quality source: {source_q}")
    print(f"[AB] quality report: {qpath}")
    if not os.path.exists(qpath):
        raise FileNotFoundError(f"quality_report 不存在: {qpath}")

    qdf = pd.read_csv(qpath)
    need = {
        "video_name", "npy_name", "dataset", "split", "grade",
        "valid_frame_ratio", "critical_joint_visible_ratio",
        "bone_len_cv", "impossible_angle_rate", "jerk_p95_norm",
    }
    miss = [c for c in need if c not in qdf.columns]
    if miss:
        raise ValueError(f"quality_report 缺少列: {miss}")

    qdf = _filter_scope(qdf, dataset=args.dataset, action=args.action, split=args.split)
    qdf = qdf[qdf["grade"].isin(["A", "B"])].copy()
    if len(qdf) == 0:
        print("[ERROR] 筛选后没有 A/B 样本。")
        return

    qdf = add_risk_score(qdf)
    hard_a = _pick_hard_cases(qdf, grade="A", n=max(0, int(args.n_a)))
    hard_b = _pick_hard_cases(qdf, grade="B", n=max(0, int(args.n_b)))
    review_df = pd.concat([hard_a, hard_b], axis=0, ignore_index=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = args.out_dir.strip() or os.path.join(
        os.path.dirname(__file__), "vis_output_gpu", f"ab_quality_{ts}"
    )
    os.makedirs(out_root, exist_ok=True)

    qdf.sort_values("ab_risk_score", ascending=False).to_csv(
        os.path.join(out_root, "ab_all_with_risk.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    review_df.to_csv(
        os.path.join(out_root, "ab_hard_review_list.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    print("=" * 60)
    print(f"A/B 总样本: {len(qdf)}")
    print(_risk_stats(qdf, "A"))
    print(_risk_stats(qdf, "B"))
    print("-" * 60)
    print(f"已选 A 抽检: {len(hard_a)}")
    print(f"已选 B 抽检: {len(hard_b)}")
    print("清单输出:", os.path.join(out_root, "ab_hard_review_list.csv"))

    if args.render:
        # 按需导入，避免仅做统计时依赖 cv2
        from visualize_gpu_results import render_one
        if args.extract_report:
            rpath = args.extract_report
            source_e = "custom"
        elif run_tag:
            rpath = _resolve_extract_report(args.dataset, None, run_tag)
            source_e = "run-tag"
        elif marker_e:
            rpath = marker_e
            source_e = "latest-audit-marker"
        else:
            rpath = _resolve_extract_report(args.dataset, None, "")
            source_e = "legacy-default"
        print(f"[AB] extract source: {source_e}")
        print(f"[AB] extract report: {rpath}")
        if not os.path.exists(rpath):
            raise FileNotFoundError(f"extract_report 不存在: {rpath}")
        rdf = pd.read_csv(rpath)
        rdf = rdf[rdf["status"].isin(["ok", "skipped_exists"])].copy()
        rdf = _filter_scope(rdf, dataset=args.dataset, action=args.action, split=args.split)
        join_cols = ["video_name", "npy_name", "dataset", "split"]
        mdf = review_df.merge(rdf[join_cols], on=join_cols, how="inner")

        out_vid = os.path.join(out_root, "overlay")
        os.makedirs(out_vid, exist_ok=True)
        out_vid_a = os.path.join(out_vid, "A")
        out_vid_b = os.path.join(out_vid, "B")
        os.makedirs(out_vid_a, exist_ok=True)
        os.makedirs(out_vid_b, exist_ok=True)
        logs = []
        for _, row in mdf.iterrows():
            grade = str(row.get("grade", "")).strip().upper()
            out_sub = out_vid_a if grade == "A" else out_vid_b if grade == "B" else out_vid
            out_path = render_one(row, out_dir=out_sub, conf_thr=float(args.conf_thr))
            item = row.to_dict()
            item["overlay_path"] = out_path or ""
            item["render_ok"] = bool(out_path)
            logs.append(item)
        pd.DataFrame(logs).to_csv(
            os.path.join(out_root, "ab_render_log.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        okn = int(sum(1 for x in logs if x.get("render_ok")))
        print(f"视频渲染: {okn}/{len(logs)}")
        print("视频目录:", out_vid)

    print("=" * 60)


if __name__ == "__main__":
    main()
