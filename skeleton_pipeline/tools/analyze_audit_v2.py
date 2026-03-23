# -*- coding: utf-8 -*-
"""
analyze_audit_v2.py
快速汇总 V2 审计结果，定位 D 级主因。

用法:
    python tools/analyze_audit_v2.py --dataset fitness_aqa
    python tools/analyze_audit_v2.py --dataset llsp
    python tools/analyze_audit_v2.py --quality-report D:\\xxx\\quality_report_v2.csv
"""
import argparse
import os
import sys
from collections import Counter
from typing import List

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


def _latest_quality_report_marker(dataset: str) -> str:
    root = cfg_gpu.DATA_ROOT_GPU
    p = os.path.join(root, f"_latest_quality_report_{dataset}.txt")
    qpath = _read_text(p)
    if qpath and os.path.exists(qpath):
        return qpath
    return ""


def _quality_report_from_run_tag(dataset: str, run_tag: str) -> str:
    root = os.path.join(cfg_gpu.DATA_ROOT_GPU, "runs", run_tag)
    if dataset == "llsp":
        return os.path.join(root, "LLSP", "quality_report_v2.csv")
    return os.path.join(root, "FitnessAQA", "quality_report_v2.csv")


def _resolve_latest_run_tag(dataset: str) -> str:
    runs_root = os.path.join(cfg_gpu.DATA_ROOT_GPU, "runs")
    marker_candidates = [
        os.path.join(runs_root, f"_latest_run_tag_{dataset}.txt"),
        os.path.join(runs_root, "_latest_run_tag.txt"),
    ]
    for p in marker_candidates:
        tag = _sanitize_run_tag(_read_text(p))
        if tag and os.path.exists(_quality_report_from_run_tag(dataset, tag)):
            return tag
    return ""


def _reason_family(token: str) -> str:
    t = str(token).strip()
    if not t:
        return ""
    if t.startswith("unjudgeable_all_error_types:"):
        return "unjudgeable_all_error_types"
    if t.startswith("unjudgeable_"):
        return t.split(":")[0].strip()
    if ":" in t and "=" not in t:
        return t.split(":")[0].strip()
    if "=" in t:
        return t.split("=")[0].strip()
    return t


def _collect_reason_families(drop_reason: str) -> List[str]:
    s = str(drop_reason or "").strip()
    if not s:
        return []
    parts = [x.strip() for x in s.split(";") if x.strip()]
    return [_reason_family(x) for x in parts if _reason_family(x)]


def _pct(n: int, d: int) -> str:
    if d <= 0:
        return "0.0%"
    return f"{(n / d * 100):.1f}%"


def summarize(df: pd.DataFrame, topn: int):
    total = len(df)
    print("=" * 60)
    print(f"样本总数: {total}")
    print("-" * 60)

    grades = ["A", "B", "C", "D"]
    vc = df["grade"].value_counts()
    for g in grades:
        n = int(vc.get(g, 0))
        print(f"{g}: {n:5d} ({_pct(n, total)})")

    print("-" * 60)
    print("按 dataset 分级:")
    print(df.groupby("dataset")["grade"].value_counts().unstack(fill_value=0))

    ddf = df[df["grade"] == "D"].copy()
    if len(ddf) == 0:
        print("-" * 60)
        print("没有 D 样本。")
        print("=" * 60)
        return

    print("-" * 60)
    print(f"D 样本: {len(ddf)} ({_pct(len(ddf), total)})")

    fam_counter = Counter()
    for r in ddf["drop_reason"].fillna(""):
        for fam in _collect_reason_families(r):
            fam_counter[fam] += 1

    print("-" * 60)
    print(f"D 主因 Top {topn}（全量）:")
    for fam, cnt in fam_counter.most_common(topn):
        print(f"{fam:35s} {cnt:6d} ({_pct(cnt, len(ddf))})")

    print("-" * 60)
    print("D 主因（按 dataset）:")
    for ds, sub in ddf.groupby("dataset"):
        ds_counter = Counter()
        for r in sub["drop_reason"].fillna(""):
            for fam in _collect_reason_families(r):
                ds_counter[fam] += 1
        print(f"\n[{ds}] D={len(sub)}")
        for fam, cnt in ds_counter.most_common(topn):
            print(f"  {fam:33s} {cnt:6d} ({_pct(cnt, len(sub))})")

    metric_cols = [
        "valid_frame_ratio",
        "critical_joint_visible_ratio",
        "id_switch_count",
        "bone_len_cv",
        "impossible_angle_rate",
        "jerk_p95_norm",
    ]
    print("-" * 60)
    print("D 指标统计（mean / p50 / p90）:")
    for c in metric_cols:
        if c not in ddf.columns:
            continue
        s = ddf[c].dropna()
        if len(s) == 0:
            continue
        print(
            f"{c:30s} "
            f"{float(s.mean()):8.4f} / {float(s.quantile(0.5)):8.4f} / {float(s.quantile(0.9)):8.4f}"
        )

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="汇总 V2 审计结果")
    parser.add_argument("--dataset", choices=["llsp", "fitness_aqa"], default="fitness_aqa")
    parser.add_argument("--run-tag", type=str, default="", help="运行标签；为空则默认读取最近一次运行")
    parser.add_argument("--quality-report", type=str, default=None)
    parser.add_argument("--topn", type=int, default=12)
    args = parser.parse_args()

    if args.quality_report:
        qpath = args.quality_report
        source = "custom"
    else:
        marker_qpath = _latest_quality_report_marker(args.dataset)
        if marker_qpath:
            qpath = marker_qpath
            source = "latest-audit-marker"
        else:
            tag = _sanitize_run_tag(args.run_tag)
            if not tag:
                tag = _resolve_latest_run_tag(args.dataset)
            if tag:
                qpath = _quality_report_from_run_tag(args.dataset, tag)
                print(f"[Analyze] auto run tag: {tag}")
                source = "auto-run-tag"
            else:
                qpath = (
                    cfg_gpu.LLSP_QUALITY_REPORT_V2_GPU
                    if args.dataset == "llsp"
                    else cfg_gpu.FAQA_QUALITY_REPORT_V2_GPU
                )
                source = "legacy-default"

    print(f"[Analyze] source: {source}")
    print(f"[Analyze] quality report: {qpath}")

    if not os.path.exists(qpath):
        raise FileNotFoundError(f"quality_report 不存在: {qpath}")

    df = pd.read_csv(qpath)
    need_cols = {"grade", "dataset", "drop_reason"}
    miss = [c for c in need_cols if c not in df.columns]
    if miss:
        raise ValueError(f"quality_report 缺少列: {miss}")

    summarize(df, topn=max(1, int(args.topn)))


if __name__ == "__main__":
    main()
