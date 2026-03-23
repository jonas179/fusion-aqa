# -*- coding: utf-8 -*-
"""
compare_quality_reports.py
对比两份 quality_report_v2*.csv，快速判断：
1) 是否完全一致；
2) 分级分布是否变化；
3) 哪些样本发生了分级/原因变化。

示例：
python tools/compare_quality_reports.py ^
  --old-report "D:\\质量评估\\数据\\skeleton_gpu\\FitnessAQA\\quality_report_v2_C5_xxx.csv" ^
  --new-report "D:\\质量评估\\数据\\skeleton_gpu\\FitnessAQA\\quality_report_v2_C6_xxx.csv"
"""
import argparse
import hashlib
import os
from typing import List

import pandas as pd


KEY_COLS = ["dataset", "split", "video_name", "npy_name"]


def _md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: str, prefix: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    need = set(KEY_COLS + ["grade"])
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"{path} 缺少列: {miss}")

    keep = KEY_COLS + ["grade"]
    if "drop_reason" in df.columns:
        keep.append("drop_reason")
    for c in [
        "valid_frame_ratio",
        "critical_joint_visible_ratio",
        "bone_len_cv",
        "impossible_angle_rate",
        "jerk_p95_norm",
    ]:
        if c in df.columns:
            keep.append(c)

    df = df[keep].copy()
    df = df.drop_duplicates(subset=KEY_COLS, keep="last")
    ren = {"grade": f"grade_{prefix}", "drop_reason": f"drop_reason_{prefix}"}
    for c in keep:
        if c in KEY_COLS or c in ("grade", "drop_reason"):
            continue
        ren[c] = f"{c}_{prefix}"
    return df.rename(columns=ren)


def _grade_table(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].value_counts().reindex(["A", "B", "C", "D"], fill_value=0)


def _safe_str_eq(a: pd.Series, b: pd.Series) -> pd.Series:
    return a.fillna("").astype(str) == b.fillna("").astype(str)


def _metric_delta(merged: pd.DataFrame, metric: str) -> str:
    c_old = f"{metric}_old"
    c_new = f"{metric}_new"
    if c_old not in merged.columns or c_new not in merged.columns:
        return ""
    d = (merged[c_new] - merged[c_old]).dropna()
    if len(d) == 0:
        return ""
    return f"{metric}: meanΔ={float(d.mean()):.6f}, p50Δ={float(d.quantile(0.5)):.6f}, p90Δ={float(d.quantile(0.9)):.6f}"


def main():
    parser = argparse.ArgumentParser(description="对比两份 quality_report")
    parser.add_argument("--old-report", type=str, required=True)
    parser.add_argument("--new-report", type=str, required=True)
    parser.add_argument("--out-csv", type=str, default="")
    parser.add_argument("--topn", type=int, default=30)
    args = parser.parse_args()

    old_md5 = _md5_file(args.old_report)
    new_md5 = _md5_file(args.new_report)
    same_file_content = old_md5 == new_md5

    old_df = _load(args.old_report, "old")
    new_df = _load(args.new_report, "new")

    merged = old_df.merge(new_df, on=KEY_COLS, how="inner")
    only_old = len(old_df) - len(merged)
    only_new = len(new_df) - len(merged)

    if len(merged) == 0:
        print("[ERROR] 两份报告没有可对比交集样本。")
        return

    grade_change = merged["grade_old"] != merged["grade_new"]
    reason_change = pd.Series([False] * len(merged))
    if "drop_reason_old" in merged.columns and "drop_reason_new" in merged.columns:
        reason_change = ~_safe_str_eq(merged["drop_reason_old"], merged["drop_reason_new"])

    changed = merged[grade_change | reason_change].copy()

    print("=" * 68)
    print(f"old: {args.old_report}")
    print(f"new: {args.new_report}")
    print(f"old md5: {old_md5}")
    print(f"new md5: {new_md5}")
    print(f"文件内容是否完全一致: {'是' if same_file_content else '否'}")
    print("-" * 68)
    print(f"old 样本: {len(old_df)} | new 样本: {len(new_df)} | 交集: {len(merged)}")
    print(f"仅 old: {only_old} | 仅 new: {only_new}")
    print("-" * 68)
    print("old 分级:")
    print(_grade_table(old_df, "grade_old").to_string())
    print("-" * 68)
    print("new 分级:")
    print(_grade_table(new_df, "grade_new").to_string())
    print("-" * 68)
    print(f"grade 发生变化样本: {int(grade_change.sum())}")
    print(f"drop_reason 发生变化样本: {int(reason_change.sum())}")
    print(f"grade或reason任一变化: {len(changed)}")

    if len(changed) > 0:
        trans = (
            changed.groupby(["grade_old", "grade_new"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        print("-" * 68)
        print("变化样本分级转移:")
        print(trans.to_string(index=False))

    metric_lines: List[str] = []
    for m in [
        "valid_frame_ratio",
        "critical_joint_visible_ratio",
        "bone_len_cv",
        "impossible_angle_rate",
        "jerk_p95_norm",
    ]:
        line = _metric_delta(merged, m)
        if line:
            metric_lines.append(line)
    if metric_lines:
        print("-" * 68)
        print("指标变化统计（new-old）:")
        for line in metric_lines:
            print(line)

    out_csv = args.out_csv.strip()
    if not out_csv:
        out_csv = os.path.join(
            os.path.dirname(args.new_report),
            "quality_report_compare_changed.csv",
        )
    changed_head = changed.head(max(1, int(args.topn))).copy()
    changed_head.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("-" * 68)
    print(f"变化样本（Top{max(1, int(args.topn))}）已导出: {out_csv}")
    print("=" * 68)


if __name__ == "__main__":
    main()

