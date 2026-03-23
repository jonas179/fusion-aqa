#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 quality_report 导出“去 D 档”骨架子集。

支持两种来源：
1) 审计报告列: skel_path/conf_path/mask_path（通常是绝对路径）
2) 导出包列: export_skel/export_conf/export_mask（相对 quality_report 目录）

默认保留 A/B/C，剔除 D。

示例：
python skeleton_pipeline/tools/export_c6_nod_dataset.py \
  --quality-report /mnt/disk1/ljp/数据/skeleton_gpu/runs/C6_full/FitnessAQA/quality_report_v2.csv \
  --output-root /mnt/disk1/ljp/数据/skeleton_gpu/exports/C6_noD_20260322 \
  --keep-grades A,B,C \
  --link-mode symlink
"""

import argparse
import csv
import os
import shutil
from typing import Dict, List, Optional, Tuple


def _norm_split(sp: str) -> str:
    s = (sp or "").strip().lower()
    if s == "val":
        return "valid"
    return s


def _safe_relpath(path_str: str) -> str:
    p = (path_str or "").replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p


def _stem_from_npy(npy_name: str) -> str:
    n = os.path.basename((npy_name or "").strip())
    if n.lower().endswith(".npy"):
        return n[:-4]
    return n


def _resolve_from_export_cols(row: Dict[str, str], report_dir: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    sk = _safe_relpath(row.get("export_skel", ""))
    cf = _safe_relpath(row.get("export_conf", ""))
    mk = _safe_relpath(row.get("export_mask", ""))
    if not sk:
        return None, None, None
    skel = os.path.abspath(os.path.join(report_dir, sk))
    conf = os.path.abspath(os.path.join(report_dir, cf)) if cf else None
    mask = os.path.abspath(os.path.join(report_dir, mk)) if mk else None
    return skel, conf, mask


def _resolve_from_abs_cols(row: Dict[str, str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    sk = (row.get("skel_path", "") or "").strip()
    cf = (row.get("conf_path", "") or "").strip()
    mk = (row.get("mask_path", "") or "").strip()
    if not sk:
        return None, None, None
    # 容忍 Windows 反斜杠，但不做盘符映射
    sk = sk.replace("\\", os.sep)
    cf = cf.replace("\\", os.sep) if cf else ""
    mk = mk.replace("\\", os.sep) if mk else ""
    return sk, (cf or None), (mk or None)


def _resolve_from_source_root(
    row: Dict[str, str],
    source_root: str,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    dataset = (row.get("dataset", "") or "").strip()
    split = _norm_split(row.get("split", "train"))
    npy_name = os.path.basename((row.get("npy_name", "") or "").strip())
    if not npy_name:
        return None, None, None
    stem = _stem_from_npy(npy_name)

    if dataset.startswith("FitnessAQA_"):
        action = dataset.split("_", 1)[1]
        skel = os.path.join(source_root, "FitnessAQA", action, split, f"{stem}.npy")
        conf = os.path.join(source_root, "FitnessAQA", action, split, f"{stem}_conf.npy")
        mask = os.path.join(source_root, "FitnessAQA", action, split, f"{stem}_mask.npy")
    elif dataset == "LLSP":
        skel = os.path.join(source_root, "LLSP", split, f"{stem}.npy")
        conf = os.path.join(source_root, "LLSP", split, f"{stem}_conf.npy")
        mask = os.path.join(source_root, "LLSP", split, f"{stem}_mask.npy")
    else:
        return None, None, None

    return skel, conf, mask


def _ensure_parent(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _remove_if_exists(path: str) -> None:
    if os.path.lexists(path):
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


def _transfer_file(src: str, dst: str, mode: str, overwrite: bool) -> None:
    _ensure_parent(dst)
    if os.path.lexists(dst):
        if overwrite:
            _remove_if_exists(dst)
        else:
            return

    if mode == "symlink":
        os.symlink(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"unknown transfer mode: {mode}")


def _existing_or_none(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return path if os.path.exists(path) else None


def _resolve_source_paths(
    row: Dict[str, str],
    report_dir: str,
    source_root: str,
) -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    # 1) export_* 相对路径（优先，便于离线包）
    sk, cf, mk = _resolve_from_export_cols(row, report_dir)
    sk = _existing_or_none(sk)
    cf = _existing_or_none(cf)
    mk = _existing_or_none(mk)
    if sk:
        return sk, cf, mk, "export_cols"

    # 2) 绝对路径
    sk, cf, mk = _resolve_from_abs_cols(row)
    sk = _existing_or_none(sk)
    cf = _existing_or_none(cf)
    mk = _existing_or_none(mk)
    if sk:
        return sk, cf, mk, "abs_cols"

    # 3) source_root 推断
    if source_root:
        sk, cf, mk = _resolve_from_source_root(row, source_root)
        sk = _existing_or_none(sk)
        cf = _existing_or_none(cf)
        mk = _existing_or_none(mk)
        if sk:
            return sk, cf, mk, "source_root"

    return None, None, None, "unresolved"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出去 D 档骨架子集")
    parser.add_argument("--quality-report", required=True, help="quality_report*.csv 路径")
    parser.add_argument("--output-root", required=True, help="导出根目录")
    parser.add_argument("--keep-grades", default="A,B,C", help="保留等级，逗号分隔，默认 A,B,C")
    parser.add_argument("--dataset", default="", help="可选：仅导出指定 dataset（逗号分隔）")
    parser.add_argument("--split", default="", help="可选：仅导出指定 split（逗号分隔）")
    parser.add_argument("--source-root", default="", help="找不到源文件时的推断根目录，例如 /mnt/disk1/ljp/数据/skeleton_gpu/runs/C6_full")
    parser.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    parser.add_argument("--overwrite", action="store_true", help="目标文件存在时覆盖")
    parser.add_argument("--fail-on-missing", action="store_true", help="存在无法解析/缺失文件时退出非零")
    parser.add_argument("--dry-run", action="store_true", help="仅统计，不落盘")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    quality_report = os.path.abspath(args.quality_report)
    output_root = os.path.abspath(args.output_root)
    report_dir = os.path.dirname(quality_report)

    if not os.path.exists(quality_report):
        raise FileNotFoundError(f"quality_report 不存在: {quality_report}")

    keep_grades = {g.strip().upper() for g in args.keep_grades.split(",") if g.strip()}
    keep_datasets = {d.strip() for d in args.dataset.split(",") if d.strip()}
    keep_splits = {_norm_split(s) for s in args.split.split(",") if s.strip()}

    npy_dir = os.path.join(output_root, "npy")
    conf_dir = os.path.join(output_root, "conf")
    mask_dir = os.path.join(output_root, "mask")
    out_manifest = os.path.join(output_root, "quality_report_keep_noD_export.csv")
    out_missing = os.path.join(output_root, "missing_or_skipped.csv")

    rows_out: List[Dict[str, str]] = []
    rows_missing: List[Dict[str, str]] = []

    total = 0
    kept = 0
    unresolved = 0
    transferred = 0

    with open(quality_report, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])

        extra_cols = ["export_skel", "export_conf", "export_mask", "source_resolve_mode"]
        for c in extra_cols:
            if c not in fieldnames:
                fieldnames.append(c)

        for row in reader:
            total += 1
            grade = (row.get("grade", "") or "").strip().upper()
            dataset = (row.get("dataset", "") or "").strip()
            split = _norm_split(row.get("split", ""))

            if grade not in keep_grades:
                continue
            if keep_datasets and dataset not in keep_datasets:
                continue
            if keep_splits and split not in keep_splits:
                continue

            skel_src, conf_src, mask_src, mode = _resolve_source_paths(
                row=row,
                report_dir=report_dir,
                source_root=(args.source_root or "").strip(),
            )

            if not skel_src:
                unresolved += 1
                miss = dict(row)
                miss["reason"] = "source_not_found"
                miss["source_resolve_mode"] = mode
                rows_missing.append(miss)
                continue

            stem = _stem_from_npy(row.get("npy_name", ""))
            if not stem:
                unresolved += 1
                miss = dict(row)
                miss["reason"] = "invalid_npy_name"
                miss["source_resolve_mode"] = mode
                rows_missing.append(miss)
                continue

            skel_dst = os.path.join(npy_dir, f"{stem}.npy")
            conf_dst = os.path.join(conf_dir, f"{stem}_conf.npy")
            mask_dst = os.path.join(mask_dir, f"{stem}_mask.npy")

            if not args.dry_run:
                _transfer_file(skel_src, skel_dst, args.link_mode, args.overwrite)
                transferred += 1
                if conf_src:
                    _transfer_file(conf_src, conf_dst, args.link_mode, args.overwrite)
                if mask_src:
                    _transfer_file(mask_src, mask_dst, args.link_mode, args.overwrite)

            out_row = dict(row)
            out_row["export_skel"] = _safe_relpath(os.path.relpath(skel_dst, output_root))
            out_row["export_conf"] = _safe_relpath(os.path.relpath(conf_dst, output_root)) if conf_src else ""
            out_row["export_mask"] = _safe_relpath(os.path.relpath(mask_dst, output_root)) if mask_src else ""
            out_row["source_resolve_mode"] = mode
            rows_out.append(out_row)
            kept += 1

    if not args.dry_run:
        os.makedirs(output_root, exist_ok=True)
        with open(out_manifest, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows_out)

        if rows_missing:
            miss_fields = sorted({k for r in rows_missing for k in r.keys()})
            with open(out_missing, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=miss_fields)
                writer.writeheader()
                writer.writerows(rows_missing)

    print("=" * 64)
    print(f"quality_report : {quality_report}")
    print(f"output_root    : {output_root}")
    print(f"keep_grades    : {sorted(keep_grades)}")
    if keep_datasets:
        print(f"dataset_filter : {sorted(keep_datasets)}")
    if keep_splits:
        print(f"split_filter   : {sorted(keep_splits)}")
    print("-" * 64)
    print(f"total_rows     : {total}")
    print(f"kept_rows      : {kept}")
    print(f"unresolved     : {unresolved}")
    print(f"transferred    : {transferred}")
    if not args.dry_run:
        print(f"manifest       : {out_manifest}")
        if rows_missing:
            print(f"missing_csv    : {out_missing}")
    print("=" * 64)

    if args.fail_on_missing and unresolved > 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
