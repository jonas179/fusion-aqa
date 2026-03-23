"""
phase5_validate.py
Phase 5: 数据集完整性校验
对生成的骨架 .npy 文件和标注 CSV 进行多项自动检查。

用法:
    python phase5_validate.py --dataset llsp
    python phase5_validate.py --dataset fitness_aqa
    python phase5_validate.py --dataset all
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
import config as cfg


def validate_npy_dir(data_dir: str, annotation_csv: str,
                     label_col_prefix: str = "L",
                     dataset_label: str = "") -> list:
    """
    对一个 split 目录下的所有 .npy 文件做完整性校验。
    返回错误列表（空列表表示全部通过）。
    """
    errors = []

    if not os.path.exists(annotation_csv):
        errors.append(f"[MISSING ANNOTATION] {annotation_csv}")
        return errors

    df = pd.read_csv(annotation_csv, index_col=0)
    tag = f"[{dataset_label}]" if dataset_label else ""

    for _, row in tqdm(df.iterrows(), total=len(df),
                       desc=f"验证 {dataset_label}", ncols=80):
        npy_name = row["name"]
        npy_path = os.path.join(data_dir, npy_name)

        # 1. 文件存在性
        if not os.path.exists(npy_path):
            errors.append(f"{tag}[MISSING FILE] {npy_path}")
            continue

        try:
            data = np.load(npy_path)
        except Exception as e:
            errors.append(f"{tag}[LOAD ERROR] {npy_name}: {e}")
            continue

        # 2. Shape 检查 (T, 33, 3)
        if data.ndim != 3 or data.shape[1] != 33 or data.shape[2] != 3:
            errors.append(f"{tag}[WRONG SHAPE] {npy_name}: {data.shape}")
            continue

        T = data.shape[0]

        # 3. 最小帧数
        if T < 10:
            errors.append(f"{tag}[TOO SHORT] {npy_name}: {T} frames")

        # 4. 全零帧比例 > 10%
        zfr = (data.sum(axis=(1, 2)) == 0).mean()
        if zfr > 0.10:
            errors.append(
                f"{tag}[HIGH ZERO RATE] {npy_name}: {zfr:.1%} zero frames"
            )

        # 5. NaN / Inf 检查
        if not np.isfinite(data).all():
            errors.append(f"{tag}[NAN/INF] {npy_name}")

        # 6. 标注帧号合法性（针对 fine-grained 格式）
        label_cols = [c for c in df.columns if c.startswith(label_col_prefix)]
        for col in label_cols:
            val = row.get(col)
            if pd.notna(val) and str(val).strip() != "":
                try:
                    fidx = int(float(val))
                    if fidx >= T:
                        errors.append(
                            f"{tag}[LABEL OOB] {npy_name} {col}={fidx} >= T={T}"
                        )
                except (ValueError, TypeError):
                    pass

    return errors


def print_result(errors: list, label: str):
    print(f"\n{'='*55}")
    print(f"  校验结果: {label}")
    print(f"{'='*55}")
    if not errors:
        print("  ✓ 全部通过，无问题。")
    else:
        print(f"  发现 {len(errors)} 个问题：")
        for i, e in enumerate(errors[:50], 1):   # 最多显示 50 条
            print(f"  {i:3d}. {e}")
        if len(errors) > 50:
            print(f"  ... 共 {len(errors)} 条，仅显示前 50 条")


# ============================================================
# LLSP 校验
# ============================================================
def validate_llsp():
    all_errors = []
    for split in ["train", "valid", "test"]:
        data_dir = cfg.LLSP_SKEL_DIRS[split]
        anno_csv = os.path.join(
            cfg.LLSP_ANNO_OUT, "fine-grained", f"{split}.csv"
        )
        if not os.path.isdir(data_dir):
            print(f"[WARN] 骨架目录不存在，跳过: {data_dir}")
            continue
        errs = validate_npy_dir(
            data_dir, anno_csv,
            label_col_prefix="L",
            dataset_label=f"LLSP-{split}"
        )
        all_errors.extend(errs)

    print_result(all_errors, "LLSP")
    # 保存错误报告
    if all_errors:
        err_path = os.path.join(cfg.LLSP_OUT_ROOT, "validation_errors.txt")
        with open(err_path, "w", encoding="utf-8") as f:
            f.write("\n".join(all_errors))
        print(f"  错误已保存: {err_path}")


# ============================================================
# Fitness-AQA 校验
# ============================================================
def validate_fitness_aqa():
    all_errors = []

    # OHP / Squat
    for action in ["OHP", "Squat"]:
        for split in ["train", "valid", "test"]:
            data_dir = cfg.FAQA_SKEL_DIRS[action][split]
            anno_csv = os.path.join(
                cfg.FAQA_ANNO_OUT, action, f"{split}.csv"
            )
            if not os.path.isdir(data_dir):
                continue
            errs = validate_npy_dir(
                data_dir, anno_csv,
                label_col_prefix="error",   # Fitness-AQA 无帧号列，只做 shape 检查
                dataset_label=f"FAQA-{action}-{split}"
            )
            all_errors.extend(errs)

    # BarbellRow
    data_dir = cfg.FAQA_SKEL_DIRS["BarbellRow"]["train"]
    anno_csv = os.path.join(cfg.FAQA_ANNO_OUT, "BarbellRow", "train.csv")
    if os.path.isdir(data_dir):
        errs = validate_npy_dir(
            data_dir, anno_csv,
            label_col_prefix="error",
            dataset_label="FAQA-BarbellRow-train"
        )
        all_errors.extend(errs)

    print_result(all_errors, "Fitness-AQA")
    if all_errors:
        err_path = os.path.join(cfg.FAQA_OUT_ROOT, "validation_errors.txt")
        with open(err_path, "w", encoding="utf-8") as f:
            f.write("\n".join(all_errors))
        print(f"  错误已保存: {err_path}")


# ============================================================
# 入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 5: 数据集完整性校验")
    parser.add_argument("--dataset", choices=["llsp", "fitness_aqa", "all"],
                        default="all")
    args = parser.parse_args()

    if args.dataset in ("llsp", "all"):
        validate_llsp()
    if args.dataset in ("fitness_aqa", "all"):
        validate_fitness_aqa()

    print("\n[Phase 5] 校验完成。")





