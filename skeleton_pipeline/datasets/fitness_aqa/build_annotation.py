"""
datasets/fitness_aqa/build_annotation.py
为 Fitness-AQA (OHP / Squat) 生成骨架标注文件。

输出两类文件：
1. 过滤后的标注 JSON（与原始格式完全一致，只保留有效样本）
   annotation/OHP/error_elbows.json
   annotation/OHP/error_knees.json
   annotation/Squat/error_knees_forward.json
   annotation/Squat/error_knees_inward.json

2. 按 split 划分的 CSV（供训练框架快速读取）
   annotation/OHP/{train,valid,test}.csv
   annotation/Squat/{train,valid,test}.csv

过滤逻辑：
  1. 质量报告 A/B 级
  2. 骨架 .npy 文件实际存在（双重过滤）

标注字段（保留原始 Fitness-AQA 格式，秒级时间区间）：
  OHP  CSV: action, name, has_error, error_elbows, error_knees
  Squat CSV: action, name, has_error, error_knees_forward, error_knees_inward

用法:
    python datasets/fitness_aqa/build_annotation.py
    python datasets/fitness_aqa/build_annotation.py --action ohp
    python datasets/fitness_aqa/build_annotation.py --action squat
"""
import os
import sys
import json
import argparse

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config as cfg


# ============================================================
# 工具函数
# ============================================================
def load_json(path: str) -> dict:
    """读取 JSON 文件，不存在则返回空字典。"""
    if not os.path.exists(path):
        print(f"[WARN] 标注文件不存在: {path}")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split_keys(splits_dir: str) -> dict:
    """读取官方 split JSON，返回 {stem: split} 映射。"""
    split_map = {}
    for split_name, fname in [
        ("train", "train_keys.json"),
        ("valid", "val_keys.json"),
        ("test",  "test_keys.json"),
    ]:
        fpath = os.path.join(splits_dir, fname)
        if os.path.exists(fpath):
            with open(fpath, encoding="utf-8") as f:
                for k in json.load(f):
                    split_map[str(k)] = split_name
    return split_map


def build_valid_stems(report_path: str, dataset_name: str,
                      skel_dirs: dict) -> dict:
    """
    一次性读取质量报告，返回所有 split 的有效 stem 集合。
    valid_stems[split] = set of stems
    双重过滤：A/B 级 且 骨架文件实际存在。
    """
    valid = {"train": set(), "valid": set(), "test": set()}
    if not os.path.exists(report_path):
        print(f"[WARN] 质量报告不存在: {report_path}，跳过过滤")
        return valid
    rep = pd.read_csv(report_path)
    subset = rep[
        (rep["dataset"] == dataset_name) &
        (rep["grade"].isin(["A", "B"]))
    ]
    for _, row in subset.iterrows():
        split    = str(row.get("split", "train"))
        npy_name = str(row["npy_name"])
        stem     = npy_name.replace(".npy", "")
        skel_dir = skel_dirs.get(split, "")
        if skel_dir and os.path.exists(os.path.join(skel_dir, npy_name)):
            valid.setdefault(split, set()).add(stem)
    return valid


def save_json(data: dict, path: str):
    """保存 JSON 文件。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ============================================================
# OHP 标注生成
# ============================================================
def build_ohp_annotation():
    print("\n[OHP] 生成标注...")
    labels_dir = cfg.FAQA_OHP_LABELS_DIR
    splits_dir = cfg.FAQA_OHP_SPLITS_DIR

    # 读取原始标注
    err_elbows = load_json(os.path.join(labels_dir, "error_elbows.json"))
    err_knees  = load_json(os.path.join(labels_dir, "error_knees.json"))

    # 读取 split 映射
    split_map = load_split_keys(splits_dir)

    # 构建有效 stem 集合（一次性，全部 split）
    valid_stems = build_valid_stems(
        cfg.FAQA_REPORT, "FitnessAQA_OHP", cfg.FAQA_SKEL_DIRS["OHP"]
    )
    all_valid = valid_stems["train"] | valid_stems["valid"] | valid_stems["test"]

    total_orig  = len(err_elbows)
    total_valid = len(all_valid)
    print(f"  [OHP] 原始样本: {total_orig}，有效样本: {total_valid}"
          f"，丢弃: {total_orig - total_valid}")

    # ---- 1. 输出过滤后的标注 JSON（保留原始格式）----
    out_root = os.path.join(cfg.FAQA_ANNO_OUT, "OHP")
    filtered_elbows = {k: v for k, v in err_elbows.items() if k in all_valid}
    filtered_knees  = {k: v for k, v in err_knees.items()  if k in all_valid}
    save_json(filtered_elbows, os.path.join(out_root, "error_elbows.json"))
    save_json(filtered_knees,  os.path.join(out_root, "error_knees.json"))
    print(f"  [OHP] 过滤后标注 JSON 已保存: {out_root}/error_elbows.json")
    print(f"  [OHP] 过滤后标注 JSON 已保存: {out_root}/error_knees.json")

    # ---- 2. 按 split 生成 CSV ----
    rows_by_split = {"train": [], "valid": [], "test": []}
    skipped = 0
    # 遍历所有在原始标注中出现的 stem（以 error_elbows 为主键）
    all_stems = set(err_elbows.keys()) | set(err_knees.keys())
    for stem in sorted(all_stems):
        split = split_map.get(stem, "train")
        if stem not in valid_stems.get(split, set()):
            skipped += 1
            continue
        e_el = err_elbows.get(stem, [])
        e_kn = err_knees.get(stem, [])
        rows_by_split[split].append({
            "action":       "ohp",
            "name":         stem + ".npy",
            "has_error":    int(len(e_el) > 0 or len(e_kn) > 0),
            "error_elbows": json.dumps(e_el),
            "error_knees":  json.dumps(e_kn),
        })

    os.makedirs(out_root, exist_ok=True)
    for split, rows in rows_by_split.items():
        df = pd.DataFrame(rows)
        out_path = os.path.join(out_root, f"{split}.csv")
        df.to_csv(out_path, index=True, encoding="utf-8-sig")
        print(f"  [OHP][{split}] 保留 {len(df)} 个样本 -> {out_path}")
    print(f"  [OHP] 共跳过 {skipped} 个样本（C级或骨架缺失）")


# ============================================================
# Squat 标注生成
# ============================================================
def build_squat_annotation():
    print("\n[Squat] 生成标注...")
    labels_dir = cfg.FAQA_SQ_LABELS_DIR
    splits_dir = cfg.FAQA_SQ_SPLITS_DIR

    # 读取原始标注
    err_kf = load_json(os.path.join(labels_dir, "error_knees_forward.json"))
    err_ki = load_json(os.path.join(labels_dir, "error_knees_inward.json"))

    # 读取 split 映射
    split_map = load_split_keys(splits_dir)

    # 构建有效 stem 集合
    valid_stems = build_valid_stems(
        cfg.FAQA_REPORT, "FitnessAQA_Squat", cfg.FAQA_SKEL_DIRS["Squat"]
    )
    all_valid = valid_stems["train"] | valid_stems["valid"] | valid_stems["test"]

    total_orig  = len(err_kf)
    total_valid = len(all_valid)
    print(f"  [Squat] 原始样本: {total_orig}，有效样本: {total_valid}"
          f"，丢弃: {total_orig - total_valid}")

    # ---- 1. 输出过滤后的标注 JSON ----
    out_root = os.path.join(cfg.FAQA_ANNO_OUT, "Squat")
    filtered_kf = {k: v for k, v in err_kf.items() if k in all_valid}
    filtered_ki = {k: v for k, v in err_ki.items() if k in all_valid}
    save_json(filtered_kf, os.path.join(out_root, "error_knees_forward.json"))
    save_json(filtered_ki, os.path.join(out_root, "error_knees_inward.json"))
    print(f"  [Squat] 过滤后标注 JSON 已保存: {out_root}/error_knees_forward.json")
    print(f"  [Squat] 过滤后标注 JSON 已保存: {out_root}/error_knees_inward.json")

    # ---- 2. 按 split 生成 CSV ----
    rows_by_split = {"train": [], "valid": [], "test": []}
    skipped = 0
    all_stems = set(err_kf.keys()) | set(err_ki.keys())
    for stem in sorted(all_stems):
        split = split_map.get(stem, "train")
        if stem not in valid_stems.get(split, set()):
            skipped += 1
            continue
        e_kf = err_kf.get(stem, [])
        e_ki = err_ki.get(stem, [])
        rows_by_split[split].append({
            "action":               "squat",
            "name":                stem + ".npy",
            "has_error":           int(len(e_kf) > 0 or len(e_ki) > 0),
            "error_knees_forward": json.dumps(e_kf),
            "error_knees_inward":  json.dumps(e_ki),
        })

    os.makedirs(out_root, exist_ok=True)
    for split, rows in rows_by_split.items():
        df = pd.DataFrame(rows)
        out_path = os.path.join(out_root, f"{split}.csv")
        df.to_csv(out_path, index=True, encoding="utf-8-sig")
        print(f"  [Squat][{split}] 保留 {len(df)} 个样本 -> {out_path}")
    print(f"  [Squat] 共跳过 {skipped} 个样本（C级或骨架缺失）")


# ============================================================
# 入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fitness-AQA 标注生成")
    parser.add_argument("--action", choices=["ohp", "squat", "all"],
                        default="all")
    args = parser.parse_args()

    if args.action in ("ohp", "all"):
        build_ohp_annotation()
    if args.action in ("squat", "all"):
        build_squat_annotation()

    print("\n[Fitness-AQA] 标注生成完成。")
