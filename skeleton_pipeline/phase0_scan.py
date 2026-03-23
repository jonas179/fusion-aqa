"""
phase0_scan.py
对 LLSP 和 Fitness-AQA 的所有视频进行预扫描，生成质量报告。
两个数据集完全独立处理，报告分别保存。

用法:
    python phase0_scan.py --dataset llsp
    python phase0_scan.py --dataset fitness_aqa
    python phase0_scan.py --dataset all
"""
import os
import sys
import argparse
import json
from multiprocessing import Pool
from functools import partial

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
import config as cfg
from utils.skeleton import scan_video, check_video_basic


# ============================================================
# 工具函数
# ============================================================
def _scan_one(video_path: str, dataset: str, split: str) -> dict:
    """扫描单个视频，返回报告行。"""
    try:
        result = scan_video(
            video_path,
            sample_every=cfg.SCAN_SAMPLE_EVERY,
            grade_a_dr=cfg.GRADE_A_DETECT_RATE,
            grade_a_conf=cfg.GRADE_A_CONF,
            grade_b_dr=cfg.GRADE_B_DETECT_RATE,
            grade_b_conf=cfg.GRADE_B_CONF,
        )
        stem = os.path.splitext(os.path.basename(video_path))[0]
        result["video_name"] = os.path.basename(video_path)
        result["npy_name"]   = stem + ".npy"
        result["dataset"]    = dataset
        result["split"]      = split
        result["status"]     = "scanned"
        return result
    except Exception as e:
        return {
            "video_path": video_path,
            "video_name": os.path.basename(video_path),
            "npy_name":   os.path.splitext(os.path.basename(video_path))[0] + ".npy",
            "dataset":    dataset,
            "split":      split,
            "grade":      "C",
            "status":     "error",
            "skip_reason": str(e),
        }


def collect_video_list(video_dirs: dict, dataset_name: str) -> list:
    """收集视频路径列表，格式: (path, dataset, split)"""
    items = []
    for split, vdir in video_dirs.items():
        if not os.path.isdir(vdir):
            print(f"[WARN] 目录不存在，跳过: {vdir}")
            continue
        for fname in os.listdir(vdir):
            if fname.lower().endswith(".mp4"):
                items.append((os.path.join(vdir, fname), dataset_name, split))
    return items


def run_scan(items: list, num_workers: int = cfg.NUM_WORKERS) -> pd.DataFrame:
    """并行扫描所有视频，返回报告 DataFrame。"""
    print(f"  共 {len(items)} 个视频，使用 {num_workers} 个进程...")
    results = []
    # 注意：mediapipe 在子进程中有时不稳定，改为单进程顺序扫描更安全
    for path, ds, sp in tqdm(items, ncols=80):
        results.append(_scan_one(path, ds, sp))
    return pd.DataFrame(results)


def print_summary(df: pd.DataFrame, label: str):
    print(f"\n{'='*50}")
    print(f"  {label} 扫描结果")
    print(f"{'='*50}")
    total = len(df)
    for g in ["A", "B", "C"]:
        n = (df["grade"] == g).sum()
        print(f"  {g} 级: {n:4d} / {total}  ({n/total*100:.1f}%)")
    print(f"  错误: {(df['status']=='error').sum()}")
    print()


# ============================================================
# LLSP 扫描
# ============================================================
def scan_llsp():
    print("\n[LLSP] 开始预扫描...")
    items = collect_video_list(cfg.LLSP_VIDEO_DIRS, "LLSP")
    df = run_scan(items)
    os.makedirs(os.path.dirname(cfg.LLSP_REPORT), exist_ok=True)
    df.to_csv(cfg.LLSP_REPORT, index=False, encoding="utf-8-sig")
    print_summary(df, "LLSP")
    print(f"  报告已保存: {cfg.LLSP_REPORT}")


# ============================================================
# Fitness-AQA 扫描
# ============================================================
def collect_faqa_videos() -> list:
    """
    收集 Fitness-AQA 的视频列表。
    OHP / Squat 使用官方 train_keys.json / val_keys.json / test_keys.json 划分。
    BarbellRow 目前无官方 split，全部归入 train。
    """
    items = []

    for action, video_dir, splits_dir in [
        ("OHP",   cfg.FAQA_OHP_VIDEO_DIR,  cfg.FAQA_OHP_SPLITS_DIR),
        ("Squat", cfg.FAQA_SQ_VIDEO_DIR,   cfg.FAQA_SQ_SPLITS_DIR),
    ]:
        if not os.path.isdir(video_dir):
            print(f"[WARN] 目录不存在，跳过: {video_dir}")
            continue

        # 读取官方 split keys
        split_map = {}  # video_stem -> split
        for split_name, fname in [("train", "train_keys.json"),
                                   ("valid", "val_keys.json"),
                                   ("test",  "test_keys.json")]:
            fpath = os.path.join(splits_dir, fname)
            if os.path.exists(fpath):
                with open(fpath, "r") as f:
                    keys = json.load(f)
                for k in keys:
                    split_map[str(k)] = split_name

        for fname in os.listdir(video_dir):
            if not fname.lower().endswith(".mp4"):
                continue
            stem  = os.path.splitext(fname)[0]
            split = split_map.get(stem, "train")  # 未在 split 文件中的默认归 train
            items.append((
                os.path.join(video_dir, fname),
                f"FitnessAQA_{action}",
                split,
            ))

    return items


def scan_fitness_aqa():
    print("\n[Fitness-AQA] 开始预扫描...")
    items = collect_faqa_videos()
    df = run_scan(items)
    os.makedirs(os.path.dirname(cfg.FAQA_REPORT), exist_ok=True)
    df.to_csv(cfg.FAQA_REPORT, index=False, encoding="utf-8-sig")
    print_summary(df, "Fitness-AQA")
    print(f"  报告已保存: {cfg.FAQA_REPORT}")


# ============================================================
# 入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 0: 视频质量预扫描")
    parser.add_argument("--dataset", choices=["llsp", "fitness_aqa", "all"],
                        default="all", help="要扫描的数据集")
    args = parser.parse_args()

    if args.dataset in ("llsp", "all"):
        scan_llsp()
    if args.dataset in ("fitness_aqa", "all"):
        scan_fitness_aqa()

    print("[Phase 0] 完成。请查看质量报告后再执行 phase1_extract.py")





