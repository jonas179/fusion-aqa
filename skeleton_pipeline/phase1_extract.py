"""
phase1_extract.py
Phase 1+2: 骨架提取 + 后处理（插值 + 平滑）
两个数据集分开处理，骨架文件分层保存。

用法:
    python phase1_extract.py --dataset llsp
    python phase1_extract.py --dataset fitness_aqa
    python phase1_extract.py --dataset all
    python phase1_extract.py --dataset llsp --split train
"""
import os
import sys
import argparse
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
import config as cfg
from utils.skeleton import (
    extract_skeleton_from_video,
    extract_skeleton_from_frames,
    interpolate_missing_frames,
    smooth_skeleton,
    zero_frame_rate,
)


# ============================================================
# 单视频处理（视频文件）
# ============================================================
def process_video(video_path: str, out_path: str,
                  window_length: int = cfg.SMOOTH_WINDOW) -> dict:
    """
    提取、插值、平滑并保存骨架 .npy 文件。
    返回处理结果 dict。
    """
    stem = os.path.splitext(os.path.basename(video_path))[0]
    try:
        skeleton, visibility, fps = extract_skeleton_from_video(
            video_path,
            target_fps=cfg.TARGET_FPS,
            model_complexity=cfg.MEDIAPIPE_COMPLEXITY,
            min_det_conf=cfg.MIN_DETECTION_CONF,
            min_trk_conf=cfg.MIN_TRACKING_CONF,
        )
        skeleton = interpolate_missing_frames(
            skeleton, visibility, vis_threshold=cfg.INTERP_VIS_THRESH
        )
        skeleton = smooth_skeleton(skeleton, window_length, cfg.SMOOTH_POLYORDER)
        np.save(out_path, skeleton)
        return {
            "status": "ok",
            "frames": len(skeleton),
            "fps": round(fps, 2),
            "zero_frame_rate": round(zero_frame_rate(skeleton), 4),
        }
    except Exception as e:
        return {"status": "error", "reason": str(e)}


# ============================================================
# 单帧目录处理（BarbellRow 专用）
# ============================================================
def process_frames_dir(frames_dir: str, out_path: str) -> dict:
    stem = os.path.basename(frames_dir)
    try:
        skeleton, visibility = extract_skeleton_from_frames(
            frames_dir, model_complexity=cfg.MEDIAPIPE_COMPLEXITY
        )
        skeleton = interpolate_missing_frames(
            skeleton, visibility, vis_threshold=cfg.INTERP_VIS_THRESH
        )
        skeleton = smooth_skeleton(
            skeleton, cfg.SMOOTH_WINDOW_STATIC, cfg.SMOOTH_POLYORDER
        )
        np.save(out_path, skeleton)
        return {
            "status": "ok",
            "frames": len(skeleton),
            "zero_frame_rate": round(zero_frame_rate(skeleton), 4),
        }
    except Exception as e:
        return {"status": "error", "reason": str(e)}


# ============================================================
# LLSP 处理
# ============================================================
def run_llsp(split_filter: str = None):
    print("\n[LLSP] 开始骨架提取...")

    # 读取质量报告，只处理 A/B 级
    if not os.path.exists(cfg.LLSP_REPORT):
        print("[ERROR] 未找到质量报告，请先运行 phase0_scan.py --dataset llsp")
        return
    report = pd.read_csv(cfg.LLSP_REPORT)
    report = report[report["grade"].isin(["A", "B"])]

    results = []
    splits = [split_filter] if split_filter else ["train", "valid", "test"]

    for split in splits:
        out_dir = cfg.LLSP_SKEL_DIRS[split]
        os.makedirs(out_dir, exist_ok=True)
        subset = report[report["split"] == split]
        print(f"  [{split}] {len(subset)} 个视频")

        for _, row in tqdm(subset.iterrows(), total=len(subset),
                           desc=f"LLSP-{split}", ncols=80):
            out_path = os.path.join(out_dir, row["npy_name"])
            if os.path.exists(out_path):
                results.append({"npy_name": row["npy_name"],
                                 "split": split, "status": "skipped_exists"})
                continue
            res = process_video(row["video_path"], out_path)
            res["npy_name"] = row["npy_name"]
            res["split"]    = split
            results.append(res)

    # 保存提取报告
    df = pd.DataFrame(results)
    report_path = cfg.LLSP_REPORT.replace("quality_report", "extract_report")
    df.to_csv(report_path, index=False, encoding="utf-8-sig")
    ok = (df["status"] == "ok").sum()
    err = (df["status"] == "error").sum()
    print(f"  [LLSP] 完成: ok={ok}, error={err}, skipped={len(df)-ok-err}")
    print(f"  报告: {report_path}")


# ============================================================
# Fitness-AQA 处理
# ============================================================
def _get_faqa_split_map(splits_dir: str) -> dict:
    """从官方 split JSON 构建 {stem: split} 映射。"""
    split_map = {}
    for split_name, fname in [("train", "train_keys.json"),
                               ("valid", "val_keys.json"),
                               ("test",  "test_keys.json")]:
        fpath = os.path.join(splits_dir, fname)
        if os.path.exists(fpath):
            with open(fpath) as f:
                for k in json.load(f):
                    split_map[str(k)] = split_name
    return split_map


def run_faqa_action(action: str, video_dir: str,
                    splits_dir: str, split_filter: str = None):
    """处理 OHP 或 Squat 的视频。"""
    print(f"\n  [FitnessAQA-{action}] 开始提取...")

    if not os.path.exists(cfg.FAQA_REPORT):
        print(f"[ERROR] 未找到质量报告，请先运行 phase0_scan.py --dataset fitness_aqa")
        return

    report = pd.read_csv(cfg.FAQA_REPORT)
    report = report[
        (report["dataset"] == f"FitnessAQA_{action}") &
        (report["grade"].isin(["A", "B"]))
    ]

    results = []
    splits = [split_filter] if split_filter else ["train", "valid", "test"]

    for split in splits:
        out_dir = cfg.FAQA_SKEL_DIRS[action][split]
        os.makedirs(out_dir, exist_ok=True)
        subset = report[report["split"] == split]
        print(f"    [{split}] {len(subset)} 个视频")

        for _, row in tqdm(subset.iterrows(), total=len(subset),
                           desc=f"{action}-{split}", ncols=80):
            out_path = os.path.join(out_dir, row["npy_name"])
            if os.path.exists(out_path):
                results.append({"npy_name": row["npy_name"],
                                 "split": split, "status": "skipped_exists"})
                continue
            res = process_video(row["video_path"], out_path)
            res["npy_name"] = row["npy_name"]
            res["split"]    = split
            results.append(res)

    return results


def run_faqa_barbellrow(split_filter: str = None):
    """处理 BarbellRow 图像帧目录。"""
    print("\n  [FitnessAQA-BarbellRow] 开始提取...")
    frames_root = cfg.FAQA_BR_FRAMES_DIR
    if not os.path.isdir(frames_root):
        print(f"[WARN] BarbellRow 帧目录不存在: {frames_root}，跳过")
        return []

    results = []
    # BarbellRow 无官方 split，全部用 train
    split = split_filter if split_filter else "train"
    out_dir = cfg.FAQA_SKEL_DIRS["BarbellRow"][split]
    os.makedirs(out_dir, exist_ok=True)

    subdirs = [d for d in os.listdir(frames_root)
               if os.path.isdir(os.path.join(frames_root, d))]

    for subdir in tqdm(subdirs, desc="BarbellRow", ncols=80):
        out_path = os.path.join(out_dir, subdir + ".npy")
        if os.path.exists(out_path):
            results.append({"npy_name": subdir + ".npy",
                             "split": split, "status": "skipped_exists"})
            continue
        res = process_frames_dir(os.path.join(frames_root, subdir), out_path)
        res["npy_name"] = subdir + ".npy"
        res["split"]    = split
        results.append(res)

    return results


def run_fitness_aqa(split_filter: str = None):
    all_results = []
    r = run_faqa_action("OHP",   cfg.FAQA_OHP_VIDEO_DIR,
                        cfg.FAQA_OHP_SPLITS_DIR, split_filter)
    if r:
        all_results.extend(r)
    r = run_faqa_action("Squat", cfg.FAQA_SQ_VIDEO_DIR,
                        cfg.FAQA_SQ_SPLITS_DIR,  split_filter)
    if r:
        all_results.extend(r)
    r = run_faqa_barbellrow(split_filter)
    if r:
        all_results.extend(r)

    if all_results:
        df = pd.DataFrame(all_results)
        report_path = cfg.FAQA_REPORT.replace("quality_report", "extract_report")
        df.to_csv(report_path, index=False, encoding="utf-8-sig")
        ok  = (df["status"] == "ok").sum()
        err = (df["status"] == "error").sum()
        print(f"\n  [FitnessAQA] 完成: ok={ok}, error={err}, skipped={len(df)-ok-err}")
        print(f"  报告: {report_path}")


# ============================================================
# 入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1+2: 骨架提取与后处理")
    parser.add_argument("--dataset", choices=["llsp", "fitness_aqa", "all"],
                        default="all")
    parser.add_argument("--split",   choices=["train", "valid", "test"],
                        default=None, help="只处理某个 split（默认全部）")
    args = parser.parse_args()

    if args.dataset in ("llsp", "all"):
        run_llsp(args.split)
    if args.dataset in ("fitness_aqa", "all"):
        run_fitness_aqa(args.split)

    print("\n[Phase 1+2] 完成。")





