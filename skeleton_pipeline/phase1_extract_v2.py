# -*- coding: utf-8 -*-
"""
phase1_extract_v2.py
V2 骨架提取：输出 npy + _conf.npy + _mask.npy，V2 插值（短缺失限制<=15帧）

用法:
    python phase1_extract_v2.py --dataset llsp
    python phase1_extract_v2.py --dataset fitness_aqa
    python phase1_extract_v2.py --dataset all
    python phase1_extract_v2.py --dataset llsp --split train
    python phase1_extract_v2.py --dataset llsp --split train --force
"""
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
import config_v2 as cfg
from utils.skeleton import (
    extract_skeleton_from_video,
    extract_skeleton_from_frames,
    interpolate_missing_frames_v2,
    smooth_skeleton,
    zero_frame_rate,
)


# ============================================================
# 单视频处理
# ============================================================
def process_one_v2(video_path: str, out_dir: str, force: bool = False) -> dict:
    """
    提取 -> V2插值 -> 平滑 -> 保存三个文件：
        {stem}.npy       : (T, 33, 3) float64 骨架坐标
        {stem}_conf.npy  : (T, 33)   float32 置信度（原始 visibility）
        {stem}_mask.npy  : (T, 33)   bool    原始可见性掩码（插值/平滑前）
    """
    stem     = os.path.splitext(os.path.basename(video_path))[0]
    npy_path = os.path.join(out_dir, stem + ".npy")

    if os.path.exists(npy_path) and not force:
        return {"npy_name": stem + ".npy", "status": "skipped_exists"}

    try:
        skeleton, visibility, actual_fps = extract_skeleton_from_video(
            video_path,
            target_fps=cfg.TARGET_FPS,
            model_complexity=cfg.MEDIAPIPE_COMPLEXITY,
            min_det_conf=cfg.MIN_DETECTION_CONF,
            min_trk_conf=cfg.MIN_TRACKING_CONF,
        )
    except Exception as e:
        return {"npy_name": stem + ".npy", "status": "error", "reason": str(e)}

    # 原始可见性掩码（在插值/平滑之前保存）
    mask = (visibility >= cfg.INTERP_VIS_THRESH).astype(bool)  # (T, 33)

    # V2 插值：只修复连续缺失 <= MAX_INTERP_GAP 帧的片段
    skeleton = interpolate_missing_frames_v2(
        skeleton, visibility,
        vis_threshold=cfg.INTERP_VIS_THRESH,
        max_gap=cfg.MAX_INTERP_GAP,
    )

    # 平滑
    skeleton = smooth_skeleton(skeleton, cfg.SMOOTH_WINDOW, cfg.SMOOTH_POLYORDER)

    # 保存三个文件
    os.makedirs(out_dir, exist_ok=True)
    np.save(npy_path, skeleton.astype(np.float64))
    np.save(os.path.join(out_dir, stem + "_conf.npy"),
            visibility.astype(np.float32))
    np.save(os.path.join(out_dir, stem + "_mask.npy"), mask)

    return {
        "npy_name":       stem + ".npy",
        "status":         "ok",
        "frames":         len(skeleton),
        "fps":            round(actual_fps, 2),
        "zero_frame_rate": round(zero_frame_rate(skeleton), 4),
    }


def process_one_frames_v2(frames_dir: str, out_dir: str, force: bool = False) -> dict:
    """BarbellRow 图像帧目录版本。"""
    stem     = os.path.basename(frames_dir)
    npy_path = os.path.join(out_dir, stem + ".npy")

    if os.path.exists(npy_path) and not force:
        return {"npy_name": stem + ".npy", "status": "skipped_exists"}

    try:
        skeleton, visibility = extract_skeleton_from_frames(
            frames_dir, model_complexity=cfg.MEDIAPIPE_COMPLEXITY
        )
    except Exception as e:
        return {"npy_name": stem + ".npy", "status": "error", "reason": str(e)}

    mask = (visibility >= cfg.INTERP_VIS_THRESH).astype(bool)
    skeleton = interpolate_missing_frames_v2(
        skeleton, visibility,
        vis_threshold=cfg.INTERP_VIS_THRESH,
        max_gap=cfg.MAX_INTERP_GAP,
    )
    skeleton = smooth_skeleton(skeleton, cfg.SMOOTH_WINDOW_STATIC, cfg.SMOOTH_POLYORDER)

    os.makedirs(out_dir, exist_ok=True)
    np.save(npy_path, skeleton.astype(np.float64))
    np.save(os.path.join(out_dir, stem + "_conf.npy"), visibility.astype(np.float32))
    np.save(os.path.join(out_dir, stem + "_mask.npy"), mask)

    return {
        "npy_name":        stem + ".npy",
        "status":          "ok",
        "frames":          len(skeleton),
        "zero_frame_rate": round(zero_frame_rate(skeleton), 4),
    }


# ============================================================
# LLSP
# ============================================================
def run_llsp_v2(split_filter: str = None, force: bool = False):
    print("\n[LLSP V2] 开始骨架提取...")

    if not os.path.exists(cfg.LLSP_REPORT_V2):
        print("[ERROR] 未找到 V2 质量报告，请先运行 phase0_scan_v2.py --dataset llsp")
        return

    report = pd.read_csv(cfg.LLSP_REPORT_V2)
    # 只处理 A/B 级
    report = report[report["grade"].isin(["A", "B"])]

    results = []
    splits  = [split_filter] if split_filter else ["train", "valid", "test"]

    for split in splits:
        out_dir = cfg.LLSP_SKEL_V2[split]
        os.makedirs(out_dir, exist_ok=True)
        subset  = report[report["split"] == split]
        print(f"  [{split}] {len(subset)} 个视频")

        for _, row in tqdm(subset.iterrows(), total=len(subset),
                           desc=f"LLSP-{split}", ncols=80):
            res = process_one_v2(row["video_path"], out_dir, force)
            res["split"] = split
            results.append(res)

    _save_extract_report(results,
                         cfg.LLSP_REPORT_V2.replace("quality_report", "extract_report"),
                         "LLSP")


# ============================================================
# Fitness-AQA
# ============================================================
def run_faqa_v2(split_filter: str = None, force: bool = False):
    print("\n[Fitness-AQA V2] 开始骨架提取...")

    if not os.path.exists(cfg.FAQA_REPORT_V2):
        print("[ERROR] 未找到 V2 质量报告，请先运行 phase0_scan_v2.py --dataset fitness_aqa")
        return

    report = pd.read_csv(cfg.FAQA_REPORT_V2)
    report = report[report["grade"].isin(["A", "B"])]

    results = []
    splits  = [split_filter] if split_filter else ["train", "valid", "test"]

    for action in ("OHP", "Squat"):
        subset_action = report[report["dataset"] == f"FitnessAQA_{action}"]
        for split in splits:
            out_dir = cfg.FAQA_SKEL_V2[action][split]
            os.makedirs(out_dir, exist_ok=True)
            subset  = subset_action[subset_action["split"] == split]
            print(f"  [{action}/{split}] {len(subset)} 个视频")

            for _, row in tqdm(subset.iterrows(), total=len(subset),
                               desc=f"{action}-{split}", ncols=80):
                res = process_one_v2(row["video_path"], out_dir, force)
                res["split"]   = split
                res["dataset"] = f"FitnessAQA_{action}"
                results.append(res)

    _save_extract_report(results,
                         cfg.FAQA_REPORT_V2.replace("quality_report", "extract_report"),
                         "FitnessAQA")


# ============================================================
# 辅助
# ============================================================
def _save_extract_report(results: list, path: str, label: str):
    df  = pd.DataFrame(results)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    if "status" not in df.columns:
        ok = err = skipped = 0
    else:
        status_cnt = df["status"].value_counts()
        ok      = int(status_cnt.get("ok", 0))
        err     = int(status_cnt.get("error", 0))
        skipped = int(len(df) - ok - err)
    print(f"  [{label}] 完成: ok={ok}, error={err}, skipped={skipped}")
    print(f"  提取报告: {path}")


# ============================================================
# 入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1 V2: 骨架提取与后处理")
    parser.add_argument("--dataset", choices=["llsp", "fitness_aqa", "all"],
                        default="all")
    parser.add_argument("--split",   choices=["train", "valid", "test"],
                        default=None)
    parser.add_argument("--force",   action="store_true",
                        help="强制重新提取，覆盖已有 npy 文件")
    args = parser.parse_args()

    if args.dataset in ("llsp", "all"):
        run_llsp_v2(args.split, args.force)
    if args.dataset in ("fitness_aqa", "all"):
        run_faqa_v2(args.split, args.force)

    print("\n[Phase 1 V2] 完成。")
