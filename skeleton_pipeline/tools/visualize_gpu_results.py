# -*- coding: utf-8 -*-
"""
visualize_gpu_results.py
将 GPU 骨架提取结果渲染为“原视频 + 骨架叠加”MP4，便于快速人工质检。

示例：
    python tools/visualize_gpu_results.py --dataset fitness_aqa --n 5
    python tools/visualize_gpu_results.py --dataset fitness_aqa --action OHP --n 3
"""
import argparse
import os
import sys
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config as cfg
import config_gpu as cfg_gpu


MP_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]
LEFT_JOINTS = {11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}
RIGHT_JOINTS = {12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32}


def get_report_path(dataset: str) -> str:
    if dataset == "fitness_aqa":
        return cfg_gpu.FAQA_EXTRACT_REPORT_GPU
    return cfg_gpu.LLSP_EXTRACT_REPORT_GPU


def get_quality_report_path(dataset: str) -> str:
    if dataset == "fitness_aqa":
        return cfg_gpu.FAQA_QUALITY_REPORT_V2_GPU
    return cfg_gpu.LLSP_QUALITY_REPORT_V2_GPU


def resolve_paths(row: pd.Series) -> tuple:
    dataset = row["dataset"]
    split = row["split"]
    npy_name = row["npy_name"]
    video_name = row["video_name"]

    # 若上游已给出绝对路径（例如 run-tag 审计产物），优先使用，避免读到被覆盖目录
    skel_path_from_row = str(row.get("skel_path", "") or "")
    conf_path_from_row = str(row.get("conf_path", "") or "")

    if dataset == "LLSP":
        skel_path = skel_path_from_row or os.path.join(cfg_gpu.LLSP_SKEL_GPU[split], npy_name)
        video_path = os.path.join(cfg.LLSP_VIDEO_DIRS[split], video_name)
    elif dataset == "FitnessAQA_OHP":
        skel_path = skel_path_from_row or os.path.join(cfg_gpu.FAQA_SKEL_GPU["OHP"][split], npy_name)
        video_path = os.path.join(cfg.FAQA_OHP_VIDEO_DIR, video_name)
    elif dataset == "FitnessAQA_Squat":
        skel_path = skel_path_from_row or os.path.join(cfg_gpu.FAQA_SKEL_GPU["Squat"][split], npy_name)
        video_path = os.path.join(cfg.FAQA_SQ_VIDEO_DIR, video_name)
    else:
        raise ValueError(f"Unsupported dataset value: {dataset}")

    conf_path = conf_path_from_row or skel_path.replace(".npy", "_conf.npy")
    return video_path, skel_path, conf_path


def draw_pose(frame: np.ndarray, joints: np.ndarray, conf: np.ndarray, conf_thr: float = 0.05):
    h, w = frame.shape[:2]
    px = np.clip((joints[:, 0] * w).astype(int), 0, w - 1)
    py = np.clip((joints[:, 1] * h).astype(int), 0, h - 1)
    vis = conf >= conf_thr

    # bones
    for a, b in MP_CONNECTIONS:
        if a < len(px) and b < len(px) and vis[a] and vis[b]:
            cv2.line(frame, (px[a], py[a]), (px[b], py[b]), (40, 200, 255), 2, cv2.LINE_AA)

    # joints
    for j in range(len(px)):
        if not vis[j]:
            continue
        color = (220, 170, 60) if j in LEFT_JOINTS else \
                (60, 80, 230) if j in RIGHT_JOINTS else \
                (80, 210, 120)
        cv2.circle(frame, (px[j], py[j]), 3, color, -1, cv2.LINE_AA)


def render_one(row: pd.Series, out_dir: str, conf_thr: float = 0.05) -> Optional[str]:
    video_path, skel_path, conf_path = resolve_paths(row)
    if not (os.path.exists(video_path) and os.path.exists(skel_path)):
        return None

    skel = np.load(skel_path)  # (T,33,3)
    if skel.ndim != 3 or skel.shape[1] != 33:
        return None
    conf = np.load(conf_path) if os.path.exists(conf_path) else np.ones((len(skel), 33), dtype=np.float32)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0:
        src_fps = 30.0
    skel_fps = float(row["fps"]) if ("fps" in row and not pd.isna(row["fps"])) else 30.0
    interval = max(1, round(src_fps / skel_fps))

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_name = f"{row['dataset']}_{row['split']}_{os.path.splitext(row['video_name'])[0]}_overlay.mp4"
    out_path = os.path.join(out_dir, out_name)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), skel_fps, (w, h))

    t = 0
    fidx = 0
    total_t = len(skel)
    while cap.isOpened() and t < total_t:
        ret, frame = cap.read()
        if not ret:
            break
        if fidx % interval != 0:
            fidx += 1
            continue

        canvas = frame.copy()
        draw_pose(canvas, skel[t, :, :2], conf[t], conf_thr=conf_thr)
        cv2.putText(canvas, f"{row['video_name']}  frame {t+1}/{total_t}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (230, 230, 230), 1, cv2.LINE_AA)
        writer.write(canvas)
        t += 1
        fidx += 1

    cap.release()
    writer.release()
    return out_path


def filter_rows(df: pd.DataFrame, dataset: str, action: Optional[str]) -> pd.DataFrame:
    df = df[df["status"].isin(["ok", "skipped_exists"])].copy()
    if dataset == "fitness_aqa":
        df = df[df["dataset"].isin(["FitnessAQA_OHP", "FitnessAQA_Squat"])]
        if action == "OHP":
            df = df[df["dataset"] == "FitnessAQA_OHP"]
        elif action == "Squat":
            df = df[df["dataset"] == "FitnessAQA_Squat"]
    else:
        df = df[df["dataset"] == "LLSP"]
    return df


def main():
    parser = argparse.ArgumentParser(description="GPU骨架结果可视化（叠加原视频）")
    parser.add_argument("--dataset", choices=["fitness_aqa", "llsp"], default="fitness_aqa")
    parser.add_argument("--action", choices=["OHP", "Squat"], default=None,
                        help="仅 fitness_aqa 生效")
    parser.add_argument("--split", choices=["train", "valid", "test"], default=None)
    parser.add_argument("--grade", choices=["A", "B", "C", "D"], default=None,
                        help="按 quality_report_v2 的分级筛样")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--conf-thr", type=float, default=0.05)
    args = parser.parse_args()

    report_path = get_report_path(args.dataset)
    if not os.path.exists(report_path):
        print(f"[ERROR] 提取报告不存在: {report_path}")
        return

    df = pd.read_csv(report_path)
    df = filter_rows(df, args.dataset, args.action)
    if args.split:
        df = df[df["split"] == args.split]

    if args.grade:
        qpath = get_quality_report_path(args.dataset)
        if not os.path.exists(qpath):
            print(f"[ERROR] quality report 不存在: {qpath}")
            return
        qdf = pd.read_csv(qpath)
        need_cols = ["video_name", "npy_name", "dataset", "split", "grade"]
        miss = [c for c in need_cols if c not in qdf.columns]
        if miss:
            print(f"[ERROR] quality report 缺少列: {miss}")
            return
        qdf = qdf[need_cols].copy()
        df = df.merge(qdf, on=["video_name", "npy_name", "dataset", "split"], how="inner")
        df = df[df["grade"] == args.grade]

    if len(df) == 0:
        print("[ERROR] 没有可视化样本（检查 report/status/split 条件）")
        return

    df = df.head(args.n)
    out_dir = os.path.join(os.path.dirname(__file__), "vis_output_gpu")
    os.makedirs(out_dir, exist_ok=True)

    outs: List[str] = []
    for _, row in df.iterrows():
        p = render_one(row, out_dir, conf_thr=args.conf_thr)
        if p:
            outs.append(p)
            print("[OK]", p)
        else:
            print("[FAIL]", row["video_name"])

    print(f"\n完成：{len(outs)}/{len(df)}，输出目录: {out_dir}")


if __name__ == "__main__":
    main()
