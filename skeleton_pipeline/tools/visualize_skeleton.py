# -*- coding: utf-8 -*-
"""
Skeleton 骨架可视化工具 —— 输出 MP4 视频
用法:
    python tools/visualize_skeleton.py
    python tools/visualize_skeleton.py --dataset squat
    python tools/visualize_skeleton.py --dataset llsp_test
    python tools/visualize_skeleton.py --dataset llsp_test --n 30
"""
import os
import sys
import argparse
from typing import Optional, List
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config as cfg

# ============================================================
# Squat 指定样本
# ============================================================
SQUAT_STEMS = [
    "33073_2", "37173_1", "48331_1", "46376_1", "48917_4",
    "46167_1", "37429_1", "33503_2", "48233_1", "46239_5",
    "38060_7", "49017_2", "36077_1", "48093_4", "47295_5",
    "49626_1", "49106_6", "47020_1", "47347_3", "49663_1",
]

# 输出目录
OUT_DIR = os.path.join(os.path.dirname(__file__), "vis_output")
os.makedirs(OUT_DIR, exist_ok=True)

# 视频参数
FPS   = 30
W, H  = 480, 640

# ============================================================
# MediaPipe BlazePose 33点连线
# ============================================================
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
LEFT_JOINTS  = {11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}
RIGHT_JOINTS = {12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32}


# ============================================================
# 工具函数
# ============================================================
def find_npy_squat(stem: str) -> Optional[str]:
    for split in ("train", "valid", "test"):
        p = os.path.join(cfg.FAQA_SKEL_DIRS["Squat"][split], stem + ".npy")
        if os.path.exists(p):
            return p
    return None


def list_npy_llsp_test(n: int) -> List[tuple]:
    """返回 LLSP test 目录下前 n 个 npy 的 (stem, path) 列表。"""
    d = cfg.LLSP_SKEL_DIRS["test"]
    files = sorted([f for f in os.listdir(d) if f.endswith(".npy")])
    result = []
    for f in files[:n]:
        stem = f.replace(".npy", "")
        result.append((stem, os.path.join(d, f)))
    return result


def load_skeleton(path: str) -> np.ndarray:
    """统一输出 (T, J, 2)，归一化坐标 [0,1]。"""
    arr = np.load(path)
    if arr.ndim == 2:
        T, JC = arr.shape
        for J in (33, 17, 25, 18):
            if JC % J == 0:
                arr = arr.reshape(T, J, JC // J)
                break
        else:
            arr = arr.reshape(T, JC // 2, 2)
    elif arr.ndim == 3:
        if arr.shape[0] in (2, 3, 4) and arr.shape[2] > arr.shape[0]:
            arr = arr.transpose(1, 2, 0)
    elif arr.ndim == 4:
        arr = arr[:, :, :, 0].transpose(1, 2, 0)

    xy = arr[:, :, :2].astype(np.float32)
    # 像素坐标归一化
    if xy.max() > 2.0:
        xy[:, :, 0] /= (xy[:, :, 0].max() + 1e-6)
        xy[:, :, 1] /= (xy[:, :, 1].max() + 1e-6)
    return xy


def render_video(stem: str, path: str, out_dir: str) -> str:
    data = load_skeleton(path)   # (T, J, 2)
    T, J, _ = data.shape

    out_path = os.path.join(out_dir, stem + ".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, FPS, (W, H))

    for t in range(T):
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame[:] = (34, 27, 22)

        xy = data[t]
        px = np.clip((xy[:, 0] * W).astype(int), 0, W - 1)
        py = np.clip((xy[:, 1] * H).astype(int), 0, H - 1)

        for a, b in MP_CONNECTIONS:
            if a < J and b < J:
                cv2.line(frame, (px[a], py[a]), (px[b], py[b]),
                         (110, 125, 130), 2, cv2.LINE_AA)

        for j in range(J):
            color = (220, 170, 60) if j in LEFT_JOINTS else \
                    (60,  80, 230) if j in RIGHT_JOINTS else \
                    (80, 210, 120)
            cv2.circle(frame, (px[j], py[j]), 4, color, -1, cv2.LINE_AA)

        cv2.putText(frame, f"{stem}  {t+1}/{T}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (190, 190, 190), 1, cv2.LINE_AA)
        writer.write(frame)

    writer.release()
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["squat", "llsp_test"],
                        default="llsp_test")
    parser.add_argument("--n", type=int, default=50,
                        help="llsp_test 模式下渲染前 N 个文件")
    args = parser.parse_args()

    if args.dataset == "squat":
        targets = [(s, find_npy_squat(s)) for s in SQUAT_STEMS]
        targets = [(s, p) for s, p in targets if p]
        sub_dir = os.path.join(OUT_DIR, "squat")
    else:
        targets = list_npy_llsp_test(args.n)
        sub_dir = os.path.join(OUT_DIR, "llsp_test")

    os.makedirs(sub_dir, exist_ok=True)

    if not targets:
        print("[ERROR] 没有找到任何目标文件，请检查路径")
        return

    print(f"共 {len(targets)} 个样本，开始渲染到 {sub_dir} ...")
    video_paths = []
    for i, (stem, path) in enumerate(targets):
        print(f"  [{i+1}/{len(targets)}] {stem}", end="", flush=True)
        try:
            out = render_video(stem, path, sub_dir)
            video_paths.append(out)
            print(" OK")
        except Exception as e:
            print(f" [ERROR] {e}")

    print(f"\n渲染完成，共 {len(video_paths)} 个视频保存在: {sub_dir}")
    print("正在打开文件夹...")
    os.startfile(sub_dir)


if __name__ == "__main__":
    main()
