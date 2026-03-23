# -*- coding: utf-8 -*-
"""
visualize_grade_transition.py
对比两版 quality_report，导出：
1) 原 D -> 新 A/B 的提升样本可视化视频
2) 当前仍为 D 的样本可视化视频（并按原因分层抽样）

示例：
python tools/visualize_grade_transition.py ^
  --old-report "D:\\质量评估\\数据\\skeleton_gpu\\FitnessAQA\\quality_report_v2_legacy_full.csv" ^
  --new-report "D:\\质量评估\\数据\\skeleton_gpu\\FitnessAQA\\quality_report_v2.csv" ^
  --dataset fitness_aqa --n-promoted 30 --n-d 30
"""
import argparse
import os
import re
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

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

KEY_COLS = ["dataset", "split", "video_name", "npy_name"]


def _safe_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(name))


def _reason_family(drop_reason: str) -> str:
    s = str(drop_reason or "").strip()
    if not s:
        return "unknown"
    first = s.split(";")[0].strip()
    if first.startswith("unjudgeable_all_error_types:"):
        return "unjudgeable_all_error_types"
    if first.startswith("unjudgeable_"):
        return first.split(":")[0].strip()
    if "=" in first:
        return first.split("=")[0].strip()
    if ":" in first:
        return first.split(":")[0].strip()
    return first


def _short_text(s: str, max_len: int = 72) -> str:
    s = str(s or "").replace("\n", " ").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def _resolve_paths(dataset: str, split: str, npy_name: str, video_name: str) -> Tuple[str, str, str]:
    if dataset == "LLSP":
        skel_path = os.path.join(cfg_gpu.LLSP_SKEL_GPU[split], npy_name)
        video_path = os.path.join(cfg.LLSP_VIDEO_DIRS[split], video_name)
    elif dataset == "FitnessAQA_OHP":
        skel_path = os.path.join(cfg_gpu.FAQA_SKEL_GPU["OHP"][split], npy_name)
        video_path = os.path.join(cfg.FAQA_OHP_VIDEO_DIR, video_name)
    elif dataset == "FitnessAQA_Squat":
        skel_path = os.path.join(cfg_gpu.FAQA_SKEL_GPU["Squat"][split], npy_name)
        video_path = os.path.join(cfg.FAQA_SQ_VIDEO_DIR, video_name)
    else:
        raise ValueError(f"Unsupported dataset value: {dataset}")

    conf_path = skel_path.replace(".npy", "_conf.npy")
    return video_path, skel_path, conf_path


def _draw_pose(frame: np.ndarray, joints: np.ndarray, conf: np.ndarray, conf_thr: float = 0.05):
    h, w = frame.shape[:2]
    px = np.clip((joints[:, 0] * w).astype(int), 0, w - 1)
    py = np.clip((joints[:, 1] * h).astype(int), 0, h - 1)
    vis = conf >= conf_thr

    for a, b in MP_CONNECTIONS:
        if a < len(px) and b < len(px) and vis[a] and vis[b]:
            cv2.line(frame, (px[a], py[a]), (px[b], py[b]), (40, 200, 255), 2, cv2.LINE_AA)

    for j in range(len(px)):
        if not vis[j]:
            continue
        color = (
            (220, 170, 60) if j in LEFT_JOINTS else
            (60, 80, 230) if j in RIGHT_JOINTS else
            (80, 210, 120)
        )
        cv2.circle(frame, (px[j], py[j]), 3, color, -1, cv2.LINE_AA)


def _overlay_lines(frame: np.ndarray, lines: List[str]):
    y = 24
    for txt in lines:
        cv2.putText(
            frame,
            txt,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        y += 22


def _render_case(
    row: pd.Series,
    out_dir: str,
    tag: str,
    conf_thr: float = 0.05,
) -> Optional[str]:
    dataset = str(row["dataset"])
    split = str(row["split"])
    npy_name = str(row["npy_name"])
    video_name = str(row["video_name"])
    video_path, skel_path, conf_path = _resolve_paths(dataset, split, npy_name, video_name)
    if not (os.path.exists(video_path) and os.path.exists(skel_path)):
        return None

    skel = np.load(skel_path)
    if skel.ndim != 3 or skel.shape[1] != 33:
        return None
    conf = np.load(conf_path) if os.path.exists(conf_path) else np.ones((len(skel), 33), dtype=np.float32)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 0:
        src_fps = 30.0

    skel_fps = 30.0
    if "actual_fps_new" in row and not pd.isna(row["actual_fps_new"]):
        skel_fps = float(row["actual_fps_new"])
    elif "actual_fps_old" in row and not pd.isna(row["actual_fps_old"]):
        skel_fps = float(row["actual_fps_old"])
    if skel_fps <= 0:
        skel_fps = 30.0

    interval = max(1, round(src_fps / skel_fps))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    stem = _safe_stem(os.path.splitext(video_name)[0])
    out_name = f"{tag}_{_safe_stem(dataset)}_{split}_{stem}.mp4"
    out_path = os.path.join(out_dir, out_name)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), skel_fps, (w, h))

    total_t = len(skel)
    fidx = 0
    t = 0
    old_grade = str(row.get("old_grade", ""))
    new_grade = str(row.get("new_grade", ""))
    old_reason = _short_text(row.get("old_drop_reason", ""))
    new_reason = _short_text(row.get("new_drop_reason", ""))

    while cap.isOpened() and t < total_t:
        ret, frame = cap.read()
        if not ret:
            break
        if fidx % interval != 0:
            fidx += 1
            continue

        canvas = frame.copy()
        _draw_pose(canvas, skel[t, :, :2], conf[t], conf_thr=conf_thr)
        lines = [
            f"{dataset} {split} {video_name}",
            f"grade: {old_grade} -> {new_grade}",
            f"old reason: {old_reason}" if old_reason else "old reason: -",
            f"new reason: {new_reason}" if new_reason else "new reason: -",
            f"frame {t + 1}/{total_t}",
        ]
        _overlay_lines(canvas, lines)
        writer.write(canvas)
        t += 1
        fidx += 1

    cap.release()
    writer.release()
    return out_path


def _load_report(path: str, prefix: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"report 不存在: {path}")
    df = pd.read_csv(path)
    req = set(KEY_COLS + ["grade"])
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f"{path} 缺少列: {miss}")

    keep_cols = KEY_COLS + ["grade"]
    if "drop_reason" in df.columns:
        keep_cols.append("drop_reason")
    if "actual_fps" in df.columns:
        keep_cols.append("actual_fps")
    df = df[keep_cols].copy()
    df = df.drop_duplicates(subset=KEY_COLS, keep="last")
    rename_map = {
        "grade": f"{prefix}_grade",
        "drop_reason": f"{prefix}_drop_reason",
        "actual_fps": f"actual_fps_{prefix}",
    }
    return df.rename(columns=rename_map)


def _filter_scope(df: pd.DataFrame, dataset: str, action: Optional[str], split: Optional[str]) -> pd.DataFrame:
    out = df.copy()
    if dataset == "fitness_aqa":
        out = out[out["dataset"].isin(["FitnessAQA_OHP", "FitnessAQA_Squat"])]
        if action == "OHP":
            out = out[out["dataset"] == "FitnessAQA_OHP"]
        elif action == "Squat":
            out = out[out["dataset"] == "FitnessAQA_Squat"]
    else:
        out = out[out["dataset"] == "LLSP"]
    if split:
        out = out[out["split"] == split]
    return out


def _select_promoted(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    return df.sample(n=n, random_state=seed).copy()


def _select_current_d_stratified(df: pd.DataFrame, n: int, per_reason: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    tmp = df.copy()
    tmp["reason_family"] = tmp["new_drop_reason"].fillna("").map(_reason_family)
    reason_order = tmp["reason_family"].value_counts().index.tolist()
    picked = []
    used_idx = set()

    for rf in reason_order:
        part = tmp[tmp["reason_family"] == rf]
        if len(part) == 0:
            continue
        k = min(per_reason, len(part))
        sel = part.sample(n=k, random_state=seed)
        picked.append(sel)
        used_idx.update(sel.index.tolist())

    if picked:
        out = pd.concat(picked, axis=0)
    else:
        out = tmp.iloc[0:0].copy()

    if len(out) > n:
        out = out.sample(n=n, random_state=seed).copy()
        return out

    remain = n - len(out)
    if remain > 0:
        left = tmp[~tmp.index.isin(used_idx)]
        if len(left) > 0:
            k = min(remain, len(left))
            extra = left.sample(n=k, random_state=seed)
            out = pd.concat([out, extra], axis=0)
    return out


def _render_group(df: pd.DataFrame, out_dir: str, tag: str, conf_thr: float) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    outs = []
    for _, row in df.iterrows():
        out_path = _render_case(row, out_dir=out_dir, tag=tag, conf_thr=conf_thr)
        one = row.to_dict()
        one["overlay_path"] = out_path or ""
        one["render_ok"] = bool(out_path)
        outs.append(one)
    return pd.DataFrame(outs)


def main():
    parser = argparse.ArgumentParser(description="新旧审计报告差异可视化")
    parser.add_argument("--old-report", type=str, required=True)
    parser.add_argument("--new-report", type=str, required=True)
    parser.add_argument("--dataset", choices=["fitness_aqa", "llsp"], default="fitness_aqa")
    parser.add_argument("--action", choices=["OHP", "Squat"], default=None, help="仅 fitness_aqa 生效")
    parser.add_argument("--split", choices=["train", "valid", "test"], default=None)
    parser.add_argument("--n-promoted", type=int, default=30)
    parser.add_argument("--n-d", type=int, default=30)
    parser.add_argument("--per-reason", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conf-thr", type=float, default=0.05)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    old_df = _load_report(args.old_report, prefix="old")
    new_df = _load_report(args.new_report, prefix="new")
    merged = old_df.merge(new_df, on=KEY_COLS, how="inner")
    merged = _filter_scope(merged, dataset=args.dataset, action=args.action, split=args.split)

    if len(merged) == 0:
        print("[ERROR] old/new 报告在筛选条件下无交集样本。")
        return

    promoted = merged[(merged["old_grade"] == "D") & (merged["new_grade"].isin(["A", "B"]))].copy()
    current_d = merged[merged["new_grade"] == "D"].copy()

    tag = args.tag.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = args.out_dir.strip() or os.path.join(os.path.dirname(__file__), "vis_output_gpu", f"grade_transition_{tag}")
    os.makedirs(out_root, exist_ok=True)

    trans = (
        merged.groupby(["old_grade", "new_grade"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    trans.to_csv(os.path.join(out_root, "transition_counts.csv"), index=False, encoding="utf-8-sig")

    promoted.to_csv(os.path.join(out_root, "promoted_d_to_ab_all.csv"), index=False, encoding="utf-8-sig")
    current_d.to_csv(os.path.join(out_root, "current_d_all.csv"), index=False, encoding="utf-8-sig")

    sel_promoted = _select_promoted(promoted, n=max(0, args.n_promoted), seed=args.seed)
    sel_d = _select_current_d_stratified(
        current_d,
        n=max(0, args.n_d),
        per_reason=max(1, args.per_reason),
        seed=args.seed,
    )

    if len(sel_promoted) > 0:
        prom_dir = os.path.join(out_root, "promoted_d_to_ab_videos")
        prom_out = _render_group(sel_promoted, out_dir=prom_dir, tag="promoted", conf_thr=args.conf_thr)
        prom_out.to_csv(os.path.join(out_root, "promoted_d_to_ab_selected.csv"), index=False, encoding="utf-8-sig")
    else:
        print("[WARN] 没有 D->A/B 提升样本。")

    if len(sel_d) > 0:
        d_dir = os.path.join(out_root, "current_d_videos")
        d_out = _render_group(sel_d, out_dir=d_dir, tag="currentD", conf_thr=args.conf_thr)
        d_out.to_csv(os.path.join(out_root, "current_d_selected.csv"), index=False, encoding="utf-8-sig")
        d_reason = (
            current_d.assign(reason_family=current_d["new_drop_reason"].fillna("").map(_reason_family))
            .groupby("reason_family")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        d_reason.to_csv(os.path.join(out_root, "current_d_reason_family.csv"), index=False, encoding="utf-8-sig")
    else:
        print("[WARN] 当前无 D 样本。")

    print("=" * 60)
    print(f"old 样本: {len(old_df)}")
    print(f"new 样本: {len(new_df)}")
    print(f"交集样本: {len(merged)}")
    print(f"D -> A/B : {len(promoted)}")
    print(f"当前 D   : {len(current_d)}")
    print("输出目录 :", out_root)
    print("=" * 60)


if __name__ == "__main__":
    main()

