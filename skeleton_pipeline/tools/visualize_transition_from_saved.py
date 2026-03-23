# -*- coding: utf-8 -*-
"""
visualize_transition_from_saved.py
基于“已保存的新口径 quality_report”做抽样反证，无需全量重跑提取。

功能：
1) 从新口径 A/B 中抽样，按旧口径（legacy）反算，找到推测 D->A/B 的样本并导出视频；
2) 从当前新口径 D 中按原因分层抽样并导出视频。

示例：
python tools/visualize_transition_from_saved.py ^
  --new-report "D:\\质量评估\\数据\\skeleton_gpu\\FitnessAQA\\quality_report_v2_20260320_1052.csv" ^
  --dataset fitness_aqa --n-legacy-check 500 --n-promoted 30 --n-d 30 --per-reason 6
"""
import argparse
import os
import re
import sys
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config as cfg
from phase4_audit_gpu_v2 import audit_one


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


def _safe_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(name))


def _short_text(s: str, max_len: int = 72) -> str:
    s = str(s or "").replace("\n", " ").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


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


def _resolve_paths(row: pd.Series) -> Tuple[str, str, str]:
    dataset = str(row["dataset"])
    split = str(row["split"])
    npy_name = str(row["npy_name"])
    video_name = str(row["video_name"])

    if dataset == "LLSP":
        skel_path = str(row.get("skel_path", ""))
        if not skel_path:
            raise ValueError("LLSP 需要 skel_path")
        video_path = os.path.join(cfg.LLSP_VIDEO_DIRS[split], video_name)
    elif dataset == "FitnessAQA_OHP":
        skel_path = str(row.get("skel_path", ""))
        if not skel_path:
            raise ValueError("FitnessAQA_OHP 需要 skel_path")
        video_path = os.path.join(cfg.FAQA_OHP_VIDEO_DIR, video_name)
    elif dataset == "FitnessAQA_Squat":
        skel_path = str(row.get("skel_path", ""))
        if not skel_path:
            raise ValueError("FitnessAQA_Squat 需要 skel_path")
        video_path = os.path.join(cfg.FAQA_SQ_VIDEO_DIR, video_name)
    else:
        raise ValueError(f"Unsupported dataset value: {dataset}")

    conf_path = str(row.get("conf_path", "")) or skel_path.replace(".npy", "_conf.npy")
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
        cv2.putText(frame, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        y += 22


def _render_case(row: pd.Series, out_dir: str, tag: str, conf_thr: float = 0.05) -> Optional[str]:
    video_path, skel_path, conf_path = _resolve_paths(row)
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
    skel_fps = float(row.get("actual_fps", 30.0) or 30.0)
    if skel_fps <= 0:
        skel_fps = 30.0
    interval = max(1, round(src_fps / skel_fps))

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stem = _safe_stem(os.path.splitext(str(row["video_name"]))[0])
    out_name = f"{tag}_{_safe_stem(row['dataset'])}_{row['split']}_{stem}.mp4"
    out_path = os.path.join(out_dir, out_name)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), skel_fps, (w, h))

    old_grade = str(row.get("old_grade", ""))
    new_grade = str(row.get("grade", ""))
    old_reason = _short_text(row.get("old_drop_reason", ""))
    new_reason = _short_text(row.get("drop_reason", ""))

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
        _draw_pose(canvas, skel[t, :, :2], conf[t], conf_thr=conf_thr)
        lines = [
            f"{row['dataset']} {row['split']} {row['video_name']}",
            f"grade: {old_grade or '-'} -> {new_grade}",
            f"old reason: {old_reason or '-'}",
            f"new reason: {new_reason or '-'}",
            f"frame {t + 1}/{total_t}",
        ]
        _overlay_lines(canvas, lines)
        writer.write(canvas)
        t += 1
        fidx += 1

    cap.release()
    writer.release()
    return out_path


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


def _select_d_stratified(df: pd.DataFrame, n: int, per_reason: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    tmp = df.copy()
    tmp["reason_family"] = tmp["drop_reason"].fillna("").map(_reason_family)
    out = []
    used = set()
    for rf, part in tmp.groupby("reason_family"):
        k = min(per_reason, len(part))
        sel = part.sample(n=k, random_state=seed)
        out.append(sel)
        used.update(sel.index.tolist())
    if out:
        picked = pd.concat(out, axis=0)
    else:
        picked = tmp.iloc[0:0].copy()
    if len(picked) > n:
        return picked.sample(n=n, random_state=seed).copy()
    remain = n - len(picked)
    if remain > 0:
        left = tmp[~tmp.index.isin(list(used))]
        if len(left) > 0:
            extra = left.sample(n=min(remain, len(left)), random_state=seed)
            picked = pd.concat([picked, extra], axis=0)
    return picked


def _infer_legacy_on_sample(df_ab: pd.DataFrame, n_check: int, seed: int) -> pd.DataFrame:
    if len(df_ab) == 0:
        return df_ab.iloc[0:0].copy()
    sample = df_ab.sample(n=min(n_check, len(df_ab)), random_state=seed).copy()
    old_grade = []
    old_reason = []
    for _, row in sample.iterrows():
        out = audit_one(row, legacy_view_angle=True)
        old_grade.append(out.get("grade", ""))
        old_reason.append(out.get("drop_reason", ""))
    sample["old_grade"] = old_grade
    sample["old_drop_reason"] = old_reason
    return sample


def _render_group(df: pd.DataFrame, out_dir: str, tag: str, conf_thr: float) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    outs = []
    for _, row in df.iterrows():
        out_path = _render_case(row, out_dir=out_dir, tag=tag, conf_thr=conf_thr)
        item = row.to_dict()
        item["overlay_path"] = out_path or ""
        item["render_ok"] = bool(out_path)
        outs.append(item)
    return pd.DataFrame(outs)


def main():
    parser = argparse.ArgumentParser(description="基于已保存报告做分级变化可视化（抽样）")
    parser.add_argument("--new-report", type=str, required=True)
    parser.add_argument("--dataset", choices=["fitness_aqa", "llsp"], default="fitness_aqa")
    parser.add_argument("--action", choices=["OHP", "Squat"], default=None, help="仅 fitness_aqa 生效")
    parser.add_argument("--split", choices=["train", "valid", "test"], default=None)
    parser.add_argument("--n-legacy-check", type=int, default=500, help="从新口径A/B里抽样反算旧口径数量")
    parser.add_argument("--n-promoted", type=int, default=30)
    parser.add_argument("--n-d", type=int, default=30)
    parser.add_argument("--per-reason", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conf-thr", type=float, default=0.05)
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    if not os.path.exists(args.new_report):
        raise FileNotFoundError(f"new report 不存在: {args.new_report}")

    df = pd.read_csv(args.new_report)
    req = {"dataset", "split", "video_name", "npy_name", "grade", "drop_reason", "skel_path"}
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f"new report 缺少列: {miss}")

    df = _filter_scope(df, dataset=args.dataset, action=args.action, split=args.split)
    if len(df) == 0:
        print("[ERROR] 筛选后无样本。")
        return

    df_ab = df[df["grade"].isin(["A", "B"])].copy()
    df_d = df[df["grade"] == "D"].copy()

    infer = _infer_legacy_on_sample(df_ab, n_check=max(1, args.n_legacy_check), seed=args.seed)
    promoted = infer[infer["old_grade"] == "D"].copy()
    if len(promoted) > args.n_promoted:
        promoted = promoted.sample(n=args.n_promoted, random_state=args.seed).copy()

    d_sel = _select_d_stratified(df_d, n=max(0, args.n_d), per_reason=max(1, args.per_reason), seed=args.seed)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = args.out_dir.strip() or os.path.join(os.path.dirname(__file__), "vis_output_gpu", f"saved_transition_{ts}")
    os.makedirs(out_root, exist_ok=True)

    infer.to_csv(os.path.join(out_root, "legacy_infer_sample.csv"), index=False, encoding="utf-8-sig")
    promoted.to_csv(os.path.join(out_root, "promoted_infer_d_to_ab.csv"), index=False, encoding="utf-8-sig")
    df_d.to_csv(os.path.join(out_root, "current_d_all.csv"), index=False, encoding="utf-8-sig")
    d_sel.to_csv(os.path.join(out_root, "current_d_selected.csv"), index=False, encoding="utf-8-sig")

    reason_stat = (
        df_d.assign(reason_family=df_d["drop_reason"].fillna("").map(_reason_family))
        .groupby("reason_family")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    reason_stat.to_csv(os.path.join(out_root, "current_d_reason_family.csv"), index=False, encoding="utf-8-sig")

    if len(promoted) > 0:
        prom_out = _render_group(
            promoted,
            out_dir=os.path.join(out_root, "promoted_videos"),
            tag="promoted",
            conf_thr=args.conf_thr,
        )
        prom_out.to_csv(os.path.join(out_root, "promoted_render_log.csv"), index=False, encoding="utf-8-sig")
    else:
        print("[WARN] 抽样中未发现 old=D -> new=A/B 的样本，可提高 --n-legacy-check。")

    if len(d_sel) > 0:
        d_out = _render_group(
            d_sel,
            out_dir=os.path.join(out_root, "current_d_videos"),
            tag="currentD",
            conf_thr=args.conf_thr,
        )
        d_out.to_csv(os.path.join(out_root, "current_d_render_log.csv"), index=False, encoding="utf-8-sig")

    print("=" * 60)
    print(f"new report 样本: {len(df)}")
    print(f"当前 D: {len(df_d)}")
    print(f"legacy 抽样反算: {len(infer)}")
    print(f"推测 D->A/B: {len(promoted)}")
    print(f"当前 D 可视化样本: {len(d_sel)}")
    print("输出目录:", out_root)
    print("=" * 60)


if __name__ == "__main__":
    main()

