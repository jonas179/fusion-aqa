"""
datasets/llsp/build_annotation.py
从 LLSP 原始 CSV 标注 + 质量报告，生成骨架数据集的标注 CSV。

格式与 FitnessRep fine-grained 完全对齐：
    index, type, name, count, L1, L2, ..., L300

处理逻辑：
1. .mp4 -> .npy 文件名替换
2. 过滤 C 级（质量报告）且骨架文件实际存在的样本
3. 若做了 FPS 降采样，帧号同步缩放（scale = actual_fps / src_fps）

用法:
    python datasets/llsp/build_annotation.py
"""
import os
import sys
import math

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config as cfg


def scale_frame_idx(val, scale: float):
    """按帧率缩放比例换算帧号，空值保持空。"""
    if pd.isna(val) or val == "":
        return val
    try:
        return int(math.floor(float(val) * scale))
    except (ValueError, TypeError):
        return val


def build_llsp_annotation(split: str):
    src_csv = cfg.LLSP_ANNO_DIRS[split]
    out_dir = os.path.join(cfg.LLSP_ANNO_OUT, "fine-grained")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"{split}.csv")

    if not os.path.exists(src_csv):
        print(f"[WARN] 原始标注不存在: {src_csv}")
        return

    df = pd.read_csv(src_csv, index_col=0)

    # ---- 构建有效 stem 集合（一次性读取报告，不在循环内重复读）----
    skel_dir = cfg.LLSP_SKEL_DIRS[split]
    valid_stems = None
    src_fps_map  = {}   # {npy_name: src_fps}
    actual_fps_map = {} # {npy_name: actual_fps after downsampling}

    if os.path.exists(cfg.LLSP_REPORT):
        qrep = pd.read_csv(cfg.LLSP_REPORT)
        qrep_split = qrep[
            (qrep["grade"].isin(["A", "B"])) &
            (qrep["split"] == split)
        ]
        # 质量报告中的 fps 是视频原始帧率
        for _, row in qrep_split.iterrows():
            npy_name = str(row["npy_name"])
            # 双重验证：骨架文件必须实际存在
            if os.path.exists(os.path.join(skel_dir, npy_name)):
                src_fps_map[npy_name] = float(row.get("fps") or 30.0)
        valid_stems = set(src_fps_map.keys())
    else:
        print("[WARN] 未找到质量报告，不过滤样本")

    # 读取提取报告获取降采样后的实际 fps（一次性）
    extract_report_path = cfg.LLSP_REPORT.replace("quality_report", "extract_report")
    if os.path.exists(extract_report_path):
        erep = pd.read_csv(extract_report_path)
        for _, row in erep.iterrows():
            npy_name = str(row.get("npy_name", ""))
            fps_val  = row.get("fps")
            if npy_name and fps_val:
                actual_fps_map[npy_name] = float(fps_val)

    # ---- .mp4 -> .npy ----
    df["name"] = df["name"].str.replace(".mp4", ".npy", regex=False)

    # ---- 过滤 ----
    if valid_stems is not None:
        before = len(df)
        df = df[df["name"].isin(valid_stems)].copy()
        print(f"  [{split}] 过滤后: {len(df)}/{before} 个样本"
              f"（丢弃 {before - len(df)} 个 C级/骨架缺失）")

    # 过滤 count 为空的行（原始标注缺失/损坏）
    before_count = len(df)
    df = df[df["count"].notna() & (df["count"] != "")].copy()
    if len(df) < before_count:
        print(f"  [{split}] 额外丢弃 {before_count - len(df)} 个 count 缺失的样本")

    # ---- 帧号缩放 ----
    label_cols = [c for c in df.columns if c.startswith("L")]
    if cfg.TARGET_FPS is not None and label_cols:
        rows_scaled = []
        for _, row in df.iterrows():
            npy = row["name"]
            src_fps    = src_fps_map.get(npy, cfg.TARGET_FPS)
            actual_fps = actual_fps_map.get(npy, cfg.TARGET_FPS)
            # scale = 降采样后帧数 / 原始帧数 = actual_fps / src_fps
            scale = (actual_fps / src_fps) if src_fps > 0 else 1.0
            if abs(scale - 1.0) < 1e-4:
                rows_scaled.append(row)
                continue
            new_row = row.copy()
            for col in label_cols:
                new_row[col] = scale_frame_idx(row[col], scale)
            rows_scaled.append(new_row)
        df = pd.DataFrame(rows_scaled)

    df = df.reset_index(drop=True)
    df.to_csv(out_csv, index=True, encoding="utf-8-sig")
    print(f"  [{split}] fine-grained 标注已保存: {out_csv}")


def build_llsp_single_frame(split: str):
    """
    生成 single-frame 格式标注（每次动作的中间帧 M1/M2/...）。
    中间帧 = (L_start + L_end) / 2 取整。
    必须在 build_llsp_annotation 之后调用。
    """
    fg_csv = os.path.join(cfg.LLSP_ANNO_OUT, "fine-grained", f"{split}.csv")
    if not os.path.exists(fg_csv):
        print(f"[WARN] 请先生成 fine-grained 标注: {fg_csv}")
        return

    out_dir = os.path.join(cfg.LLSP_ANNO_OUT, "single-frame")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"{split}.csv")

    df = pd.read_csv(fg_csv, index_col=0)
    # 过滤 count 为空的行（原始标注缺失）
    df = df[df["count"].notna() & (df["count"] != "")].copy()
    rows = []
    for _, row in df.iterrows():
        count = int(row["count"])
        mid_frames = {}
        for i in range(1, count + 1):
            l_start = row.get(f"L{2*i-1}")
            l_end   = row.get(f"L{2*i}")
            if pd.notna(l_start) and pd.notna(l_end):
                mid = int((float(l_start) + float(l_end)) / 2)
            elif pd.notna(l_start):
                mid = int(float(l_start))
            else:
                mid = ""
            mid_frames[f"M{i}"] = mid
        base = {"type": row["type"], "name": row["name"], "count": count}
        base.update(mid_frames)
        rows.append(base)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=True, encoding="utf-8-sig")
    print(f"  [{split}] single-frame 标注已保存: {out_csv}")


if __name__ == "__main__":
    print("[LLSP] 生成标注文件...")
    for sp in ["train", "valid", "test"]:
        build_llsp_annotation(sp)
        build_llsp_single_frame(sp)
    print("[LLSP] 标注生成完成。")
