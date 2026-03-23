# -*- coding: utf-8 -*-
"""
phase0_scan_v2.py
V2 预扫描：计算全套质量指标，输出 quality_report_v2.csv + drop_log_v2.csv

用法:
    python phase0_scan_v2.py --dataset llsp
    python phase0_scan_v2.py --dataset fitness_aqa
    python phase0_scan_v2.py --dataset all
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
    check_video_basic,
    extract_skeleton_from_video,
    compute_valid_frame_ratio,
    compute_critical_joint_visible_ratio,
    compute_bone_len_cv,
    compute_impossible_angle_rate,
    compute_jerk_p95,
    compute_id_switch_count,
    compute_view_score,
    check_judgeability,
    grade_sample_v2,
)


ALL_ERROR_TYPES = ("KIE", "KFE", "ELS", "KEN")


# ============================================================
# 单视频 V2 扫描
# ============================================================
def _d_reason(T, vfr, cjv, ids, blcv, iar, jerk) -> str:
    """生成 D 级原因描述字符串。"""
    reasons = []
    if T   < cfg.D_MIN_FRAMES:       reasons.append(f"frames={T}<{cfg.D_MIN_FRAMES}")
    if vfr < cfg.D_MIN_VFR:          reasons.append(f"vfr={vfr:.2f}<{cfg.D_MIN_VFR}")
    if cjv < cfg.D_MIN_CJV:          reasons.append(f"cjv={cjv:.2f}<{cfg.D_MIN_CJV}")
    if ids > cfg.D_MAX_ID_SWITCH:    reasons.append(f"id_switch={ids}>{cfg.D_MAX_ID_SWITCH}")
    if blcv > cfg.D_MAX_BONE_CV:     reasons.append(f"bone_cv={blcv:.3f}>{cfg.D_MAX_BONE_CV}")
    if iar > cfg.D_MAX_IMP_ANGLE:    reasons.append(f"imp_angle={iar:.3f}>{cfg.D_MAX_IMP_ANGLE}")
    if jerk > cfg.D_MAX_JERK:        reasons.append(f"jerk={jerk:.1f}>{cfg.D_MAX_JERK}")
    return "; ".join(reasons)


def _judge_one_error_type(visibility: np.ndarray, view: dict,
                          error_type: str) -> tuple:
    """
    单错误类型可判定性检查（含视角约束）。
    返回: (ok: bool, reason: str)
    """
    j = check_judgeability(visibility, error_type, cfg.INTERP_VIS_THRESH)
    ok = bool(j["judgeable"])
    reason = j.get("reason", "")

    # 视角约束
    if error_type == "KIE" and view["front"] < cfg.FRONT_SCORE_MIN:
        ok = False
        reason = f"unjudgeable_kie: front_score={view['front']:.2f}<{cfg.FRONT_SCORE_MIN}"
    elif error_type == "KFE" and view["side"] < cfg.SIDE_SCORE_MIN:
        ok = False
        reason = f"unjudgeable_kfe: side_score={view['side']:.2f}<{cfg.SIDE_SCORE_MIN}"

    return ok, reason


def scan_one_v2(video_path: str, dataset: str, split: str,
               error_types: list = None) -> dict:
    """
    对单个视频执行完整 V2 扫描。
    error_types: 该样本涉及的错误类型列表，如 ['KIE', 'KFE']，用于可判定性检查。
    """
    stem = os.path.splitext(os.path.basename(video_path))[0]
    base = {
        "video_path":  video_path,
        "video_name":  os.path.basename(video_path),
        "npy_name":    stem + ".npy",
        "dataset":     dataset,
        "split":       split,
        "judgeability_note": "",
        "unjudgeable_types": "",
    }
    for et in ALL_ERROR_TYPES:
        base[f"judgeable_{et.lower()}"] = np.nan

    # 1. 基础检查
    basic = check_video_basic(video_path,
                              min_fps=cfg.MIN_FPS,
                              min_w=cfg.MIN_WIDTH,
                              min_h=cfg.MIN_HEIGHT)
    base["total_frames"] = basic["total_frames"]
    base["fps"]          = basic["fps"]
    base["width"]        = basic["width"]
    base["height"]       = basic["height"]

    if not basic["ok"]:
        base.update({
            "grade": "D", "drop_reason": "basic_check_failed",
            "valid_frame_ratio": 0.0, "critical_joint_vis": 0.0,
            "id_switch_count": 0, "bone_len_cv": 0.0,
            "impossible_angle_rate": 0.0, "jerk_p95": 0.0,
            "front_score": 0.0, "side_score": 0.0, "actual_fps": 0.0,
        })
        return base

    # 2. 提取骨架（complexity=1 加速扫描，正式提取再用 2）
    try:
        skeleton, visibility, actual_fps = extract_skeleton_from_video(
            video_path,
            target_fps=cfg.TARGET_FPS,
            model_complexity=1,
            min_det_conf=0.5,
            min_trk_conf=0.5,
        )
    except Exception as e:
        base.update({
            "grade": "D", "drop_reason": f"extract_error: {e}",
            "valid_frame_ratio": 0.0, "critical_joint_vis": 0.0,
            "id_switch_count": 0, "bone_len_cv": 0.0,
            "impossible_angle_rate": 0.0, "jerk_p95": 0.0,
            "front_score": 0.0, "side_score": 0.0, "actual_fps": 0.0,
        })
        return base

    T = len(skeleton)
    base["total_frames"] = T
    base["actual_fps"]   = round(actual_fps, 2)

    # 3. 计算 V2 指标
    vfr  = compute_valid_frame_ratio(visibility, cfg.INTERP_VIS_THRESH)
    cjv  = compute_critical_joint_visible_ratio(visibility, cfg.INTERP_VIS_THRESH)
    blcv = compute_bone_len_cv(skeleton)
    iar  = compute_impossible_angle_rate(skeleton, visibility, cfg.INTERP_VIS_THRESH)
    jerk = compute_jerk_p95(
        skeleton, actual_fps,
        visibility=visibility,
        vis_thresh=cfg.INTERP_VIS_THRESH,
    )
    ids  = compute_id_switch_count(skeleton, visibility, cfg.INTERP_VIS_THRESH)
    view = compute_view_score(skeleton, visibility, cfg.INTERP_VIS_THRESH)

    base.update({
        "valid_frame_ratio":     round(vfr,  4),
        "critical_joint_vis":    round(cjv,  4),
        "bone_len_cv":           round(blcv, 4),
        "impossible_angle_rate": round(iar,  4),
        "jerk_p95":              round(jerk, 2),
        "id_switch_count":       ids,
        "front_score":           view["front"],
        "side_score":            view["side"],
    })

    # 4. V2 分级
    grade = grade_sample_v2(
        total_frames=T,
        valid_frame_ratio=vfr,
        critical_joint_vis=cjv,
        id_switch_count=ids,
        bone_len_cv=blcv,
        impossible_angle_rate=iar,
        jerk_p95=jerk,
        d_min_frames=cfg.D_MIN_FRAMES,
        d_min_vfr=cfg.D_MIN_VFR,
        d_min_cjv=cfg.D_MIN_CJV,
        d_max_id_switch=cfg.D_MAX_ID_SWITCH,
        d_max_bone_cv=cfg.D_MAX_BONE_CV,
        d_max_imp_angle=cfg.D_MAX_IMP_ANGLE,
        d_max_jerk=cfg.D_MAX_JERK,
        a_min_vfr=cfg.A_MIN_VFR,
        a_min_cjv=cfg.A_MIN_CJV,
        a_max_bone_cv=cfg.A_MAX_BONE_CV,
        a_max_imp_angle=cfg.A_MAX_IMP_ANGLE,
        b_min_vfr=cfg.B_MIN_VFR,
        b_min_cjv=cfg.B_MIN_CJV,
    )
    base["grade"] = grade

    # 5. 可判定性检查（非 D 级才检查）
    judge_results = {}
    judge_fail_reasons = []
    if grade != "D" and error_types:
        for et in (error_types or []):
            ok, reason = _judge_one_error_type(visibility, view, et)
            judge_results[et] = ok
            if not ok and reason:
                judge_fail_reasons.append(reason)

    for et, ok in judge_results.items():
        base[f"judgeable_{et.lower()}"] = bool(ok)

    if judge_results:
        failed_types = [et for et, ok in judge_results.items() if not ok]
        base["unjudgeable_types"] = ",".join(failed_types)
        base["judgeability_note"] = "; ".join(judge_fail_reasons)

    # 规则：
    # 1) 先执行质量硬阈值 D（与 V2 文档一致）
    # 2) 再执行可判定性：若该样本关联的所有错误类型都不可判定 -> D
    #    若至少一个类型可判定，则保留（并记录不可判定类型，供后续按任务筛选）
    if grade == "D":
        base["drop_reason"] = _d_reason(T, vfr, cjv, ids, blcv, iar, jerk)
    elif judge_results and not any(judge_results.values()):
        base["grade"] = "D"
        base["drop_reason"] = (
            "unjudgeable_all_error_types: "
            + ("; ".join(judge_fail_reasons) if judge_fail_reasons else "unknown")
        )
    else:
        base["drop_reason"] = ""

    return base


# ============================================================
# 批量扫描
# ============================================================
def run_scan_v2(items: list, report_path: str, drop_log_path: str):
    """
    items: list of (video_path, dataset, split, error_types)
    """
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    results = []
    print(f"  共 {len(items)} 个视频，开始 V2 扫描...")
    for video_path, dataset, split, error_types in tqdm(items, ncols=80):
        row = scan_one_v2(video_path, dataset, split, error_types)
        results.append(row)

    df = pd.DataFrame(results)
    df.to_csv(report_path, index=False, encoding="utf-8-sig")

    # drop_log：只保留 D 级
    drop_df = df[df["grade"] == "D"][
        ["video_name", "npy_name", "dataset", "split", "drop_reason"]
    ].copy()
    drop_df.to_csv(drop_log_path, index=False, encoding="utf-8-sig")

    # 汇总打印
    total = len(df)
    print(f"\n{'='*50}")
    for g in ["A", "B", "C", "D"]:
        n = (df["grade"] == g).sum()
        print(f"  {g} 级: {n:4d} / {total}  ({n/total*100:.1f}%)")
    print(f"{'='*50}")
    print(f"  质量报告: {report_path}")
    print(f"  剔除日志: {drop_log_path}")
    return df


# ============================================================
# LLSP 收集视频
# ============================================================
def collect_llsp_items() -> list:
    items = []
    for split, vdir in cfg.LLSP_VIDEO_DIRS.items():
        if not os.path.isdir(vdir):
            print(f"[WARN] 目录不存在: {vdir}")
            continue
        for fname in os.listdir(vdir):
            if fname.lower().endswith(".mp4"):
                # LLSP 是计数任务，无特定错误类型可判定性检查
                items.append((os.path.join(vdir, fname), "LLSP", split, []))
    return items


# ============================================================
# Fitness-AQA 收集视频
# ============================================================
def collect_faqa_items() -> list:
    items = []
    for action, video_dir, splits_dir, error_types in [
        ("OHP",   cfg.FAQA_OHP_VIDEO_DIR, cfg.FAQA_OHP_SPLITS_DIR, ["ELS", "KEN"]),
        ("Squat", cfg.FAQA_SQ_VIDEO_DIR,  cfg.FAQA_SQ_SPLITS_DIR,  ["KIE", "KFE"]),
    ]:
        if not os.path.isdir(video_dir):
            print(f"[WARN] 目录不存在: {video_dir}")
            continue

        # 读取官方 split
        split_map = {}
        for sp, fname in [("train", "train_keys.json"),
                          ("valid", "val_keys.json"),
                          ("test",  "test_keys.json")]:
            fpath = os.path.join(splits_dir, fname)
            if os.path.exists(fpath):
                with open(fpath) as f:
                    for k in json.load(f):
                        split_map[str(k)] = sp

        for fname in os.listdir(video_dir):
            if not fname.lower().endswith(".mp4"):
                continue
            stem  = os.path.splitext(fname)[0]
            split = split_map.get(stem, "train")
            items.append((
                os.path.join(video_dir, fname),
                f"FitnessAQA_{action}",
                split,
                error_types,
            ))
    return items


# ============================================================
# 入口
# ============================================================
def scan_llsp_v2():
    print("\n[LLSP V2] 开始预扫描...")
    items = collect_llsp_items()
    run_scan_v2(items, cfg.LLSP_REPORT_V2, cfg.LLSP_DROP_LOG_V2)


def scan_faqa_v2():
    print("\n[Fitness-AQA V2] 开始预扫描...")
    items = collect_faqa_items()
    run_scan_v2(items, cfg.FAQA_REPORT_V2, cfg.FAQA_DROP_LOG_V2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 0 V2: 视频质量预扫描")
    parser.add_argument("--dataset", choices=["llsp", "fitness_aqa", "all"],
                        default="all")
    args = parser.parse_args()

    if args.dataset in ("llsp", "all"):
        scan_llsp_v2()
    if args.dataset in ("fitness_aqa", "all"):
        scan_faqa_v2()

    print("\n[Phase 0 V2] 完成。请查看报告后再执行 phase1_extract_v2.py")
