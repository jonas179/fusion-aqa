# -*- coding: utf-8 -*-
"""
phase4_audit_gpu_v2.py
基于 GPU 提取得到的骨架文件，执行 V2 质量审计并产出：
1) quality_report_v2.csv
2) drop_log_v2.csv
3) train_keep_v2.csv / val_keep_v2.csv / test_keep_v2.csv

用法：
    python phase4_audit_gpu_v2.py --dataset fitness_aqa
    python phase4_audit_gpu_v2.py --dataset llsp
    python phase4_audit_gpu_v2.py --dataset all
"""
import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
import config_v2 as cfg_v2
import config_gpu as cfg_gpu
from utils.skeleton import (
    check_judgeability,
    compute_bone_len_cv,
    compute_critical_joint_visible_ratio,
    compute_id_switch_count,
    compute_impossible_angle_rate,
    compute_jerk_p95,
    compute_valid_frame_ratio,
    compute_view_score,
    grade_sample_v2,
)


ALL_ERROR_TYPES = ("KIE", "KFE", "ELS", "KEN")
LEGACY_JOINT_ANGLE_RANGE = {
    (11, 13, 15): (0, 175),
    (12, 14, 16): (0, 175),
    (13, 11, 23): (0, 180),
    (14, 12, 24): (0, 180),
    (11, 23, 25): (50, 180),
    (12, 24, 26): (50, 180),
    (23, 25, 27): (0, 175),
    (24, 26, 28): (0, 175),
    (25, 27, 29): (0, 180),
    (26, 28, 30): (0, 180),
}


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    n1 = np.linalg.norm(ba)
    n2 = np.linalg.norm(bc)
    if n1 < 1e-6 or n2 < 1e-6:
        return -1.0
    cos_a = np.clip(np.dot(ba, bc) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def compute_impossible_angle_rate_legacy(
    skeleton: np.ndarray,
    visibility: np.ndarray,
    vis_thresh: float = 0.3,
) -> float:
    T = skeleton.shape[0]
    impossible_count = 0
    total_count = 0
    for triple, (lo, hi) in LEGACY_JOINT_ANGLE_RANGE.items():
        a_idx, b_idx, c_idx = triple
        for t in range(T):
            if (
                visibility[t, a_idx] < vis_thresh
                or visibility[t, b_idx] < vis_thresh
                or visibility[t, c_idx] < vis_thresh
            ):
                continue
            total_count += 1
            ang = _angle_deg(
                skeleton[t, a_idx, :3],
                skeleton[t, b_idx, :3],
                skeleton[t, c_idx, :3],
            )
            if ang < 0:
                continue
            if ang < lo or ang > hi:
                impossible_count += 1
    return float(impossible_count / total_count) if total_count > 0 else 0.0


def compute_view_score_legacy(
    skeleton: np.ndarray,
    visibility: np.ndarray,
    vis_thresh: float = 0.3,
) -> Dict[str, float]:
    T = skeleton.shape[0]
    front_scores = []
    side_scores = []
    left_chain = [11, 23, 25, 27]
    right_chain = [12, 24, 26, 28]

    for t in range(T):
        vis_t = visibility[t]
        skel_t = skeleton[t]
        left_ok = (vis_t[left_chain] >= vis_thresh).all()
        right_ok = (vis_t[right_chain] >= vis_thresh).all()
        if not (left_ok or right_ok):
            continue

        if left_ok and right_ok:
            shoulder_dx = abs(skel_t[11, 0] - skel_t[12, 0])
            hip_dx = abs(skel_t[23, 0] - skel_t[24, 0])
            sym = (shoulder_dx + hip_dx) / 2.0
            front_scores.append(min(sym / 0.15, 1.0))
            side_scores.append(max(0.0, 1.0 - sym / 0.15))
        elif left_ok ^ right_ok:
            side_scores.append(0.8)
            front_scores.append(0.2)

    front = float(np.mean(front_scores)) if front_scores else 0.0
    side = float(np.mean(side_scores)) if side_scores else 0.0
    return {"front": round(front, 4), "side": round(side, 4)}


def _with_suffix(path: str, suffix: str) -> str:
    if not suffix:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}_{suffix}{ext}"


def _sanitize_run_tag(run_tag: Optional[str]) -> str:
    if run_tag is None:
        return ""
    s = str(run_tag).strip()
    if not s:
        return ""
    bad = '<>:"/\\|?*'
    for ch in bad:
        s = s.replace(ch, "_")
    return s


def build_audit_layout(run_tag: Optional[str]) -> Dict[str, object]:
    """
    构建审计输入输出路径布局。
    - run_tag 为空：保持历史默认路径。
    - run_tag 非空：读取/写入 skeleton_gpu/runs/<run_tag>/ 下对应文件。
    """
    tag = _sanitize_run_tag(run_tag)
    if not tag:
        return {
            "llsp_extract_report": cfg_gpu.LLSP_EXTRACT_REPORT_GPU,
            "llsp_quality_report": cfg_gpu.LLSP_QUALITY_REPORT_V2_GPU,
            "llsp_drop_log": cfg_gpu.LLSP_DROP_LOG_V2_GPU,
            "llsp_keep_train": cfg_gpu.LLSP_KEEP_TRAIN_V2_GPU,
            "llsp_keep_val": cfg_gpu.LLSP_KEEP_VALID_V2_GPU,
            "llsp_keep_test": cfg_gpu.LLSP_KEEP_TEST_V2_GPU,
            "llsp_skel": cfg_gpu.LLSP_SKEL_GPU,
            "faqa_extract_report": cfg_gpu.FAQA_EXTRACT_REPORT_GPU,
            "faqa_quality_report": cfg_gpu.FAQA_QUALITY_REPORT_V2_GPU,
            "faqa_drop_log": cfg_gpu.FAQA_DROP_LOG_V2_GPU,
            "faqa_keep_train": cfg_gpu.FAQA_KEEP_TRAIN_V2_GPU,
            "faqa_keep_val": cfg_gpu.FAQA_KEEP_VALID_V2_GPU,
            "faqa_keep_test": cfg_gpu.FAQA_KEEP_TEST_V2_GPU,
            "faqa_skel": cfg_gpu.FAQA_SKEL_GPU,
            "run_tag": "",
        }

    root = os.path.join(cfg_gpu.DATA_ROOT_GPU, "runs", tag)
    llsp_out = os.path.join(root, "LLSP")
    llsp_skel = {
        "train": os.path.join(llsp_out, "train"),
        "valid": os.path.join(llsp_out, "valid"),
        "test": os.path.join(llsp_out, "test"),
    }
    faqa_out = os.path.join(root, "FitnessAQA")
    faqa_skel = {
        "OHP": {
            "train": os.path.join(faqa_out, "OHP", "train"),
            "valid": os.path.join(faqa_out, "OHP", "valid"),
            "test": os.path.join(faqa_out, "OHP", "test"),
        },
        "Squat": {
            "train": os.path.join(faqa_out, "Squat", "train"),
            "valid": os.path.join(faqa_out, "Squat", "valid"),
            "test": os.path.join(faqa_out, "Squat", "test"),
        },
    }
    return {
        "llsp_extract_report": os.path.join(llsp_out, "extract_report_gpu.csv"),
        "llsp_quality_report": os.path.join(llsp_out, "quality_report_v2.csv"),
        "llsp_drop_log": os.path.join(llsp_out, "drop_log_v2.csv"),
        "llsp_keep_train": os.path.join(llsp_out, "train_keep_v2.csv"),
        "llsp_keep_val": os.path.join(llsp_out, "val_keep_v2.csv"),
        "llsp_keep_test": os.path.join(llsp_out, "test_keep_v2.csv"),
        "llsp_skel": llsp_skel,
        "faqa_extract_report": os.path.join(faqa_out, "extract_report_gpu.csv"),
        "faqa_quality_report": os.path.join(faqa_out, "quality_report_v2.csv"),
        "faqa_drop_log": os.path.join(faqa_out, "drop_log_v2.csv"),
        "faqa_keep_train": os.path.join(faqa_out, "train_keep_v2.csv"),
        "faqa_keep_val": os.path.join(faqa_out, "val_keep_v2.csv"),
        "faqa_keep_test": os.path.join(faqa_out, "test_keep_v2.csv"),
        "faqa_skel": faqa_skel,
        "run_tag": tag,
    }


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(text).strip() + "\n")


def record_latest_audit_outputs(
    dataset_key: str,
    quality_report_path: str,
    extract_report_path: str,
) -> None:
    """
    记录最近一次审计输出文件路径，供 analyze_* 默认读取，避免 suffix/默认文件混读。
    """
    if not os.path.exists(quality_report_path):
        return
    root = cfg_gpu.DATA_ROOT_GPU
    try:
        _write_text(os.path.join(root, f"_latest_quality_report_{dataset_key}.txt"), quality_report_path)
        _write_text(os.path.join(root, f"_latest_extract_report_{dataset_key}.txt"), extract_report_path)
    except Exception as e:
        print(f"[WARN] failed to record latest audit markers ({dataset_key}): {e}")


def _latest_tag_marker_paths(dataset: str) -> List[str]:
    runs_root = os.path.join(cfg_gpu.DATA_ROOT_GPU, "runs")
    if dataset == "fitness_aqa":
        return [
            os.path.join(runs_root, "_latest_run_tag_fitness_aqa.txt"),
            os.path.join(runs_root, "_latest_run_tag.txt"),
        ]
    if dataset == "llsp":
        return [
            os.path.join(runs_root, "_latest_run_tag_llsp.txt"),
            os.path.join(runs_root, "_latest_run_tag.txt"),
        ]
    return [os.path.join(runs_root, "_latest_run_tag.txt")]


def _is_run_tag_usable(tag: str, dataset: str) -> bool:
    if not tag:
        return False
    layout = build_audit_layout(tag)
    if dataset == "fitness_aqa":
        return os.path.exists(layout["faqa_extract_report"])
    if dataset == "llsp":
        return os.path.exists(layout["llsp_extract_report"])
    return os.path.exists(layout["faqa_extract_report"]) and os.path.exists(layout["llsp_extract_report"])


def _scan_latest_run_tag(dataset: str) -> str:
    runs_root = os.path.join(cfg_gpu.DATA_ROOT_GPU, "runs")
    if not os.path.isdir(runs_root):
        return ""
    candidates: List[Tuple[float, str]] = []
    for name in os.listdir(runs_root):
        p = os.path.join(runs_root, name)
        if not os.path.isdir(p):
            continue
        if not _is_run_tag_usable(name, dataset):
            continue
        try:
            candidates.append((os.path.getmtime(p), name))
        except Exception:
            continue
    if not candidates:
        return ""
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def resolve_audit_run_tag(run_tag: Optional[str], dataset: str, legacy_overwrite: bool) -> Tuple[str, str]:
    """
    返回 (effective_tag, source)
    source: manual / marker / scan / legacy
    """
    tag = _sanitize_run_tag(run_tag)
    if tag:
        return tag, "manual"
    if legacy_overwrite:
        return "", "legacy"

    for p in _latest_tag_marker_paths(dataset):
        t = _sanitize_run_tag(_read_text(p))
        if _is_run_tag_usable(t, dataset):
            return t, "marker"

    t = _scan_latest_run_tag(dataset)
    if t:
        return t, "scan"
    return "", "legacy"


def dataset_error_types(dataset_name: str) -> List[str]:
    if dataset_name == "FitnessAQA_Squat":
        return ["KIE", "KFE"]
    if dataset_name == "FitnessAQA_OHP":
        return ["ELS", "KEN"]
    return []


def d_reason(T: int, vfr: float, cjv: float, ids: int, blcv: float, iar: float, jerk: float) -> str:
    reasons = []
    if T < cfg_v2.D_MIN_FRAMES:
        reasons.append(f"frames={T}<{cfg_v2.D_MIN_FRAMES}")
    if vfr < cfg_v2.D_MIN_VFR:
        reasons.append(f"vfr={vfr:.2f}<{cfg_v2.D_MIN_VFR}")
    if cjv < cfg_v2.D_MIN_CJV:
        reasons.append(f"cjv={cjv:.2f}<{cfg_v2.D_MIN_CJV}")
    if ids > cfg_v2.D_MAX_ID_SWITCH:
        reasons.append(f"id_switch={ids}>{cfg_v2.D_MAX_ID_SWITCH}")
    if blcv > cfg_v2.D_MAX_BONE_CV:
        reasons.append(f"bone_cv={blcv:.3f}>{cfg_v2.D_MAX_BONE_CV}")
    if iar > cfg_v2.D_MAX_IMP_ANGLE:
        reasons.append(f"imp_angle={iar:.3f}>{cfg_v2.D_MAX_IMP_ANGLE}")
    if jerk > cfg_v2.D_MAX_JERK:
        reasons.append(f"jerk={jerk:.1f}>{cfg_v2.D_MAX_JERK}")
    return "; ".join(reasons)


def judge_one_error_type(visibility: np.ndarray, view: dict, error_type: str) -> Tuple[bool, str]:
    j = check_judgeability(visibility, error_type, cfg_v2.INTERP_VIS_THRESH)
    ok = bool(j["judgeable"])
    reason = j.get("reason", "")

    if error_type == "KIE" and view["front"] < cfg_v2.FRONT_SCORE_MIN:
        ok = False
        reason = f"unjudgeable_kie: front_score={view['front']:.2f}<{cfg_v2.FRONT_SCORE_MIN}"
    elif error_type == "KFE" and view["side"] < cfg_v2.SIDE_SCORE_MIN:
        ok = False
        reason = f"unjudgeable_kfe: side_score={view['side']:.2f}<{cfg_v2.SIDE_SCORE_MIN}"

    return ok, reason


def resolve_paths(
    row: pd.Series,
    llsp_skel_dirs: Dict[str, str],
    faqa_skel_dirs: Dict[str, Dict[str, str]],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    dataset = str(row.get("dataset", ""))
    split = str(row.get("split", "train"))
    npy_name = str(row.get("npy_name", ""))
    stem = npy_name.replace(".npy", "")

    if dataset == "LLSP":
        skel_dir = llsp_skel_dirs.get(split, "")
    elif dataset == "FitnessAQA_OHP":
        skel_dir = faqa_skel_dirs["OHP"].get(split, "")
    elif dataset == "FitnessAQA_Squat":
        skel_dir = faqa_skel_dirs["Squat"].get(split, "")
    else:
        return None, None, None

    skel_path = os.path.join(skel_dir, stem + ".npy")
    conf_path = os.path.join(skel_dir, stem + "_conf.npy")
    mask_path = os.path.join(skel_dir, stem + "_mask.npy")
    return skel_path, conf_path, mask_path


def load_one_sample(skel_path: str, conf_path: str, mask_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    skeleton = np.load(skel_path)
    if os.path.exists(conf_path):
        conf = np.load(conf_path)
    elif os.path.exists(mask_path):
        conf = np.load(mask_path).astype(np.float32)
    else:
        conf = np.ones((len(skeleton), skeleton.shape[1]), dtype=np.float32)

    if os.path.exists(mask_path):
        mask = np.load(mask_path).astype(bool)
    else:
        mask = conf >= cfg_v2.INTERP_VIS_THRESH
    return skeleton, conf.astype(np.float32), mask


def audit_one(
    row: pd.Series,
    llsp_skel_dirs: Dict[str, str],
    faqa_skel_dirs: Dict[str, Dict[str, str]],
    legacy_view_angle: bool = False,
) -> Dict:
    out = {
        "video_name": str(row.get("video_name", "")),
        "npy_name": str(row.get("npy_name", "")),
        "dataset": str(row.get("dataset", "")),
        "split": str(row.get("split", "")),
        "extract_status": str(row.get("status", "")),
        "grade": "D",
        "drop_reason": "",
        "judgeability_note": "",
        "unjudgeable_types": "",
    }
    for et in ALL_ERROR_TYPES:
        out[f"judgeable_{et.lower()}"] = np.nan

    skel_path, conf_path, mask_path = resolve_paths(
        row,
        llsp_skel_dirs=llsp_skel_dirs,
        faqa_skel_dirs=faqa_skel_dirs,
    )
    out["skel_path"] = skel_path or ""
    out["conf_path"] = conf_path or ""
    out["mask_path"] = mask_path or ""

    if not skel_path or not os.path.exists(skel_path):
        out["drop_reason"] = "missing_skeleton_file"
        return out

    try:
        skeleton, conf, _mask = load_one_sample(skel_path, conf_path, mask_path)
    except Exception as e:
        out["drop_reason"] = f"load_error: {e}"
        return out

    T = int(len(skeleton))
    actual_fps = float(row.get("fps", cfg_gpu.TARGET_FPS_GPU or 30.0) or (cfg_gpu.TARGET_FPS_GPU or 30.0))
    if actual_fps <= 0:
        actual_fps = 30.0

    vfr = compute_valid_frame_ratio(conf, cfg_v2.INTERP_VIS_THRESH)
    cjv = compute_critical_joint_visible_ratio(conf, cfg_v2.INTERP_VIS_THRESH)
    blcv = compute_bone_len_cv(skeleton)
    if legacy_view_angle:
        iar = compute_impossible_angle_rate_legacy(skeleton, conf, cfg_v2.INTERP_VIS_THRESH)
        view = compute_view_score_legacy(skeleton, conf, cfg_v2.INTERP_VIS_THRESH)
    else:
        iar = compute_impossible_angle_rate(skeleton, conf, cfg_v2.INTERP_VIS_THRESH)
        view = compute_view_score(skeleton, conf, cfg_v2.INTERP_VIS_THRESH)
    jerk = compute_jerk_p95(skeleton, actual_fps, visibility=conf, vis_thresh=cfg_v2.INTERP_VIS_THRESH)
    ids = compute_id_switch_count(skeleton, conf, cfg_v2.INTERP_VIS_THRESH)

    out.update({
        "total_frames": T,
        "actual_fps": round(actual_fps, 2),
        "valid_frame_ratio": round(vfr, 4),
        "critical_joint_visible_ratio": round(cjv, 4),
        "id_switch_count": int(ids),
        "bone_len_cv": round(blcv, 4),
        "impossible_angle_rate": round(iar, 4),
        "jerk_p95_norm": round(jerk, 2),
        "front_view_score": view["front"],
        "side_view_score": view["side"],
    })

    grade = grade_sample_v2(
        total_frames=T,
        valid_frame_ratio=vfr,
        critical_joint_vis=cjv,
        id_switch_count=ids,
        bone_len_cv=blcv,
        impossible_angle_rate=iar,
        jerk_p95=jerk,
        d_min_frames=cfg_v2.D_MIN_FRAMES,
        d_min_vfr=cfg_v2.D_MIN_VFR,
        d_min_cjv=cfg_v2.D_MIN_CJV,
        d_max_id_switch=cfg_v2.D_MAX_ID_SWITCH,
        d_max_bone_cv=cfg_v2.D_MAX_BONE_CV,
        d_max_imp_angle=cfg_v2.D_MAX_IMP_ANGLE,
        d_max_jerk=cfg_v2.D_MAX_JERK,
        a_min_vfr=cfg_v2.A_MIN_VFR,
        a_min_cjv=cfg_v2.A_MIN_CJV,
        a_max_bone_cv=cfg_v2.A_MAX_BONE_CV,
        a_max_imp_angle=cfg_v2.A_MAX_IMP_ANGLE,
        b_min_vfr=cfg_v2.B_MIN_VFR,
        b_min_cjv=cfg_v2.B_MIN_CJV,
    )
    out["grade"] = grade

    # 可判定性
    error_types = dataset_error_types(out["dataset"])
    judge_results: Dict[str, bool] = {}
    judge_fail_reasons: List[str] = []
    if grade != "D" and error_types:
        for et in error_types:
            ok, reason = judge_one_error_type(conf, view, et)
            judge_results[et] = ok
            if not ok and reason:
                judge_fail_reasons.append(reason)

    for et, ok in judge_results.items():
        out[f"judgeable_{et.lower()}"] = bool(ok)
    if judge_results:
        failed_types = [et for et, ok in judge_results.items() if not ok]
        out["unjudgeable_types"] = ",".join(failed_types)
        out["judgeability_note"] = "; ".join(judge_fail_reasons)

    if grade == "D":
        out["drop_reason"] = d_reason(T, vfr, cjv, ids, blcv, iar, jerk)
    elif judge_results and not any(judge_results.values()):
        out["grade"] = "D"
        out["drop_reason"] = (
            "unjudgeable_all_error_types: "
            + ("; ".join(judge_fail_reasons) if judge_fail_reasons else "unknown")
        )
    else:
        out["drop_reason"] = ""

    return out


def write_keep_files(df: pd.DataFrame, train_path: str, val_path: str, test_path: str):
    keep = df[df["grade"].isin(["A", "B"])].copy()
    cols = ["dataset", "split", "video_name", "npy_name", "grade"]
    keep = keep[cols]
    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    keep[keep["split"] == "train"].to_csv(train_path, index=False, encoding="utf-8-sig")
    keep[keep["split"] == "valid"].to_csv(val_path, index=False, encoding="utf-8-sig")
    keep[keep["split"] == "test"].to_csv(test_path, index=False, encoding="utf-8-sig")


def run_audit(
    extract_report_path: str,
    quality_report_path: str,
    drop_log_path: str,
    keep_train_path: str,
    keep_val_path: str,
    keep_test_path: str,
    llsp_skel_dirs: Dict[str, str],
    faqa_skel_dirs: Dict[str, Dict[str, str]],
    legacy_view_angle: bool = False,
):
    if not os.path.exists(extract_report_path):
        print(f"[ERROR] extract report 不存在: {extract_report_path}")
        return

    rep = pd.read_csv(extract_report_path)
    # 仅审计已有骨架文件样本（ok 或 skipped_exists）
    rep = rep[rep["status"].isin(["ok", "skipped_exists"])].copy()
    if len(rep) == 0:
        print(f"[WARN] 没有可审计样本: {extract_report_path}")
        return

    rows = []
    for _, row in tqdm(rep.iterrows(), total=len(rep), ncols=80, desc="Audit-V2"):
        rows.append(
            audit_one(
                row,
                llsp_skel_dirs=llsp_skel_dirs,
                faqa_skel_dirs=faqa_skel_dirs,
                legacy_view_angle=legacy_view_angle,
            )
        )

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(quality_report_path), exist_ok=True)
    df.to_csv(quality_report_path, index=False, encoding="utf-8-sig")

    drop = df[df["grade"] == "D"][
        ["video_name", "npy_name", "dataset", "split", "drop_reason"]
    ].copy()
    drop.to_csv(drop_log_path, index=False, encoding="utf-8-sig")

    write_keep_files(df, keep_train_path, keep_val_path, keep_test_path)

    total = len(df)
    print("\n" + "=" * 52)
    print(f"审计完成: {total} 样本")
    for g in ["A", "B", "C", "D"]:
        n = int((df["grade"] == g).sum())
        print(f"  {g}: {n:4d} ({(n / total * 100):.1f}%)")
    print("-" * 52)
    print("quality_report:", quality_report_path)
    print("drop_log      :", drop_log_path)
    print("keep_train    :", keep_train_path)
    print("keep_val      :", keep_val_path)
    print("keep_test     :", keep_test_path)
    print("=" * 52)


def main():
    parser = argparse.ArgumentParser(description="GPU 骨架 V2 质量审计")
    parser.add_argument("--dataset", choices=["llsp", "fitness_aqa", "all"], default="all")
    parser.add_argument(
        "--legacy-view-angle",
        action="store_true",
        help="使用旧版视角打分与角度范围（用于新旧口径对比）",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="给输出文件追加后缀，例如 legacy",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="读取/写入隔离目录 skeleton_gpu/runs/<run_tag>/；为空时默认自动跟随最新一次提取运行",
    )
    parser.add_argument(
        "--legacy-overwrite",
        action="store_true",
        help="使用历史默认目录（可能覆盖旧结果）；默认关闭",
    )
    args = parser.parse_args()
    effective_run_tag, run_tag_source = resolve_audit_run_tag(
        args.run_tag,
        args.dataset,
        args.legacy_overwrite,
    )
    layout = build_audit_layout(effective_run_tag)
    if layout["run_tag"]:
        if run_tag_source in ("marker", "scan"):
            print(f"[Audit] auto run tag : {layout['run_tag']} ({run_tag_source})")
        else:
            print(f"[Audit] run tag      : {layout['run_tag']}")
        print(f"[Audit] root         : {os.path.join(cfg_gpu.DATA_ROOT_GPU, 'runs', layout['run_tag'])}")
    else:
        print("[WARN] fallback to legacy default directories (run-tag not resolved).")

    if args.dataset in ("llsp", "all"):
        llsp_extract = layout["llsp_extract_report"]
        llsp_quality = _with_suffix(layout["llsp_quality_report"], args.suffix)
        llsp_drop = _with_suffix(layout["llsp_drop_log"], args.suffix)
        llsp_keep_train = _with_suffix(layout["llsp_keep_train"], args.suffix)
        llsp_keep_val = _with_suffix(layout["llsp_keep_val"], args.suffix)
        llsp_keep_test = _with_suffix(layout["llsp_keep_test"], args.suffix)
        run_audit(
            extract_report_path=llsp_extract,
            quality_report_path=llsp_quality,
            drop_log_path=llsp_drop,
            keep_train_path=llsp_keep_train,
            keep_val_path=llsp_keep_val,
            keep_test_path=llsp_keep_test,
            llsp_skel_dirs=layout["llsp_skel"],
            faqa_skel_dirs=layout["faqa_skel"],
            legacy_view_angle=args.legacy_view_angle,
        )
        record_latest_audit_outputs("llsp", llsp_quality, llsp_extract)

    if args.dataset in ("fitness_aqa", "all"):
        faqa_extract = layout["faqa_extract_report"]
        faqa_quality = _with_suffix(layout["faqa_quality_report"], args.suffix)
        faqa_drop = _with_suffix(layout["faqa_drop_log"], args.suffix)
        faqa_keep_train = _with_suffix(layout["faqa_keep_train"], args.suffix)
        faqa_keep_val = _with_suffix(layout["faqa_keep_val"], args.suffix)
        faqa_keep_test = _with_suffix(layout["faqa_keep_test"], args.suffix)
        run_audit(
            extract_report_path=faqa_extract,
            quality_report_path=faqa_quality,
            drop_log_path=faqa_drop,
            keep_train_path=faqa_keep_train,
            keep_val_path=faqa_keep_val,
            keep_test_path=faqa_keep_test,
            llsp_skel_dirs=layout["llsp_skel"],
            faqa_skel_dirs=layout["faqa_skel"],
            legacy_view_angle=args.legacy_view_angle,
        )
        record_latest_audit_outputs("fitness_aqa", faqa_quality, faqa_extract)


if __name__ == "__main__":
    main()
