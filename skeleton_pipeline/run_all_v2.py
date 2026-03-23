# -*- coding: utf-8 -*-
"""
run_all_v2.py
V2 全流程一键运行：Phase0扫描 -> Phase1提取 -> Phase4标注 -> 元数据记录

用法:
    python run_all_v2.py                          # 全跑
    python run_all_v2.py --dataset llsp           # 只处理 LLSP
    python run_all_v2.py --dataset fitness_aqa    # 只处理 Fitness-AQA
    python run_all_v2.py --phase scan             # 只跑扫描
    python run_all_v2.py --phase extract          # 只跑提取
    python run_all_v2.py --phase annotation       # 只跑标注生成
    python run_all_v2.py --dataset llsp --split train --force
"""
import os
import sys
import json
import argparse
import time
import hashlib

sys.path.insert(0, os.path.dirname(__file__))
import config_v2 as cfg


def hms(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"


def write_meta(out_path: str):
    """将版本元数据写入 extraction_meta_v2.json。"""
    meta = dict(cfg.EXTRACT_META)
    meta["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    # 记录 config_v2.py 的文件 hash
    cfg_path = os.path.join(os.path.dirname(__file__), "config_v2.py")
    with open(cfg_path, "rb") as f:
        meta["config_v2_sha256"] = hashlib.sha256(f.read()).hexdigest()[:16]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  元数据已写入: {out_path}")


def run_phase0(dataset: str):
    print("\n" + "#" * 60)
    print("# Phase 0 V2: 预扫描")
    print("#" * 60)
    t0 = time.time()
    from phase0_scan_v2 import scan_llsp_v2, scan_faqa_v2
    if dataset in ("llsp", "all"):
        scan_llsp_v2()
    if dataset in ("fitness_aqa", "all"):
        scan_faqa_v2()
    print(f"Phase 0 耗时: {hms(time.time() - t0)}")


def run_phase1(dataset: str, split: str = None, force: bool = False):
    print("\n" + "#" * 60)
    print("# Phase 1 V2: 骨架提取与后处理")
    print("#" * 60)
    t0 = time.time()
    from phase1_extract_v2 import run_llsp_v2, run_faqa_v2
    if dataset in ("llsp", "all"):
        run_llsp_v2(split, force)
    if dataset in ("fitness_aqa", "all"):
        run_faqa_v2(split, force)
    print(f"Phase 1 耗时: {hms(time.time() - t0)}")


def run_phase4(dataset: str):
    print("\n" + "#" * 60)
    print("# Phase 4 V2: 标注文件生成")
    print("#" * 60)
    t0 = time.time()
    # 复用现有标注生成脚本，但指向 V2 骨架目录
    # LLSP
    if dataset in ("llsp", "all"):
        from datasets.llsp.build_annotation import build_llsp_annotation, build_llsp_single_frame
        import config as cfg_orig
        # 临时将 LLSP_SKEL_DIRS 指向 V2 目录
        orig_skel = cfg_orig.LLSP_SKEL_DIRS
        orig_anno = cfg_orig.LLSP_ANNO_OUT
        orig_rep  = cfg_orig.LLSP_REPORT
        cfg_orig.LLSP_SKEL_DIRS = cfg.LLSP_SKEL_V2
        cfg_orig.LLSP_ANNO_OUT  = cfg.LLSP_ANNO_OUT_V2
        cfg_orig.LLSP_REPORT    = cfg.LLSP_REPORT_V2
        print("[LLSP V2] 生成标注...")
        for sp in ["train", "valid", "test"]:
            build_llsp_annotation(sp)
            build_llsp_single_frame(sp)
        # 恢复
        cfg_orig.LLSP_SKEL_DIRS = orig_skel
        cfg_orig.LLSP_ANNO_OUT  = orig_anno
        cfg_orig.LLSP_REPORT    = orig_rep

    # Fitness-AQA
    if dataset in ("fitness_aqa", "all"):
        from datasets.fitness_aqa.build_annotation import build_ohp_annotation, build_squat_annotation
        import config as cfg_orig
        orig_skel_faqa = cfg_orig.FAQA_SKEL_DIRS
        orig_anno_faqa = cfg_orig.FAQA_ANNO_OUT
        orig_rep_faqa  = cfg_orig.FAQA_REPORT
        cfg_orig.FAQA_SKEL_DIRS = cfg.FAQA_SKEL_V2
        cfg_orig.FAQA_ANNO_OUT  = cfg.FAQA_ANNO_OUT_V2
        cfg_orig.FAQA_REPORT    = cfg.FAQA_REPORT_V2
        print("[Fitness-AQA V2] 生成标注...")
        build_ohp_annotation()
        build_squat_annotation()
        cfg_orig.FAQA_SKEL_DIRS = orig_skel_faqa
        cfg_orig.FAQA_ANNO_OUT  = orig_anno_faqa
        cfg_orig.FAQA_REPORT    = orig_rep_faqa

    print(f"Phase 4 耗时: {hms(time.time() - t0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V2 骨架提取全流程")
    parser.add_argument("--dataset", choices=["llsp", "fitness_aqa", "all"],
                        default="all")
    parser.add_argument("--phase",   choices=["scan", "extract", "annotation", "all"],
                        default="all")
    parser.add_argument("--split",   choices=["train", "valid", "test"], default=None)
    parser.add_argument("--force",   action="store_true",
                        help="强制重新提取，覆盖已有 npy 文件")
    args = parser.parse_args()

    total_start = time.time()
    print(f"\n{'='*60}")
    print(f"  V2 骨架提取流程启动")
    print(f"  dataset={args.dataset}  phase={args.phase}  split={args.split}  force={args.force}")
    print(f"{'='*60}")

    if args.phase in ("scan", "all"):
        run_phase0(args.dataset)

    if args.phase in ("extract", "all"):
        run_phase1(args.dataset, args.split, args.force)

    if args.phase in ("annotation", "all"):
        run_phase4(args.dataset)

    # 写元数据
    meta_path = os.path.join(cfg.DATA_ROOT_V2, "extraction_meta_v2.json")
    write_meta(meta_path)

    print(f"\n{'='*60}")
    print(f"  V2 全流程完成，总耗时: {hms(time.time() - total_start)}")
    print(f"  输出目录: {cfg.DATA_ROOT_V2}")
    print(f"{'='*60}\n")

