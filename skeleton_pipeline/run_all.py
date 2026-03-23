"""
run_all.py
一键运行完整流程：Phase0 扫描 -> Phase1+2 提取 -> Phase4 标注 -> Phase5 校验
可通过参数控制只运行某个数据集或某个阶段。

用法:
    python run_all.py                          # 全跑
    python run_all.py --dataset llsp           # 只处理 LLSP
    python run_all.py --dataset fitness_aqa    # 只处理 Fitness-AQA
    python run_all.py --phase scan             # 只跑扫描
    python run_all.py --phase extract          # 只跑提取
    python run_all.py --phase annotation       # 只跑标注生成
    python run_all.py --phase validate         # 只跑校验
    python run_all.py --dataset llsp --split train  # 只跑 LLSP train split
"""
import os
import sys
import argparse
import time

sys.path.insert(0, os.path.dirname(__file__))


def hms(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"


def run_phase0(dataset: str):
    print("\n" + "#" * 60)
    print("# Phase 0: 预扫描")
    print("#" * 60)
    t0 = time.time()
    from phase0_scan import scan_llsp, scan_fitness_aqa
    if dataset in ("llsp", "all"):
        scan_llsp()
    if dataset in ("fitness_aqa", "all"):
        scan_fitness_aqa()
    print(f"Phase 0 耗时: {hms(time.time()-t0)}")


def run_phase1(dataset: str, split: str = None):
    print("\n" + "#" * 60)
    print("# Phase 1+2: 骨架提取与后处理")
    print("#" * 60)
    t0 = time.time()
    from phase1_extract import run_llsp, run_fitness_aqa
    if dataset in ("llsp", "all"):
        run_llsp(split)
    if dataset in ("fitness_aqa", "all"):
        run_fitness_aqa(split)
    print(f"Phase 1+2 耗时: {hms(time.time()-t0)}")


def run_phase4(dataset: str):
    print("\n" + "#" * 60)
    print("# Phase 4: 标注文件生成")
    print("#" * 60)
    t0 = time.time()
    if dataset in ("llsp", "all"):
        from datasets.llsp.build_annotation import build_llsp_annotation, build_llsp_single_frame
        print("[LLSP] 生成标注...")
        for sp in ["train", "valid", "test"]:
            build_llsp_annotation(sp)
            build_llsp_single_frame(sp)
    if dataset in ("fitness_aqa", "all"):
        from datasets.fitness_aqa.build_annotation import (
            build_ohp_annotation,
            build_squat_annotation,
        )
        print("[Fitness-AQA] 生成标注...")
        build_ohp_annotation()
        build_squat_annotation()
    print(f"Phase 4 耗时: {hms(time.time()-t0)}")


def run_phase5(dataset: str):
    print("\n" + "#" * 60)
    print("# Phase 5: 完整性校验")
    print("#" * 60)
    t0 = time.time()
    from phase5_validate import validate_llsp, validate_fitness_aqa
    if dataset in ("llsp", "all"):
        validate_llsp()
    if dataset in ("fitness_aqa", "all"):
        validate_fitness_aqa()
    print(f"Phase 5 耗时: {hms(time.time()-t0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="骨架提取全流程")
    parser.add_argument(
        "--dataset",
        choices=["llsp", "fitness_aqa", "all"],
        default="all",
        help="要处理的数据集"
    )
    parser.add_argument(
        "--phase",
        choices=["scan", "extract", "annotation", "validate", "all"],
        default="all",
        help="要运行的阶段"
    )
    parser.add_argument(
        "--split",
        choices=["train", "valid", "test"],
        default=None,
        help="只处理某个 split（仅对 extract 阶段有效）"
    )
    args = parser.parse_args()

    total_start = time.time()

    print(f"\n{'='*60}")
    print(f"  骨架提取流程启动")
    print(f"  dataset={args.dataset}  phase={args.phase}  split={args.split}")
    print(f"{'='*60}")

    if args.phase in ("scan", "all"):
        run_phase0(args.dataset)

    if args.phase in ("extract", "all"):
        run_phase1(args.dataset, args.split)

    if args.phase in ("annotation", "all"):
        run_phase4(args.dataset)

    if args.phase in ("validate", "all"):
        run_phase5(args.dataset)

    print(f"\n{'='*60}")
    print(f"  全流程完成，总耗时: {hms(time.time()-total_start)}")
    print(f"{'='*60}\n")

