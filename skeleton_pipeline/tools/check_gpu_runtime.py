# -*- coding: utf-8 -*-
"""
快速检查 GPU 是否真正可用（独立于提取脚本）。

用法：
    python tools/check_gpu_runtime.py
    python tools/check_gpu_runtime.py --device cuda:0 --mat-size 1024 --iters 30
"""
import argparse
import time


def main():
    parser = argparse.ArgumentParser(description="GPU 运行时快速体检")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--mat-size", type=int, default=1024, help="矩阵大小，越大越能观察 GPU 占用")
    parser.add_argument("--iters", type=int, default=30, help="矩阵乘迭代次数")
    args = parser.parse_args()

    import torch

    print("torch version      :", torch.__version__)
    print("torch cuda version :", torch.version.cuda)
    print("cuda available     :", torch.cuda.is_available())
    print("device requested   :", args.device)

    dev = args.device.lower()
    if not dev.startswith("cuda"):
        print("当前不是 CUDA 设备，结束。")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() == False，CUDA 不可用。")

    idx = 0
    if ":" in dev:
        idx = int(dev.split(":")[1])
    ndev = torch.cuda.device_count()
    if idx < 0 or idx >= ndev:
        raise RuntimeError(f"device={args.device} 非法，可用设备数={ndev}")

    name = torch.cuda.get_device_name(idx)
    print(f"cuda device        : {idx} ({name})")

    size = max(128, int(args.mat_size))
    iters = max(1, int(args.iters))
    x = torch.randn((size, size), device=f"cuda:{idx}")
    y = torch.randn((size, size), device=f"cuda:{idx}")

    torch.cuda.synchronize(idx)
    t0 = time.time()
    z = None
    for _ in range(iters):
        z = x @ y
    torch.cuda.synchronize(idx)
    dt = time.time() - t0

    val = float(z[0, 0].item()) if z is not None else 0.0
    alloc_mb = torch.cuda.memory_allocated(idx) / (1024 ** 2)
    reserved_mb = torch.cuda.memory_reserved(idx) / (1024 ** 2)

    print(f"bench value         : {val:.6f}")
    print(f"bench elapsed (s)   : {dt:.3f}")
    print(f"cuda mem alloc (MB) : {alloc_mb:.1f}")
    print(f"cuda mem reserv(MB) : {reserved_mb:.1f}")
    print("结论：CUDA 实测计算已执行。")


if __name__ == "__main__":
    main()
