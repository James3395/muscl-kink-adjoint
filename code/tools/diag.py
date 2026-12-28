"""Hardware diagnostics: peak fp64 rate, memory bandwidth, single-core kernel cost."""
import json
import os
import subprocess
import sys
import time

import numpy as np


def gemm_gflops(n=3000, rep=3):
    A = np.random.rand(n, n)
    B = np.random.rand(n, n)
    A @ B
    t = time.perf_counter()
    for _ in range(rep):
        C = A @ B
    dt = (time.perf_counter() - t) / rep
    return 2 * n**3 / dt / 1e9, dt


def bandwidth_gbs(mb=400, rep=5):
    n = int(mb * 1e6 / 8)
    a = np.random.rand(n)
    b = np.empty_like(a)
    b[:] = a
    best = 1e9
    for _ in range(rep):
        t = time.perf_counter()
        b[:] = a  # read n, write n
        dt = time.perf_counter() - t
        best = min(best, dt)
    return 2 * n * 8 / best / 1e9, best


def triad_gflops(mb=400, rep=5):
    n = int(mb * 1e6 / 8)
    a = np.random.rand(n)
    b = np.random.rand(n)
    c = np.empty_like(a)
    best = 1e9
    for _ in range(rep):
        t = time.perf_counter()
        np.add(a, b, out=c)
        dt = time.perf_counter() - t
        best = min(best, dt)
    return n / best / 1e9, best


def main():
    out = {}
    g, dt = gemm_gflops()
    out["gemm_gflops"] = round(g, 2)
    g2, _ = triad_gflops()
    out["triad_gflops"] = round(g2, 2)
    bw, _ = bandwidth_gbs()
    out["copy_gbs"] = round(bw, 2)
    out["nproc"] = os.cpu_count()
    # machine balance (flop/byte) for fp64 a*b+c
    out["balance_flop_per_byte"] = round(max(g, g2) * 1e9 / (bw * 1e9), 2)
    print(json.dumps(out, indent=1))
    with open("2d_hw.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
