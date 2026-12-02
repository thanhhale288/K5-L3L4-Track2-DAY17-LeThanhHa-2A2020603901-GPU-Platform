"""Bonus · gloo all-reduce on CPU vs the ring formula 2(N-1)/N · S / B.

Run (needs torch):  python submission/bonus/gloo_allreduce.py
Writes results/bonus/gloo_allreduce.json.

B is measured, not assumed: a 2-process send/recv of the same tensor gives the
point-to-point bandwidth of this machine's gloo transport (loopback TCP).
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
SIZES_MB = [4, 16, 64]
NS = [2, 3, 4]
REPS, WARMUP = 7, 2


def _init(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)


def _p2p(rank: int, world: int, port: int, size_mb: int, out) -> None:
    _init(rank, world, port)
    x = torch.ones(size_mb * 2**20 // 4)
    times = []
    for i in range(WARMUP + REPS):
        dist.barrier()
        t0 = time.perf_counter()
        if rank == 0:
            dist.send(x, 1)
        else:
            dist.recv(x, 0)
        dist.barrier()
        if i >= WARMUP:
            times.append(time.perf_counter() - t0)
    if rank == 0:
        out.put(statistics.median(times))
    dist.destroy_process_group()


def _allreduce(rank: int, world: int, port: int, size_mb: int, out) -> None:
    _init(rank, world, port)
    x = torch.ones(size_mb * 2**20 // 4)
    times = []
    for i in range(WARMUP + REPS):
        dist.barrier()
        t0 = time.perf_counter()
        dist.all_reduce(x)
        dist.barrier()
        if i >= WARMUP:
            times.append(time.perf_counter() - t0)
    assert torch.allclose(x[:4], torch.full((4,), float(world ** (WARMUP + REPS))))
    if rank == 0:
        out.put(statistics.median(times))
    dist.destroy_process_group()


def _run(fn, world: int, size_mb: int, port: int) -> float:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.start_processes(fn, args=(world, port, size_mb, q), nprocs=world, join=True, start_method="spawn")
    return q.get()


def main() -> None:
    port = 29600
    rows = []
    for size in SIZES_MB:
        port += 1
        t_p2p = _run(_p2p, 2, size, port)
        bw = size * 2**20 / t_p2p                      # bytes/s
        for n in NS:
            port += 1
            t = _run(_allreduce, n, size, port)
            pred = 2 * (n - 1) / n * size * 2**20 / bw
            rows.append({"size_mb": size, "n": n, "measured_s": t, "ring_pred_s": pred,
                         "ratio_measured_over_pred": t / pred, "p2p_bandwidth_GBps": bw / 1e9})
            print(f"S={size:3d} MB  N={n}  measured {t*1e3:7.1f} ms  ring {pred*1e3:7.1f} ms  "
                  f"ratio {t/pred:4.2f}  (B={bw/1e9:.2f} GB/s)")
    out = {"what": "gloo all_reduce (sum, float32) on CPU vs 2(N-1)/N * S / B", "reps": REPS, "warmup": WARMUP,
           "torch": torch.__version__, "python": sys.version.split()[0], "machine": platform.machine(),
           "cpu_count": os.cpu_count(), "rows": rows, "time": time.time()}
    p = ROOT / "results" / "bonus" / "gloo_allreduce.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
