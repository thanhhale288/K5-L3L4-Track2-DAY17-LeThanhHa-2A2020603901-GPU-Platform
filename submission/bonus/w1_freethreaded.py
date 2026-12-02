"""Bonus · W1 (pure-Python route cost) with threads: GIL build vs free-threaded (3.14t).

Run with each interpreter from the repo root:
    uv run --no-project --python 3.14 python submission/bonus/w1_freethreaded.py
    uv run --no-project --python 3.14t python submission/bonus/w1_freethreaded.py
Writes results/bonus/w1_threads_<build>.json. Uses the frozen W1 workload unchanged.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import sysconfig
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lab.s2.workloads import w1_route_cost  # noqa: E402

TASKS = [(s,) for s in range(1, 17)]       # 16 tasks, same seeds for every n
NS, REPS = [1, 2, 4, 8], 3


def run(n: int) -> float:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as ex:
        list(ex.map(lambda t: w1_route_cost(*t), TASKS))
    return time.perf_counter() - t0


def main() -> None:
    free = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    gil_on = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    build = "freethreaded" if free else "gil"
    secs = {n: statistics.median(run(n) for _ in range(REPS)) for n in NS}
    out = {"build": build, "gil_enabled_at_runtime": gil_on, "python": sys.version.split()[0],
           "machine": platform.machine(), "cpu_count": os.cpu_count(), "tasks": len(TASKS), "reps": REPS,
           "seconds": secs, "speedup": {n: secs[1] / secs[n] for n in NS}, "time": time.time()}
    for n in NS:
        print(f"{build:12s} threads n={n}: {secs[n]:6.2f} s  speed-up {secs[1]/secs[n]:4.2f}×")
    p = ROOT / "results" / "bonus" / f"w1_threads_{build}.json"
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p.relative_to(ROOT), "| GIL enabled at runtime:", gil_on)


if __name__ == "__main__":
    main()
