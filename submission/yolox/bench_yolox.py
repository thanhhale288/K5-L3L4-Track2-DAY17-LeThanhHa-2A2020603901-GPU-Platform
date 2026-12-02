"""Bonus · YOLOX-tiny inference benchmark, same method as lab/s1/bench.py (warmup, cuda sync, median).

Needs (see SETUP-yolox.md): data/yolox/YOLOX (source, tag 0.3.0), data/yolox/yolox_tiny.pth, data/yolox/dog.jpg.
Run from repo root on the GPU machine:  python submission/yolox/bench_yolox.py
Writes results/yolox/bench.json. Times CPU preprocessing, GPU forward and NMS separately so the
bottleneck is visible, for batch 1/8/32 and fp32 / fp16 / fp16+channels_last.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
Y = ROOT / "data" / "yolox"
sys.path.insert(0, str(Y / "YOLOX"))
from yolox.data.data_augment import ValTransform  # noqa: E402
from yolox.exp import get_exp  # noqa: E402
from yolox.utils import postprocess  # noqa: E402

WARMUP, REPS = 10, 50
BATCHES = [1, 8, 32]


def sync():
    torch.cuda.synchronize()


def median_time(fn, reps=REPS, warmup=WARMUP, cuda=True):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        if cuda:
            sync()
        t0 = time.perf_counter()
        fn()
        if cuda:
            sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def load_model(exp, device):
    model = exp.get_model()
    ckpt = torch.load(Y / "yolox_tiny.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def main() -> None:
    assert torch.cuda.is_available(), "needs a GPU"
    dev = torch.device("cuda")
    exp = get_exp(None, "yolox-tiny")
    h, w = exp.test_size
    img = cv2.imread(str(Y / "dog.jpg"))
    tf = ValTransform(legacy=False)
    pre_s = median_time(lambda: tf(img, None, (h, w)), cuda=False)
    x1 = torch.from_numpy(tf(img, None, (h, w))[0]).unsqueeze(0)

    rows = []
    base = load_model(exp, dev)
    with torch.no_grad():
        ref_out = base(x1.to(dev)).float()
        ref_det = postprocess(ref_out.clone(), exp.num_classes, exp.test_conf, exp.nmsthre)[0]
        nms_s = median_time(lambda: postprocess(ref_out.clone(), exp.num_classes, exp.test_conf, exp.nmsthre))
        for variant in ["fp32", "fp16", "fp16+channels_last"]:
            m = load_model(exp, dev)
            dtype = torch.float32
            if variant.startswith("fp16"):
                m, dtype = m.half(), torch.float16
            fmt = torch.channels_last if variant.endswith("channels_last") else torch.contiguous_format
            m = m.to(memory_format=fmt)
            for b in BATCHES:
                xb = x1.repeat(b, 1, 1, 1).to(dev, dtype=dtype).contiguous(memory_format=fmt)
                fwd = median_time(lambda: m(xb))
                diff = (m(xb[:1]).float() - ref_out).abs().max().item()
                rows.append({"variant": variant, "batch": b, "forward_ms": fwd * 1e3,
                             "img_s": b / fwd, "max_abs_diff_vs_fp32": diff})
                print(f"{variant:20s} batch {b:3d}  forward {fwd*1e3:7.2f} ms  {b/fwd:8.1f} img/s  "
                      f"max|Δ| vs fp32 {diff:.4f}")
    e2e = pre_s + rows[0]["forward_ms"] / 1e3 + nms_s
    print(f"\nbatch 1 fp32 per image: preprocess (CPU) {pre_s*1e3:.2f} ms · forward (GPU) "
          f"{rows[0]['forward_ms']:.2f} ms · NMS {nms_s*1e3:.2f} ms · detections {0 if ref_det is None else len(ref_det)}")
    out = {"model": "yolox-tiny", "test_size": [h, w], "gpu": torch.cuda.get_device_name(0),
           "torch": torch.__version__, "python": sys.version.split()[0], "warmup": WARMUP, "reps": REPS,
           "preprocess_cpu_ms": pre_s * 1e3, "nms_ms": nms_s * 1e3, "end_to_end_batch1_ms": e2e * 1e3,
           "detections_dog_jpg": 0 if ref_det is None else int(len(ref_det)), "rows": rows, "time": time.time()}
    p = ROOT / "results" / "yolox" / "bench.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
