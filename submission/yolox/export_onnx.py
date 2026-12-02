"""Bonus · export YOLOX-tiny to ONNX, run it on ONNX Runtime, compare with PyTorch.

Run from repo root on the GPU machine:  python submission/yolox/export_onnx.py
Writes data/yolox/yolox_tiny.onnx (not committed) and results/yolox/onnx.json.
Uses the CUDA execution provider if onnxruntime-gpu can load it, else records the fallback.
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


def main() -> None:
    import onnxruntime as ort

    exp = get_exp(None, "yolox-tiny")
    h, w = exp.test_size
    model = exp.get_model()
    model.load_state_dict(torch.load(Y / "yolox_tiny.pth", map_location="cpu", weights_only=False)["model"])
    model.eval()
    x = torch.from_numpy(ValTransform(legacy=False)(cv2.imread(str(Y / "dog.jpg")), None, (h, w))[0]).unsqueeze(0)
    onnx_path = Y / "yolox_tiny.onnx"
    exporter = "torchscript"
    try:
        torch.onnx.export(model, x, str(onnx_path), opset_version=17, input_names=["images"],
                          output_names=["output"], dynamo=False)
    except Exception as e:  # noqa: BLE001  newer torch may only ship the dynamo exporter
        print("torchscript exporter failed:", type(e).__name__, str(e).splitlines()[0])
        exporter = "dynamo"
        torch.onnx.export(model, (x,), str(onnx_path), input_names=["images"], output_names=["output"], dynamo=True)
    with torch.no_grad():
        ref = model.cuda()(x.cuda()).float().cpu().numpy()

    want = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=[p for p in want if p in ort.get_available_providers()])
    used = sess.get_providers()
    feed = {"images": x.numpy()}
    out = sess.run(None, feed)[0]
    for _ in range(10):
        sess.run(None, feed)
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, feed)
        ts.append(time.perf_counter() - t0)
    with torch.no_grad():
        m = model.cuda()
        for _ in range(10):
            m(x.cuda())
        tt = []
        for _ in range(50):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            m(x.cuda()); torch.cuda.synchronize()
            tt.append(time.perf_counter() - t0)
    res = {"exporter": exporter, "onnxruntime": ort.__version__, "providers_used": used,
           "ort_batch1_ms": statistics.median(ts) * 1e3, "torch_fp32_batch1_ms": statistics.median(tt) * 1e3,
           "max_abs_diff": float(np.abs(out - ref).max()), "mean_abs_diff": float(np.abs(out - ref).mean()),
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "time": time.time()}
    print(json.dumps(res, indent=2))
    p = ROOT / "results" / "yolox" / "onnx.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
