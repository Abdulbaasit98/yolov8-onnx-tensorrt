"""Check ONNX output against PyTorch and benchmark CPU latency.

Reports:
  * max absolute difference of raw head outputs (PyTorch vs ONNX Runtime)
  * detection parity after NMS on the same image (count, class, box IoU)
  * latency (mean, p50, p95) for PyTorch CPU and ONNX Runtime CPU
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.utils import ASSETS
from ultralytics.utils.nms import non_max_suppression


def preprocess(img_bgr: np.ndarray, size: int) -> np.ndarray:
    img = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
    return img[None]  # (1, 3, H, W)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / (area_a + area_b - inter + 1e-9))


def bench(fn, x, warmup: int, runs: int) -> dict:
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "mean_ms": round(statistics.mean(times), 2),
        "p50_ms": round(times[len(times) // 2], 2),
        "p95_ms": round(times[int(len(times) * 0.95) - 1], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--onnx", default="models/yolov8n.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    img = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
    x_np = preprocess(img, args.imgsz)
    x_pt = torch.from_numpy(x_np)

    # PyTorch reference
    yolo = YOLO(args.weights)
    net = yolo.model.eval().float()
    with torch.inference_mode():
        pt_raw = net(x_pt)[0].numpy()

    # ONNX Runtime
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ort_raw = sess.run(None, {in_name: x_np})[0]

    max_abs = float(np.max(np.abs(pt_raw - ort_raw)))
    print(f"raw output shape PT={pt_raw.shape} ORT={ort_raw.shape}; max|diff|={max_abs:.6f}")

    # Detection parity after NMS
    def post(raw):
        dets = non_max_suppression(torch.from_numpy(raw), conf_thres=0.25, iou_thres=0.45)[0]
        return dets.numpy()

    pt_det, ort_det = post(pt_raw), post(ort_raw)
    matched = 0
    used = set()
    for d in pt_det:
        best, best_j = 0.0, -1
        for j, o in enumerate(ort_det):
            if j in used or int(o[5]) != int(d[5]):
                continue
            v = iou(d[:4], o[:4])
            if v > best:
                best, best_j = v, j
        if best_j >= 0 and best > 0.9:
            matched += 1
            used.add(best_j)
    print(f"detections PT={len(pt_det)} ORT={len(ort_det)} matched(IoU>0.9, same class)={matched}")

    # Latency on CPU
    def pt_run(x):
        with torch.inference_mode():
            net(x)

    def ort_run(x):
        sess.run(None, {in_name: x})

    results = {
        "device": "CPU (2 threads, Intel Xeon)",
        "imgsz": args.imgsz,
        "runs": args.runs,
        "max_abs_raw_diff": round(max_abs, 6),
        "detections_pt": int(len(pt_det)),
        "detections_ort": int(len(ort_det)),
        "matched_same_class_iou_gt_0.9": matched,
        "pytorch_cpu": bench(pt_run, x_pt, args.warmup, args.runs),
        "onnxruntime_cpu": bench(ort_run, x_np, args.warmup, args.runs),
        "model_size_mb": round(os.path.getsize(args.onnx) / 1e6, 2),
    }
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
