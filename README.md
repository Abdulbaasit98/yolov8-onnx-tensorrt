# YOLOv8n: ONNX and TensorRT FP16 export, accuracy and latency benchmark

Exports a pretrained YOLOv8n detector to ONNX and to a TensorRT FP16 engine,
then checks that accuracy holds on COCO val2017 and measures GPU latency for
each runtime.

## Results

Hardware: NVIDIA L4 (Google Colab). Batch 1, 640×640 input.
Dataset: COCO val2017 (5,000 images). mAP is mAP50-95 from ultralytics `val`.

| Format | mAP50-95 | Mean latency (ms) | p50 (ms) | p95 (ms) | Size (MB) |
|---|---|---|---|---|---|
| PyTorch FP32 | 0.3738 | 7.47 | 7.46 | 7.88 | 6.55 |
| PyTorch FP16 | 0.3735 | 7.58 | 7.55 | 7.85 | 6.55 |
| ONNX Runtime CUDA | 0.3734 | 2.70 | 2.68 | 2.85 | 12.85 |
| TensorRT FP16 | 0.3733 | **0.65** | 0.65 | 0.67 | 87.22 |

- TensorRT FP16 is about 11.5× faster than PyTorch FP32 (0.65 ms vs 7.47 ms) and about 4.2× faster than ONNX Runtime CUDA (2.70 ms).
- Accuracy loss from FP32 to TensorRT FP16 is 0.0005 mAP50-95 (0.3738 → 0.3733), which is negligible.
- PyTorch FP16 is not faster than FP32 at batch 1. At this size, time goes to kernel launches and Python overhead rather than arithmetic. TensorRT fuses layers and cuts that overhead.
- Latency is the ultralytics `inference` timer, so preprocessing and NMS are excluded. End-to-end latency is higher.
- Across runs, PyTorch FP32 varied between 6.8 and 7.7 ms. TensorRT stayed at 0.65 ms.

## Reproduce

1. Prepare COCO val2017 once (about 1 GB): `bash prepare_coco_val2017.sh`. It writes `coco_val2017.yaml`.
2. Open `yolov8_trt_colab.ipynb` in Google Colab with a GPU runtime and run all cells. The config cell already uses `DATA = 'coco_val2017.yaml'`.

The notebook exports ONNX and
the engine, checks that the engine finds the same objects as PyTorch on the bundled
`bus.jpg`, measures latency, computes mAP, and writes `results_colab.csv`.

Environment used: torch 2.14.1 (CUDA 13), ultralytics 8.4.220, onnxruntime-gpu 1.32.0.

## CPU sanity check (sandbox)

`export_onnx.py` and `verify_and_bench.py` run on CPU without a GPU. On a 2-thread
Intel Xeon VM with the bundled `bus.jpg`:

| Runtime | Mean (ms) |
|---|---|
| PyTorch 2.15 (CPU) | 54.45 |
| ONNX Runtime 1.29 (CPU) | 40.39 |

The raw output of both runtimes differs by at most 0.0021. After NMS they give the
same 5 detections with matching classes (IoU > 0.9).

## Limitations

- The TensorRT engine is tied to the GPU architecture and the TensorRT version. It must be rebuilt on other hardware. Only the L4 was tested.
- Latency is measured at batch 1 and one fixed input size. Throughput at larger batches was not measured.
- INT8 is being added: see `yolov8_int8_colab.ipynb` (500 calibration images, evaluation on the other 4,500 COCO val2017 images).
- Preprocessing and NMS are not included in the latency numbers.
- The engine file is 87 MB and is not stored in this repository.

## INT8 (in progress)

`yolov8_int8_colab.ipynb` builds a TensorRT INT8 engine with post-training calibration and compares it with
PyTorch FP32 and TensorRT FP16. COCO val2017 is split once (seed 0): 500 images are used only for calibration,
and all formats are evaluated on the remaining 4,500, so the calibration images never leak into the evaluation.

https://colab.research.google.com/github/Abdulbaasit98/yolov8-onnx-tensorrt/blob/main/yolov8_int8_colab.ipynb
