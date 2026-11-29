"""Export a YOLOv8 PyTorch checkpoint to ONNX with a fixed input shape.

Fixed batch=1 and 640x640 input keep the graph simple for TensorRT,
which builds its engine per input shape.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--out-dir", default="models")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    onnx_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=False,
        simplify=True,
        batch=1,
        half=False,
        device="cpu",
    )

    target = out_dir / Path(onnx_path).name
    Path(onnx_path).replace(target)
    print(f"ONNX written: {target}")


if __name__ == "__main__":
    main()
