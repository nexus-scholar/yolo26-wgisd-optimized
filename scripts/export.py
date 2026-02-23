"""Export YOLO checkpoints for deployment benchmarking."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained checkpoint.")
    parser.add_argument("--weights", required=True, help="Checkpoint path (.pt).")
    parser.add_argument("--format", default="onnx", help="Export format (onnx, engine, torchscript, ...).")
    parser.add_argument("--imgsz", type=int, default=640, help="Export image size.")
    parser.add_argument("--device", default="0", help="Device string, e.g. '0' or 'cpu'.")
    parser.add_argument("--half", action="store_true", help="Use FP16 where supported.")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic axes where supported.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument("--simplify", action="store_true", help="Simplify ONNX graph where supported.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model = YOLO(args.weights)
    exported_path = model.export(
        format=args.format,
        imgsz=args.imgsz,
        device=args.device,
        half=args.half,
        dynamic=args.dynamic,
        opset=args.opset,
        simplify=args.simplify,
    )
    print(f"Exported artifact: {Path(str(exported_path)).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
