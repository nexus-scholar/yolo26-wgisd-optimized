"""Deterministic evaluation entrypoint for trained YOLO checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint on a dataset split.")
    parser.add_argument("--weights", required=True, help="Checkpoint path (.pt).")
    parser.add_argument("--data", required=True, help="Dataset YAML path.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="Dataset split.")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", default="0", help="Device string, e.g. '0' or 'cpu'.")
    parser.add_argument("--project", default="results/val", help="Output project directory.")
    parser.add_argument("--name", default=None, help="Run name.")
    parser.add_argument("--save-json", action="store_true", help="Enable COCO-style JSON predictions where supported.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        save_json=args.save_json,
        exist_ok=True,
        verbose=True,
    )

    summary = {
        "weights": args.weights,
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "map50": float(metrics.box.map50) if hasattr(metrics, "box") else None,
        "map50_95": float(metrics.box.map) if hasattr(metrics, "box") else None,
        "precision": float(metrics.box.mp) if hasattr(metrics, "box") else None,
        "recall": float(metrics.box.mr) if hasattr(metrics, "box") else None,
    }

    save_dir = Path(model.validator.save_dir)
    summary_path = save_dir / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved eval summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
