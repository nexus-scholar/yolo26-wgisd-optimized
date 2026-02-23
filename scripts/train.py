"""Deterministic training entrypoint for WGISD model experiments."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO, settings

# Colab/Jupyter kernels often export MPLBACKEND=module://matplotlib_inline.backend_inline.
# In standalone script processes this backend may be unavailable in the venv, so force Agg.
if os.environ.get("MPLBACKEND", "").startswith("module://matplotlib_inline"):
    os.environ["MPLBACKEND"] = "Agg"
else:
    os.environ.setdefault("MPLBACKEND", "Agg")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO model with fixed reproducibility settings.")
    parser.add_argument("--model", default=None, help="Model YAML path or checkpoint path.")
    parser.add_argument("--data", default=None, help="Dataset YAML path.")
    parser.add_argument("--resume", default=None, help="Path to last.pt checkpoint for resume training.")
    parser.add_argument("--project", default="results/train", help="Output project directory.")
    parser.add_argument("--name", default=None, help="Run name.")
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", default="0", help="Device string, e.g. '0' or 'cpu'.")
    parser.add_argument("--workers", type=int, default=8, help="Data loader worker count.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--patience", type=int, default=100, help="Early stopping patience.")
    parser.add_argument("--optimizer", default="auto", help="Optimizer (auto, SGD, Adam, AdamW, ...).")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Weight decay.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of dataset to use (0, 1].")
    parser.add_argument("--plots", action="store_true", help="Enable plot generation.")
    parser.add_argument("--cache", default=False, help="Cache images (False, True, 'ram', 'disk').")
    return parser.parse_args()


def normalize_cache(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return value


def lock_output_paths(project_path: Path) -> tuple[Path, Path]:
    project_abs = project_path.resolve()
    runs_root = project_abs.parent
    project_abs.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)
    settings.update({"runs_dir": str(runs_root)})
    return project_abs, runs_root


def main() -> int:
    args = parse_args()
    if not args.resume and (not args.model or not args.data):
        raise ValueError("Either provide --resume, or provide both --model and --data.")

    set_seed(args.seed)
    project_abs, runs_root = lock_output_paths(Path(args.project))
    cache_value = normalize_cache(args.cache)

    resume_ckpt = Path(args.resume).resolve() if args.resume else None
    if resume_ckpt and not resume_ckpt.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")

    model = YOLO(str(resume_ckpt)) if resume_ckpt else YOLO(args.model)
    t0 = time.time()
    train_kwargs = dict(
        project=str(project_abs),
        name=args.name,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        weight_decay=args.weight_decay,
        fraction=args.fraction,
        plots=args.plots,
        cache=cache_value,
        exist_ok=bool(resume_ckpt),
        verbose=True,
    )
    if resume_ckpt:
        model.train(resume=True, **train_kwargs)
    else:
        model.train(data=args.data, **train_kwargs)
    elapsed = time.time() - t0

    save_dir = Path(model.trainer.save_dir)
    metadata = {
        "model": args.model,
        "data": args.data,
        "project": str(project_abs),
        "name": args.name,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "seed": args.seed,
        "patience": args.patience,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "weight_decay": args.weight_decay,
        "fraction": args.fraction,
        "plots": args.plots,
        "cache": cache_value,
        "resume_from": str(resume_ckpt) if resume_ckpt else "",
        "run_mode": "resume" if resume_ckpt else "fresh",
        "runs_root": str(runs_root),
        "save_dir": str(save_dir.resolve()),
        "status": "completed",
        "elapsed_seconds": round(elapsed, 3),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    metadata_path = save_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved run metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
