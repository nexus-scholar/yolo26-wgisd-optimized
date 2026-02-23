"""Run ablation training matrix across models, folds, and seeds.

Features:
- Absolute, locked output path usage.
- Skip finished runs.
- Resume incomplete runs from last.pt.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_MODELS = [
    "configs/yolo26_wgisd_m0.yaml",
    "configs/yolo26_wgisd_m1_16x.yaml",
    "configs/yolo26_wgisd_m2_uib.yaml",
    "configs/yolo26_wgisd_m3_carafe.yaml",
    "configs/yolo26_wgisd_m4_mqa.yaml",
]


def parse_folds(spec: str, available: list[int]) -> list[int]:
    if spec.strip().lower() == "all":
        return available
    folds = []
    for item in spec.split(","):
        s = item.strip()
        if not s:
            continue
        folds.append(int(s))
    unknown = [f for f in folds if f not in available]
    if unknown:
        raise ValueError(f"Unknown folds requested: {unknown}. Available: {available}")
    return folds


def parse_seeds(spec: str) -> list[int]:
    out = []
    for item in spec.split(","):
        s = item.strip()
        if not s:
            continue
        out.append(int(s))
    if not out:
        raise ValueError("At least one seed is required.")
    return out


def discover_folds(fold_root: Path) -> list[int]:
    folds = []
    for p in fold_root.glob("fold_*"):
        if not p.is_dir():
            continue
        try:
            folds.append(int(p.name.split("_", 1)[1]))
        except (ValueError, IndexError):
            continue
    return sorted(folds)


def canonical_run_dir(project_root: Path, run_name: str) -> Path:
    return project_root / run_name


def existing_run_dir(project_root: Path, run_name: str) -> Path:
    # Prefer canonical path, then common Ultralytics task subfolder.
    candidates = [project_root / run_name, project_root / "detect" / run_name]
    for p in candidates:
        if p.exists():
            return p
    return project_root / run_name


def read_metadata(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def run_status(run_dir: Path, requested_epochs: int) -> str:
    """Return one of: missing, finished, partial, started."""
    if not run_dir.exists():
        return "missing"

    results_csv = run_dir / "results.csv"
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    meta = read_metadata(run_dir / "run_metadata.json")
    meta_epochs = int(meta.get("epochs", 0)) if str(meta.get("epochs", "")).isdigit() else None
    meta_status = str(meta.get("status", "")).lower()

    if best_pt.exists() and results_csv.exists():
        if meta_status == "completed" and meta_epochs is not None and meta_epochs < requested_epochs:
            return "partial"
        return "finished"
    if last_pt.exists() or results_csv.exists():
        return "partial"
    return "started"


def build_fresh_cmd(
    model: Path,
    data_yaml: Path,
    project_root: Path,
    run_name: str,
    args: argparse.Namespace,
    seed: int,
) -> list[str]:
    cmd = [
        sys.executable,
        str((Path(__file__).resolve().parent / "train.py")),
        "--model",
        str(model),
        "--data",
        str(data_yaml),
        "--project",
        str(project_root),
        "--name",
        run_name,
        "--epochs",
        str(args.epochs),
        "--imgsz",
        str(args.imgsz),
        "--batch",
        str(args.batch),
        "--device",
        str(args.device),
        "--workers",
        str(args.workers),
        "--seed",
        str(seed),
        "--patience",
        str(args.patience),
        "--optimizer",
        str(args.optimizer),
        "--lr0",
        str(args.lr0),
        "--weight-decay",
        str(args.weight_decay),
        "--fraction",
        str(args.fraction),
        "--cache",
        str(args.cache),
    ]
    if args.plots:
        cmd.append("--plots")
    return cmd


def build_resume_cmd(
    resume_ckpt: Path,
    project_root: Path,
    run_name: str,
    args: argparse.Namespace,
    seed: int,
) -> list[str]:
    cmd = [
        sys.executable,
        str((Path(__file__).resolve().parent / "train.py")),
        "--resume",
        str(resume_ckpt),
        "--project",
        str(project_root),
        "--name",
        run_name,
        "--epochs",
        str(args.epochs),
        "--imgsz",
        str(args.imgsz),
        "--batch",
        str(args.batch),
        "--device",
        str(args.device),
        "--workers",
        str(args.workers),
        "--seed",
        str(seed),
        "--patience",
        str(args.patience),
        "--optimizer",
        str(args.optimizer),
        "--lr0",
        str(args.lr0),
        "--weight-decay",
        str(args.weight_decay),
        "--fraction",
        str(args.fraction),
        "--cache",
        str(args.cache),
    ]
    if args.plots:
        cmd.append("--plots")
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ablation matrix for WGISD experiments.")
    parser.add_argument("--fold-root", type=Path, default=Path("results/folds"), help="Directory containing fold_* dirs.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model YAML paths.")
    parser.add_argument("--folds", default="all", help="Comma-separated fold ids or 'all'.")
    parser.add_argument("--seeds", default="42", help="Comma-separated seed values.")
    parser.add_argument("--project", default="results/train", help="Training output project path.")
    parser.add_argument("--epochs", type=int, default=300, help="Training epochs per run.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", default="0", help="Device string.")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers.")
    parser.add_argument("--patience", type=int, default=100, help="Early stopping patience.")
    parser.add_argument("--optimizer", default="auto", help="Optimizer.")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial LR.")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Weight decay.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction.")
    parser.add_argument("--cache", default="False", help="Cache setting passed to train.py.")
    parser.add_argument("--plots", action="store_true", help="Enable plots.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands only.")
    parser.add_argument("--continue-on-error", action="store_true", help="Continue matrix execution on failures.")
    parser.add_argument("--max-runs", type=int, default=0, help="Stop after N runnable jobs (0 means no limit).")
    parser.add_argument(
        "--skip-finished",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip runs that are already completed.",
    )
    parser.add_argument(
        "--resume-incomplete",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume runs with existing last.pt checkpoints.",
    )
    args = parser.parse_args()

    fold_root = args.fold_root.resolve()
    if not fold_root.exists():
        print(f"ERROR: fold root not found: {fold_root}")
        return 1

    project_root = Path(args.project).resolve()
    project_root.mkdir(parents=True, exist_ok=True)

    available_folds = discover_folds(fold_root)
    if not available_folds:
        print(f"ERROR: no fold_* directories found in {fold_root}")
        return 1

    try:
        selected_folds = parse_folds(args.folds, available_folds)
        seeds = parse_seeds(args.seeds)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    model_paths = [Path(m).resolve() for m in args.models]
    missing_models = [str(m) for m in model_paths if not m.exists()]
    if missing_models:
        print("ERROR: missing model files:")
        for m in missing_models:
            print(f"  - {m}")
        return 1

    jobs = []
    for model in model_paths:
        model_id = model.stem
        for fold in selected_folds:
            data_yaml = fold_root / f"fold_{fold}" / "data.yaml"
            if not data_yaml.exists():
                print(f"ERROR: missing fold data yaml: {data_yaml}")
                return 1
            for seed in seeds:
                run_name = f"{model_id}_fold{fold}_seed{seed}"
                jobs.append((model, data_yaml.resolve(), run_name, seed))

    runnable_jobs = []
    skipped = 0
    for model, data_yaml, run_name, seed in jobs:
        run_dir = existing_run_dir(project_root, run_name)
        status = run_status(run_dir, args.epochs)
        action = "fresh"
        cmd = build_fresh_cmd(model, data_yaml, project_root, run_name, args, seed)

        if status == "finished":
            if args.skip_finished:
                print(f"[SKIP] {run_name}: already finished at {run_dir}")
                skipped += 1
                continue
            print(f"[ERROR] {run_name}: finished run exists and --no-skip-finished was set.")
            return 1

        if status in {"partial", "started"}:
            last_pt = run_dir / "weights" / "last.pt"
            if args.resume_incomplete and last_pt.exists():
                action = "resume"
                cmd = build_resume_cmd(last_pt.resolve(), project_root, run_name, args, seed)
            elif args.resume_incomplete and status == "partial":
                print(f"[WARN] {run_name}: partial run found but no last.pt, starting fresh.")
            elif not args.resume_incomplete and status in {"partial", "started"}:
                print(f"[ERROR] {run_name}: existing incomplete run found at {run_dir}.")
                print("        Re-run with --resume-incomplete or clean the run directory.")
                return 1

        runnable_jobs.append((run_name, action, cmd))

    if args.max_runs > 0:
        runnable_jobs = runnable_jobs[: args.max_runs]

    print(f"Project root (locked): {project_root}")
    print(f"Planned jobs: {len(jobs)} | runnable: {len(runnable_jobs)} | skipped: {skipped}")
    success = 0
    failed = 0
    resumed = 0

    for i, (name, action, cmd) in enumerate(runnable_jobs, start=1):
        print(f"[{i}/{len(runnable_jobs)}] {name} ({action})")
        print("  " + " ".join(cmd))
        if args.dry_run:
            continue

        t0 = time.time()
        proc = subprocess.run(cmd, check=False)
        dt = time.time() - t0
        if proc.returncode == 0:
            success += 1
            if action == "resume":
                resumed += 1
            print(f"  -> SUCCESS ({dt:.1f}s)")
        else:
            failed += 1
            print(f"  -> FAILED rc={proc.returncode} ({dt:.1f}s)")
            if not args.continue_on_error:
                return proc.returncode

    print(
        f"Summary: success={success}, resumed={resumed}, failed={failed}, "
        f"skipped={skipped}, total={len(jobs)}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
