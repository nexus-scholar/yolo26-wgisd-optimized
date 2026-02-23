# YOLO26 WGISD Optimized

Reproducible experiment framework for optimizing YOLO26n on the WGISD grape detection benchmark, with a focus on the accuracy-latency tradeoff for edge deployment.

## Project Goals

- Build and evaluate a custom YOLO26n variant:
  - `UIB + CARAFE + MobileMQA + 16x max downsampling`
- Run reviewer-grade ablations (`M0 -> M4`) under controlled conditions.
- Preserve reproducibility, run traceability, and deployment readiness (ONNX/TensorRT path).

## Repository Layout

- `configs/`: baseline and ablation model YAMLs (`yolo26_wgisd_m0.yaml` ... `m4_mqa.yaml`)
- `scripts/`: patching, split generation, training, ablation orchestration, export, results collection
- `docs/`: experiment plan, implementation summary, reproducibility log, research notes
- `results/`: generated folds and local run outputs
- `reports/`: aggregated CSV tables and report artifacts

## Environment

- Python `>=3.13`
- Package manager: `uv`
- PyTorch CUDA index: `cu124` (configured in `pyproject.toml`)

Install and sync:

```powershell
uv sync --frozen
```

## Quick Start

1. Patch Ultralytics with custom modules:

```powershell
uv run python scripts\patch_ultralytics.py
uv run python scripts\validate_models.py
```

2. Create deterministic 5-fold split artifacts:

```powershell
uv run python scripts\make_folds.py `
  --images-dir "<path-to-wgisd-images>" `
  --k 5 --seed 42 `
  --output-dir results\folds `
  --manifest-name fold_manifest.csv `
  --label-mode sibling `
  --path-format absolute `
  --write-fold-yamls
```

3. Run ablation (auto skip/resume enabled by default):

```powershell
uv run python scripts\run_ablation.py `
  --fold-root results\folds `
  --models configs\yolo26_wgisd_m0.yaml configs\yolo26_wgisd_m1_16x.yaml configs\yolo26_wgisd_m2_uib.yaml configs\yolo26_wgisd_m3_carafe.yaml configs\yolo26_wgisd_m4_mqa.yaml `
  --folds 0 --seeds 42 `
  --epochs 1 --imgsz 512 --batch 1 `
  --project "C:\Users\mouadh\Desktop\yolo26-wgisd-optimized\results\train" `
  --continue-on-error
```

4. Aggregate run metrics:

```powershell
uv run python scripts\collect_results.py `
  --project "C:\Users\mouadh\Desktop\yolo26-wgisd-optimized\results\train" `
  --out reports\ablation_results.csv
```

## Output Path Locking and Resume Semantics

- `scripts/train.py` locks Ultralytics `runs_dir` to the parent of `--project`.
- `scripts/run_ablation.py` behavior:
  - finished run: skipped (`--skip-finished`, default on)
  - incomplete run with `weights/last.pt`: resumed (`--resume-incomplete`, default on)
  - dry planning: `--dry-run`

## Notes for Colab/Kaggle

- Prefer absolute `--project` paths.
- For limited VRAM, use lower `imgsz`/`batch` and set:

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"
```

## Documentation

- Protocol: `docs/EXPERIMENTS_PLAN.md`
- Implementation log: `docs/IMPLEMENTATION_SUMMARY.md`
- Repro log: `docs/reproducibility_log.md`
- Execution guide: `INSTRUCTION.md`
