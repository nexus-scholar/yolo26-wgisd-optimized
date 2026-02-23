# Implementation Summary

## Scope Completed

This update implemented the first reproducible training foundation and split infrastructure for the YOLO26-WGISD project.

## Environment and Reproducibility

- Added reproducibility protocol and research governance documents:
  - `INSTRUCTION.md`
  - `docs/EXPERIMENTS_PLAN.md`
  - `docs/reproducibility_log.md`
- Added stable output directories:
  - `results/`
  - `reports/`

## Model and Patching Infrastructure

- Added safe, idempotent Ultralytics patch tooling:
  - `scripts/patch_ultralytics.py`
  - `scripts/unpatch_ultralytics.py`
- Added model validation utility:
  - `scripts/validate_models.py`
- Added deterministic train/eval/export entrypoints:
  - `scripts/train.py`
  - `scripts/eval.py`
  - `scripts/export.py`

## Ablation Configs Implemented

Five architecture variants were added for planned ablation:
- `configs/yolo26_wgisd_m0.yaml` (baseline)
- `configs/yolo26_wgisd_m1_16x.yaml`
- `configs/yolo26_wgisd_m2_uib.yaml`
- `configs/yolo26_wgisd_m3_carafe.yaml`
- `configs/yolo26_wgisd_m4_mqa.yaml`

All variants were parser-validated after patching Ultralytics.

## Deterministic Fold Generation

- Added:
  - `scripts/make_folds.py`
- Capabilities:
  - Deterministic K-fold assignment (`--k`, `--seed`)
  - Supports `--data-yaml` or direct `--images-dir`
  - Generates:
    - `fold_manifest.csv`
    - per-fold `train.txt` / `val.txt`
    - optional per-fold `data.yaml`
  - Tracks label availability (`label_exists`) in manifest.

### Generated Artifacts (2026-02-23)

- `results/folds/fold_manifest.csv`
- `results/folds/fold_0/train.txt`, `results/folds/fold_0/val.txt`, `results/folds/fold_0/data.yaml`
- `results/folds/fold_1/train.txt`, `results/folds/fold_1/val.txt`, `results/folds/fold_1/data.yaml`
- `results/folds/fold_2/train.txt`, `results/folds/fold_2/val.txt`, `results/folds/fold_2/data.yaml`
- `results/folds/fold_3/train.txt`, `results/folds/fold_3/val.txt`, `results/folds/fold_3/data.yaml`
- `results/folds/fold_4/train.txt`, `results/folds/fold_4/val.txt`, `results/folds/fold_4/data.yaml`

Generated from local WGISD image directory:
- `C:\Users\mouadh\Desktop\al_mobilenet\data\wgisd\data`

Split quality checks:
- Total samples: `300`
- Missing labels: `0`
- Fold balance: `60` samples per fold

## Next Implementation Step

Run the ablation matrix (`M0..M4`) per fold/seed and begin metric aggregation for the reviewer-grade tables defined in `docs/EXPERIMENTS_PLAN.md`.

## Runtime Hardening (2026-02-23)

- Locked run outputs to explicit absolute project paths:
  - `scripts/train.py` now resolves `--project` to an absolute path and updates Ultralytics `runs_dir` to the project parent.
- Added robust run-state handling:
  - `scripts/run_ablation.py` supports:
    - skip finished runs (`--skip-finished`, default on)
    - resume incomplete runs from `last.pt` (`--resume-incomplete`, default on)
- Improved metrics collection robustness:
  - `scripts/collect_results.py` now scans recursively under the project root (supports nested run folders such as `detect/`).
