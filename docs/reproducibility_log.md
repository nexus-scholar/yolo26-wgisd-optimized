# Reproducibility Log

Record one entry per experiment batch.

## Template

- Date:
- Commit / snapshot identifier:
- Python version:
- Ultralytics version:
- Torch version:
- CUDA version:
- GPU:
- Model variants run:
- Dataset split manifest:
- Command(s):
- Notes / anomalies:

## Entry 2026-02-23 (Fold Generation)

- Date: 2026-02-23
- Commit / snapshot identifier: workspace snapshot (no local `.git` metadata)
- Python version: 3.13.12 (`uv`)
- Ultralytics version: 8.4.14
- Torch version: 2.6.0+cu124
- CUDA version: 12.4 (torch), GPU available
- GPU: Quadro M1200
- Model variants run: N/A (split prep only)
- Dataset split manifest: `results/folds/fold_manifest.csv`
- Command(s):
  - `uv run python scripts/make_folds.py --images-dir "C:\Users\mouadh\Desktop\al_mobilenet\data\wgisd\data" --k 5 --seed 42 --output-dir results\folds --manifest-name fold_manifest.csv --label-mode sibling --path-format absolute --write-fold-yamls`
- Notes / anomalies:
  - Generated 300 samples, 0 missing labels, balanced 60/60/60/60/60 folds.
