# Colab Cell-by-Cell Guide

This guide is a copy-paste runbook for running this repository on Google Colab with GPU.

## Cell 1 (Markdown)

```markdown
# YOLO26 WGISD - Colab Run
This notebook sets up the repo, installs dependencies with `uv`, patches Ultralytics custom modules, generates folds, and runs ablations.
```

## Cell 2 (Code) - Runtime sanity check

```python
!nvidia-smi
import sys, platform
print("Python:", sys.version)
print("Platform:", platform.platform())
```

## Cell 3 (Code) - Mount Google Drive (recommended)

```python
from google.colab import drive
drive.mount("/content/drive")
```

## Cell 4 (Code) - Clone repository

```bash
%%bash
set -e
cd /content
# Replace with your URL if needed
if [ ! -d yolo26-wgisd-optimized ]; then
  git clone <YOUR_REPO_URL> yolo26-wgisd-optimized
fi
cd yolo26-wgisd-optimized
git status --short --branch
```

## Cell 5 (Code) - Install `uv` and sync environment

```bash
%%bash
set -e
cd /content/yolo26-wgisd-optimized
pip install -q uv
uv --version
# Colab Python may be <3.13; this uses uv-managed Python
uv python install 3.13
uv sync
```

## Cell 6 (Code) - Patch Ultralytics and validate models

```bash
%%bash
set -e
cd /content/yolo26-wgisd-optimized
uv run --python 3.13 python scripts/patch_ultralytics.py
uv run --python 3.13 python scripts/validate_models.py
```

## Cell 7 (Markdown)

```markdown
## Dataset requirement
`scripts/make_folds.py` expects image files and labels.

Recommended format:
- images in one folder
- matching YOLO labels as sibling `.txt` files (same basename)
```

## Cell 8 (Code) - Set dataset and output paths

```python
# Update these paths to your Drive layout
DATA_IMAGES_DIR = "/content/drive/MyDrive/wgisd/data"        # image folder
RUN_OUTPUT_ROOT = "/content/drive/MyDrive/yolo26_runs/train" # absolute locked project root
FOLDS_DIR = "/content/yolo26-wgisd-optimized/results/folds"
```

## Cell 9 (Code) - Generate deterministic 5-fold split

```bash
%%bash
set -e
cd /content/yolo26-wgisd-optimized
uv run --python 3.13 python scripts/make_folds.py \
  --images-dir "/content/drive/MyDrive/wgisd/data" \
  --k 5 --seed 42 \
  --output-dir results/folds \
  --manifest-name fold_manifest.csv \
  --label-mode sibling \
  --path-format absolute \
  --write-fold-yamls
```

## Cell 10 (Code) - Memory safety env vars

```python
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
os.environ["MPLBACKEND"] = "Agg"
print("PYTORCH_CUDA_ALLOC_CONF =", os.environ["PYTORCH_CUDA_ALLOC_CONF"])
print("MPLBACKEND =", os.environ["MPLBACKEND"])
```

## Cell 11 (Code) - Smoke run (recommended first)

```bash
%%bash
set -e
cd /content/yolo26-wgisd-optimized
uv run --python 3.13 python scripts/run_ablation.py \
  --fold-root results/folds \
  --models \
    configs/yolo26_wgisd_m0.yaml \
    configs/yolo26_wgisd_m1_16x.yaml \
    configs/yolo26_wgisd_m2_uib.yaml \
    configs/yolo26_wgisd_m3_carafe.yaml \
    configs/yolo26_wgisd_m4_mqa.yaml \
  --folds 0 \
  --seeds 42 \
  --epochs 1 \
  --imgsz 512 \
  --batch 1 \
  --workers 2 \
  --device 0 \
  --fraction 0.10 \
  --project "/content/drive/MyDrive/yolo26_runs/train" \
  --continue-on-error
```

## Cell 12 (Markdown)

```markdown
### Resume behavior
Re-running the same command will:
- skip finished runs
- resume incomplete runs from `weights/last.pt`
```

## Cell 13 (Code) - Full run template

```bash
%%bash
set -e
cd /content/yolo26-wgisd-optimized
uv run --python 3.13 python scripts/run_ablation.py \
  --fold-root results/folds \
  --models \
    configs/yolo26_wgisd_m0.yaml \
    configs/yolo26_wgisd_m1_16x.yaml \
    configs/yolo26_wgisd_m2_uib.yaml \
    configs/yolo26_wgisd_m3_carafe.yaml \
    configs/yolo26_wgisd_m4_mqa.yaml \
  --folds all \
  --seeds 42 \
  --epochs 100 \
  --imgsz 512 \
  --batch 1 \
  --workers 2 \
  --device 0 \
  --fraction 1.0 \
  --project "/content/drive/MyDrive/yolo26_runs/train" \
  --continue-on-error
```

## Cell 14 (Code) - Collect metrics table

```bash
%%bash
set -e
cd /content/yolo26-wgisd-optimized
uv run --python 3.13 python scripts/collect_results.py \
  --project "/content/drive/MyDrive/yolo26_runs/train" \
  --out reports/ablation_results.csv
```

## Cell 15 (Code) - Save report copy to Drive

```bash
%%bash
set -e
cp /content/yolo26-wgisd-optimized/reports/ablation_results.csv /content/drive/MyDrive/yolo26_runs/ablation_results.csv
ls -lh /content/drive/MyDrive/yolo26_runs/ablation_results.csv
```

## Cell 16 (Code) - Optional: export best checkpoint

```bash
%%bash
set -e
cd /content/yolo26-wgisd-optimized
# Replace with an actual best.pt path from your run directory
BEST_PT="/content/drive/MyDrive/yolo26_runs/train/yolo26_wgisd_m4_mqa_fold0_seed42/weights/best.pt"
uv run --python 3.13 python scripts/export.py \
  --weights "$BEST_PT" \
  --format onnx \
  --imgsz 512 \
  --device 0 \
  --opset 17 \
  --dynamic
```

## Troubleshooting

- OOM on `M3`/`M4`:
  - reduce `--imgsz` (e.g., `448`)
  - keep `--batch 1`
  - keep `PYTORCH_CUDA_ALLOC_CONF` set
- If Colab disconnects:
  - reconnect and rerun Cells 4, 5, 6, 10, then rerun Cell 13
  - run-state logic will skip/resume automatically.
