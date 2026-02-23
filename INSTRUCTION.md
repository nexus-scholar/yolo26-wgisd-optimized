# Instruction Guide: Reproducible YOLO26n-WGISD Optimization

## Objective

Build and evaluate a WGISD-optimized YOLO26n variant that targets a better accuracy-latency Pareto point than baseline YOLO26n while remaining fully reproducible.

Primary claim to support:
- Improved `mAP@0.5` without unacceptable latency regression.
- Maintained edge deployability (ONNX/TensorRT readiness).

## Non-Negotiable Research Standards

1. No unverifiable results: every reported metric must map to a saved run artifact.
2. No hidden protocol drift: same training pipeline across model variants unless the ablation variable explicitly changes.
3. No data leakage: image-level split integrity must be checked and logged.
4. No patch-only reproducibility: custom model logic must be versioned in this repository.

## Implementation Strategy (Reviewer-Safe)

### Step 0: Freeze Environment

Use pinned dependencies and lockfile:

```powershell
uv sync --frozen
uv run python -c "import ultralytics, torch; print(ultralytics.__version__, torch.__version__)"
```

Log versions in `docs/reproducibility_log.md` for each experiment batch.

### Step 1: Organize Experiment Code

Create/maintain these paths:
- `configs/` for model and training YAML.
- `scripts/` for deterministic training/eval/export commands.
- `results/` for run outputs (metrics, logs, weights, plots).
- `reports/` for paper tables and figures generated from raw results.

### Step 2: Add Custom Modules Safely

Avoid ad-hoc one-off manual edits in `site-packages`.

Required approach:
1. Add an idempotent patch script at `scripts/patch_ultralytics.py`.
2. Script must:
   - Detect installed Ultralytics path.
   - Validate target files exist.
   - Insert `UIB`, `MobileMQA`, and `CARAFE` only if missing.
   - Create `.bak` backups before modification.
   - Print a clear summary of applied changes.
3. Add a corresponding rollback script `scripts/unpatch_ultralytics.py`.

Acceptance check:

```powershell
uv run python scripts/patch_ultralytics.py
uv run python -c "from ultralytics import YOLO; YOLO('configs/yolo26.yaml'); print('model parse ok')"
```

### Step 3: YAML Architecture Update

Update `configs/yolo26.yaml` with the intended ablation-friendly variants:
- `baseline_yolo26n`
- `a_16x_downsample`
- `b_16x_uib`
- `c_16x_uib_carafe`
- `d_16x_uib_carafe_mqa` (final proposal)

Do not use incomplete placeholders. Every layer must have valid `[from, repeats, module, args]` syntax and valid feature-map compatibility.

### Step 4: Pre-Training Structural Validation

Before any training run:

```powershell
uv run python -c "from ultralytics import YOLO; m=YOLO('configs/yolo26.yaml'); print('init ok')"
uv run yolo checks
```

If `Concat` or `Detect` shape errors appear, stop and fix architecture before training.

### Step 5: Deterministic Training Entry Points

Create scripts with fixed seeds and explicit arguments:
- `scripts/train.py`
- `scripts/eval.py`
- `scripts/export.py`

Each training run must record:
- model variant
- seed
- fold id
- hyperparameters
- hardware info
- wall-clock train time

## Experiment Governance

1. Baseline must be rerun locally before comparing to literature.
2. All ablation claims require paired comparisons under identical conditions.
3. Report mean and standard deviation across folds/seeds, not single-run best numbers.
4. Keep raw predictions for later error analysis and significance tests.

## Done Criteria

The implementation phase is complete only when:
1. All planned variants build and train without parser/runtime errors.
2. All folds/seeds finish with saved artifacts.
3. Final comparison table is generated from local results only.
4. Export and inference tests complete on at least one edge-oriented runtime path (ONNX or TensorRT).
