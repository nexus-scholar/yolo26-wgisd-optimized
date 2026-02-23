# Experiments Plan: Reviewer-Grade Protocol

## Study Goal

Evaluate whether a custom YOLO26n variant (`UIB + CARAFE + MobileMQA + 16x max downsampling`) improves grape detection on WGISD while preserving low-latency edge viability.

## Research Questions

1. Does the final model improve `mAP@0.5` over baseline YOLO26n under identical training conditions?
2. Which module contributes the most to gains (`16x`, `UIB`, `CARAFE`, `MobileMQA`)?
3. Is the gain robust under severe occlusion and challenging lighting?
4. Does the model remain deployment-efficient (latency/FPS/exportability)?

## Model Set (Ablation Chain)

- `M0`: YOLO26n baseline (default architecture).
- `M1`: `M0 + 16x` max downsampling.
- `M2`: `M1 + UIB`.
- `M3`: `M2 + CARAFE`.
- `M4`: `M3 + MobileMQA` (proposed final model).

All models must use the same training schedule, augmentation policy, image size, optimizer configuration, and stopping policy.

## Dataset and Split Protocol

1. Use 5-fold cross-validation on WGISD with fixed seeds.
2. Keep splits deterministic and logged (`fold_manifest.csv`).
3. Enforce image-level separation (no duplicate image across train/val/test within a fold).
4. Report per-fold metrics and aggregate mean ± std.

Optional external validation:
- Evaluate WGISD-trained models on one unseen grape dataset (zero-shot and/or short fine-tune protocol).

## Metrics and Reporting

### Primary Endpoint
- `mAP@0.5`

### Secondary Endpoints
- `mAP@0.5:0.95`
- precision, recall, F1
- parameters, GFLOPs
- latency (ms/image), FPS
- VRAM usage at inference
- export success (`.onnx`, TensorRT where available)

Report all metrics as:
- mean ± std across folds
- confidence intervals (bootstrap or fold-based CI)

## Statistical Rigor

1. Compare `M4` vs `M0` with paired fold-level testing (e.g., Wilcoxon signed-rank).
2. Report effect size in addition to p-values.
3. Avoid claims based on single best run.
4. Predefine success criteria before training.

Suggested success criteria:
- `M4` improves `mAP@0.5` by at least `+2.0` absolute points vs `M0`.
- Latency increase remains within `<= 2.0x` of baseline (or justified by deployment target).

## Robustness Analysis

Annotate evaluation images into:
- Occlusion: `low (0-30%)`, `moderate (30-60%)`, `severe (>60%)`
- Illumination: `direct sunlight`, `diffuse/overcast`

Report subgroup performance for `M0` and `M4` at minimum.

## SOTA Comparison Rules

Compare against:
- General detectors: YOLOv8n, YOLOv9t, YOLOv10n, YOLOv11n.
- Domain references: GrapeUL-YOLO, CMA-YOLO (literature numbers clearly labeled as external protocol).

Critical rule:
- Separate “reproduced local results” from “reported literature results” in tables.
- Do not claim direct superiority when protocols/hardware differ.

## Deployment Validation

1. Export best `M0` and `M4` checkpoints to ONNX.
2. Benchmark on at least one edge-relevant setup (TensorRT preferred when available).
3. Report preprocessing + inference + postprocessing timing separately.
4. Include batch size, precision mode, and device details in the table footnotes.

## Qualitative Analysis

1. Grad-CAM/attention maps on success and failure cases.
2. False positive/false negative taxonomy (leaf confusion, partial occlusion misses, tiny cluster misses, glare cases).
3. Include at least 20 audited failure examples in appendix material.

## Artifact and Reproducibility Checklist

For each run, save:
- config files
- seed and fold id
- training logs
- metrics JSON/CSV
- checkpoint path
- hardware/software versions

Minimum deliverables before paper drafting:
1. Full ablation table (`M0`..`M4`) with mean ± std.
2. Robustness subgroup table.
3. Deployment benchmark table.
4. Statistical significance summary.
5. Error analysis figure panel.
