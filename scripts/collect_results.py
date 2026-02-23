"""Collect training results into one CSV for ablation reporting."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_name(name: str) -> tuple[str, str, str]:
    # Expected: <model_id>_fold<k>_seed<s>
    model_id = name
    fold = ""
    seed = ""
    parts = name.split("_")
    for i, p in enumerate(parts):
        if p.startswith("fold"):
            fold = p.replace("fold", "")
            model_id = "_".join(parts[:i])
            if i + 1 < len(parts) and parts[i + 1].startswith("seed"):
                seed = parts[i + 1].replace("seed", "")
            break
    return model_id, fold, seed


def parse_results_csv(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = list(csv.DictReader(f))
    if not reader:
        return {}
    return {k: str(v) for k, v in reader[-1].items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect YOLO training runs into a summary CSV.")
    parser.add_argument("--project", type=Path, default=Path("results/train"), help="Train project directory.")
    parser.add_argument("--out", type=Path, default=Path("reports/ablation_results.csv"), help="Output CSV path.")
    args = parser.parse_args()

    project = args.project.resolve()
    if not project.exists():
        print(f"ERROR: project path not found: {project}")
        return 1

    records = []
    result_files = sorted(project.rglob("results.csv"))
    for results_csv in result_files:
        run_dir = results_csv.parent
        metadata_json = run_dir / "run_metadata.json"

        metrics = parse_results_csv(results_csv)
        model_id, fold, seed = parse_name(run_dir.name)
        metadata = {}
        if metadata_json.exists():
            try:
                metadata = json.loads(metadata_json.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                metadata = {}

        record = {
            "run_name": run_dir.name,
            "model_id": model_id,
            "fold": fold,
            "seed": seed,
            "elapsed_seconds": str(metadata.get("elapsed_seconds", "")),
            "save_dir": str(run_dir.resolve()),
            "weights_best": str((run_dir / "weights" / "best.pt").resolve()) if (run_dir / "weights" / "best.pt").exists() else "",
        }
        record.update(metrics)
        records.append(record)

    if not records:
        print("No training runs found.")
        return 0

    fieldnames = sorted({k for r in records for k in r.keys()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Wrote {len(records)} run rows to: {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
