"""Validate that model YAML variants parse successfully in Ultralytics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

DEFAULT_CONFIGS = [
    "configs/yolo26_wgisd_m0.yaml",
    "configs/yolo26_wgisd_m1_16x.yaml",
    "configs/yolo26_wgisd_m2_uib.yaml",
    "configs/yolo26_wgisd_m3_carafe.yaml",
    "configs/yolo26_wgisd_m4_mqa.yaml",
]


def validate_config(path: Path) -> tuple[bool, str]:
    try:
        model = YOLO(str(path))
        _ = model.model  # Ensures model graph is built.
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Ultralytics model YAML files.")
    parser.add_argument("configs", nargs="*", default=DEFAULT_CONFIGS, help="Model config file paths.")
    args = parser.parse_args()

    failures = []
    for cfg in args.configs:
        path = Path(cfg)
        if not path.exists():
            failures.append((cfg, "file not found"))
            print(f"[FAIL] {cfg}: file not found")
            continue

        ok, message = validate_config(path)
        if ok:
            print(f"[OK]   {cfg}: {message}")
        else:
            failures.append((cfg, message))
            print(f"[FAIL] {cfg}: {message}")

    if failures:
        print(f"\nValidation failed for {len(failures)} config(s).")
        return 1

    print("\nAll model configs validated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
