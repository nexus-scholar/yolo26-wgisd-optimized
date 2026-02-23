"""Restore Ultralytics files from .bak backups created by patch_ultralytics.py."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import ultralytics


def backup_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".bak")


def restore_file(path: Path, dry_run: bool, delete_backups: bool) -> tuple[bool, str]:
    bak = backup_path(path)
    if not bak.exists():
        return False, "no backup found"

    if not dry_run:
        shutil.copy2(bak, path)
        if delete_backups:
            bak.unlink()
    return True, "restored from backup" + (" and deleted backup" if delete_backups else "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Rollback custom Ultralytics patch using backup files.")
    parser.add_argument("--dry-run", action="store_true", help="Preview rollback without writing files.")
    parser.add_argument(
        "--delete-backups",
        action="store_true",
        help="Delete .bak files after successful restore.",
    )
    args = parser.parse_args()

    ultra_dir = Path(ultralytics.__file__).resolve().parent
    files = (
        ultra_dir / "nn" / "modules" / "block.py",
        ultra_dir / "nn" / "modules" / "__init__.py",
        ultra_dir / "nn" / "tasks.py",
    )

    print(f"Ultralytics path: {ultra_dir}")
    if args.dry_run:
        print("Running in dry-run mode (no files will be written).")

    restored_any = False
    for path in files:
        changed, note = restore_file(path, dry_run=args.dry_run, delete_backups=args.delete_backups)
        restored_any = restored_any or changed
        status = "RESTORED" if changed else "SKIPPED"
        print(f"[{status}] {path.name}: {note}")

    if restored_any:
        print("SUCCESS: rollback completed.")
    else:
        print("No rollback performed (no backups found).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
