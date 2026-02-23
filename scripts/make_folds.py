"""Generate deterministic K-fold split artifacts and a fold manifest CSV.

Supports:
1) YOLO data yaml mode via --data-yaml
2) Direct image directory mode via --images-dir
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyYAML is required. Install dependencies with `uv sync`.") from exc

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create deterministic K-fold splits and fold manifest CSV.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-yaml", type=Path, help="Dataset YAML path (Ultralytics format).")
    source.add_argument("--images-dir", type=Path, help="Directory containing images.")

    parser.add_argument("--id-files", type=Path, nargs="*", default=[], help="Optional text files with image IDs.")
    parser.add_argument("--labels-dir", type=Path, default=None, help="Optional labels directory.")
    parser.add_argument(
        "--label-mode",
        choices=["auto", "sibling", "images_to_labels", "none"],
        default="auto",
        help="How to map image paths to label paths.",
    )
    parser.add_argument("--k", type=int, default=5, help="Number of folds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--recursive", action="store_true", help="Recurse when scanning --images-dir.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/folds"), help="Output directory.")
    parser.add_argument("--manifest-name", default="fold_manifest.csv", help="Manifest CSV filename.")
    parser.add_argument(
        "--path-format",
        choices=["absolute", "relative"],
        default="absolute",
        help="Path format used in generated train/val text files.",
    )
    parser.add_argument("--dataset-root", type=Path, default=None, help="Dataset root for relative path rendering.")
    parser.add_argument("--class-names", default="grape", help="Comma-separated class names for per-fold YAMLs.")
    parser.add_argument("--write-fold-yamls", action="store_true", help="Write per-fold data YAML files.")
    return parser.parse_args()


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def normalize(path: Path) -> str:
    return str(path.resolve()).lower()


def try_rel(path: Path, root: Path | None) -> str:
    if root is None:
        return path.as_posix()
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve_data_yaml_paths(data_yaml: Path) -> tuple[list[Path], Path, dict]:
    data_yaml = data_yaml.resolve()
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}

    base = Path(cfg.get("path", "."))
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()

    image_paths: list[Path] = []
    for key in ("train", "val", "test"):
        if key not in cfg:
            continue
        image_paths.extend(expand_entry(cfg[key], base=base, anchor=data_yaml.parent))

    unique = dedupe_paths(image_paths)
    return unique, base, cfg


def expand_entry(entry, base: Path, anchor: Path) -> list[Path]:
    paths: list[Path] = []
    if isinstance(entry, list):
        for e in entry:
            paths.extend(expand_entry(e, base=base, anchor=anchor))
        return paths

    if not isinstance(entry, str):
        return paths

    raw = entry.strip()
    if not raw:
        return paths

    candidates = []
    p = Path(raw)
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.extend([(base / p), (anchor / p), p])

    target = next((c for c in candidates if c.exists()), None)
    if target is None:
        return paths

    if target.is_dir():
        for f in target.rglob("*"):
            if f.is_file() and is_image(f):
                paths.append(f.resolve())
        return paths

    if target.is_file():
        if target.suffix.lower() == ".txt":
            return parse_txt_file(target, search_dirs=[target.parent, base, base / "data", base / "images"])
        if is_image(target):
            return [target.resolve()]
    return paths


def parse_txt_file(txt_path: Path, search_dirs: list[Path]) -> list[Path]:
    out: list[Path] = []
    for raw in txt_path.read_text(encoding="utf-8").splitlines():
        item = raw.strip()
        if not item or item.startswith("#"):
            continue

        p = Path(item)
        if p.suffix.lower() in IMAGE_EXTS:
            candidates = [p] if p.is_absolute() else [txt_path.parent / p, *[d / p for d in search_dirs]]
            resolved = next((c.resolve() for c in candidates if c.exists() and c.is_file()), None)
            if resolved is not None:
                out.append(resolved)
            continue

        # Bare image ID (e.g., "CDY_2031"): resolve against known directories by extension.
        for d in search_dirs:
            for ext in IMAGE_EXTS:
                cand = (d / f"{item}{ext}").resolve()
                if cand.exists():
                    out.append(cand)
                    break
            else:
                continue
            break
    return out


def dedupe_paths(paths: Iterable[Path]) -> list[Path]:
    seen = set()
    out = []
    for p in paths:
        key = normalize(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(p.resolve())
    return out


def filter_by_ids(images: list[Path], id_files: list[Path]) -> list[Path]:
    if not id_files:
        return images
    ids = set()
    for id_file in id_files:
        for raw in id_file.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s and not s.startswith("#"):
                ids.add(Path(s).stem.lower())
    return [p for p in images if p.stem.lower() in ids]


def resolve_label(image_path: Path, labels_dir: Path | None, label_mode: str) -> Path | None:
    if label_mode == "none":
        return None

    if labels_dir is not None:
        return (labels_dir / f"{image_path.stem}.txt").resolve()

    if label_mode in ("auto", "sibling"):
        sibling = image_path.with_suffix(".txt")
        if sibling.exists() or label_mode == "sibling":
            return sibling.resolve()

    if label_mode in ("auto", "images_to_labels"):
        parts = list(image_path.parts)
        lowered = [p.lower() for p in parts]
        if "images" in lowered:
            i = lowered.index("images")
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt").resolve()
        return (image_path.parent.parent / "labels" / f"{image_path.stem}.txt").resolve()

    return image_path.with_suffix(".txt").resolve()


def assign_folds(n_samples: int, k: int, seed: int) -> list[int]:
    if n_samples < k:
        raise ValueError(f"Number of samples ({n_samples}) must be >= k ({k}).")
    idx = list(range(n_samples))
    rng = random.Random(seed)
    rng.shuffle(idx)
    folds = [0] * n_samples
    for rank, original_idx in enumerate(idx):
        folds[original_idx] = rank % k
    return folds


def write_manifest(
    manifest_path: Path,
    records: list[dict[str, str | int]],
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "image_path_abs",
        "image_path_rel",
        "label_path_abs",
        "label_path_rel",
        "label_exists",
        "fold",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def write_fold_files(
    output_dir: Path,
    records: list[dict[str, str | int]],
    k: int,
    path_key: str,
    names: list[str],
    write_fold_yamls: bool,
) -> None:
    for fold in range(k):
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_txt = fold_dir / "train.txt"
        val_txt = fold_dir / "val.txt"

        with train_txt.open("w", encoding="utf-8") as tf, val_txt.open("w", encoding="utf-8") as vf:
            for rec in records:
                path = str(rec[path_key])
                if int(rec["fold"]) == fold:
                    vf.write(path + "\n")
                else:
                    tf.write(path + "\n")

        if write_fold_yamls:
            data_yaml = fold_dir / "data.yaml"
            payload = {
                "train": str(train_txt.resolve()),
                "val": str(val_txt.resolve()),
                "nc": len(names),
                "names": names,
            }
            data_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.k < 2:
        print("ERROR: k must be >= 2")
        return 1

    cfg = {}
    if args.data_yaml:
        if not args.data_yaml.exists():
            print(f"ERROR: data yaml not found: {args.data_yaml}")
            return 1
        images, inferred_root, cfg = resolve_data_yaml_paths(args.data_yaml)
    else:
        if not args.images_dir.exists():
            print(f"ERROR: images dir not found: {args.images_dir}")
            return 1
        images = (
            [p.resolve() for p in args.images_dir.rglob("*") if p.is_file() and is_image(p)]
            if args.recursive
            else [p.resolve() for p in args.images_dir.glob("*") if p.is_file() and is_image(p)]
        )
        inferred_root = args.images_dir.resolve()

    images = dedupe_paths(images)
    images = filter_by_ids(images, [p.resolve() for p in args.id_files if p.exists()])
    if not images:
        print("ERROR: no images found after filtering.")
        return 1

    dataset_root = args.dataset_root.resolve() if args.dataset_root else inferred_root.resolve()
    images = sorted(images, key=lambda p: try_rel(p, dataset_root).lower())
    folds = assign_folds(len(images), args.k, args.seed)

    records: list[dict[str, str | int]] = []
    missing_labels = 0
    for idx, (image_path, fold) in enumerate(zip(images, folds)):
        label_path = resolve_label(image_path, args.labels_dir, args.label_mode)
        label_exists = int(label_path is not None and label_path.exists())
        if not label_exists:
            missing_labels += 1

        records.append(
            {
                "sample_id": image_path.stem,
                "image_path_abs": image_path.resolve().as_posix(),
                "image_path_rel": try_rel(image_path, dataset_root),
                "label_path_abs": label_path.resolve().as_posix() if label_path else "",
                "label_path_rel": try_rel(label_path, dataset_root) if label_path else "",
                "label_exists": label_exists,
                "fold": fold,
            }
        )

    output_dir = args.output_dir.resolve()
    manifest_path = output_dir / args.manifest_name
    write_manifest(manifest_path, records)

    names = []
    if "names" in cfg:
        if isinstance(cfg["names"], dict):
            names = [str(v) for _, v in sorted(cfg["names"].items(), key=lambda kv: int(kv[0]))]
        elif isinstance(cfg["names"], list):
            names = [str(v) for v in cfg["names"]]
    if not names:
        names = [n.strip() for n in args.class_names.split(",") if n.strip()]
    if not names:
        names = ["grape"]

    path_key = "image_path_abs" if args.path_format == "absolute" else "image_path_rel"
    write_fold_files(
        output_dir=output_dir,
        records=records,
        k=args.k,
        path_key=path_key,
        names=names,
        write_fold_yamls=args.write_fold_yamls,
    )

    fold_counts = defaultdict(int)
    for rec in records:
        fold_counts[int(rec["fold"])] += 1

    print(f"Wrote manifest: {manifest_path}")
    print(f"Samples: {len(records)}")
    print(f"Missing labels: {missing_labels}")
    print(f"Fold counts: {dict(sorted(fold_counts.items()))}")
    print(f"Output dir: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
