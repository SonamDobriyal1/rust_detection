#!/usr/bin/env python3
"""Prepare the uploaded Rust_dataset for Ultralytics OBB training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset import prepare_yolo_dataset, read_class_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a YOLO dataset. Supports standard bbox labels and OBB labels "
            "with rows: class_id x1 y1 x2 y2 x3 y3 x4 y4."
        )
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("Rust_dataset"), help="Raw dataset directory.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/rust_obb"),
        help="Prepared Ultralytics dataset directory.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Class names in class-id order. Defaults to classes.txt, data.yaml, then 'rust'.",
    )
    parser.add_argument(
        "--classes-file",
        type=Path,
        default=None,
        help="Optional file with one class name per line. Defaults to <raw-dir>/classes.txt when present.",
    )
    parser.add_argument(
        "--label-format",
        choices=["auto", "bbox", "obb"],
        default="auto",
        help="Label format. Auto-detected from label row length by default.",
    )
    parser.add_argument(
        "--no-clip-labels",
        action="store_true",
        help="Do not clip normalized coordinates into [0, 1].",
    )
    parser.add_argument(
        "--single-class",
        action="store_true",
        help="Map every label row to class 0. Use this for rust-vs-background training.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio for flat datasets.")
    parser.add_argument("--test-ratio", type=float, default=0.0, help="Test ratio for flat datasets.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for flat dataset splitting.")
    parser.add_argument("--symlink", action="store_true", help="Symlink files instead of copying them.")
    parser.add_argument("--overwrite", action="store_true", help="Replace the output directory if it exists.")
    parser.add_argument(
        "--no-empty-labels",
        action="store_true",
        help="Fail when an image has no matching label file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    classes_file = args.classes_file or args.raw_dir / "classes.txt"
    class_names = read_class_names(classes_file=classes_file, names=args.classes, data_yaml=args.raw_dir / "data.yaml")
    if args.single_class:
        class_names = [args.classes[0] if args.classes else "rust"]

    try:
        prepared = prepare_yolo_dataset(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            class_names=class_names,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            symlink=args.symlink,
            overwrite=args.overwrite,
            allow_empty_labels=not args.no_empty_labels,
            label_format=args.label_format,
            clip_labels=not args.no_clip_labels,
            collapse_to_single_class=args.single_class,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    print(f"Prepared dataset: {prepared.root}")
    print(f"data.yaml: {prepared.data_yaml}")
    print(f"label format: {prepared.label_format}")
    print(f"classes: {', '.join(prepared.class_names)}")
    print(
        "images: "
        f"train={prepared.counts['train']} "
        f"val={prepared.counts['val']} "
        f"test={prepared.counts['test']}"
    )


if __name__ == "__main__":
    main()
