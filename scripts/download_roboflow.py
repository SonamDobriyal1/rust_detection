#!/usr/bin/env python3
"""Download a Roboflow dataset without putting API keys in source code."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a Roboflow dataset export.")
    parser.add_argument("--workspace", default="rust-detection", help="Roboflow workspace slug.")
    parser.add_argument("--project", default="rust-detection-38s6e", help="Roboflow project slug.")
    parser.add_argument("--version", type=int, default=1, help="Roboflow dataset version.")
    parser.add_argument(
        "--format",
        default="yolov8-obb",
        help="Roboflow export format. Use 'yolov8-obb' for this OBB training pipeline.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Rust_dataset"),
        help="Directory where the downloaded dataset should be placed.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace output directory if it exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY before running this script.")

    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise SystemExit("Missing dependency: run `pip install -r requirements.txt`.") from exc

    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.output_dir} already exists. Use --overwrite to replace it.")
        shutil.rmtree(args.output_dir)

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(args.workspace).project(args.project)
    dataset = project.version(args.version).download(args.format, location=str(args.output_dir))

    print(f"Downloaded Roboflow dataset to: {dataset.location}")
    print("Next step:")
    print(
        "python3 scripts/prepare_dataset.py "
        f"--raw-dir {args.output_dir} --output-dir data/rust_obb "
        "--classes rust --single-class --label-format obb --symlink --overwrite"
    )


if __name__ == "__main__":
    main()
