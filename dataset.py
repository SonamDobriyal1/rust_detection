"""Utilities for preparing YOLO detection and OBB datasets for Ultralytics.

This project currently uses a Roboflow YOLOv8-OBB export:

    Rust_dataset/
      data.yaml
      train/images/*.jpg
      train/labels/*.txt
      valid/images/*.jpg
      valid/labels/*.txt
      test/images/*.jpg
      test/labels/*.txt

Supported label formats:

    bbox: class_id x_center y_center width height
    obb:  class_id x1 y1 x2 y2 x3 y3 x4 y4

All coordinates are normalized to image size. Roboflow OBB exports can contain
very small values outside [0, 1], so preparation can clip them before training.
"""

from __future__ import annotations

import ast
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

IMAGE_EXTENSIONS = {".bmp", ".dng", ".heic", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
LABEL_FORMAT_LENGTHS = {"bbox": 5, "obb": 9}
SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}


@dataclass(frozen=True)
class DatasetItem:
    image_path: Path
    label_path: Path | None
    rel_path: Path
    split: str | None = None


@dataclass(frozen=True)
class PreparedDataset:
    root: Path
    data_yaml: Path
    counts: dict[str, int]
    class_names: list[str]
    label_format: str


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def polygon_area(coords: Sequence[float]) -> float:
    points = list(zip(coords[0::2], coords[1::2], strict=False))
    area = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def parse_data_yaml_names(data_yaml: Path | None) -> list[str]:
    """Read class names from a simple Ultralytics/Roboflow data.yaml file."""
    if not data_yaml or not data_yaml.exists():
        return []

    lines = data_yaml.read_text().splitlines()
    names: dict[int, str] = {}
    in_names = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("names:"):
            in_names = True
            inline = line.split(":", 1)[1].strip()
            if inline:
                try:
                    parsed = ast.literal_eval(inline)
                except (SyntaxError, ValueError):
                    parsed = None
                if isinstance(parsed, list):
                    return [str(name) for name in parsed]
                if isinstance(parsed, dict):
                    return [str(parsed[idx]) for idx in sorted(parsed)]
            continue

        if in_names:
            if not raw_line.startswith((" ", "\t")):
                break
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip().strip("'\"")
            value = value.strip().strip("'\"")
            if key.isdigit() and value:
                names[int(key)] = value

    return [names[idx] for idx in sorted(names)] if names else []


def read_class_names(
    classes_file: Path | None,
    names: Sequence[str] | None,
    data_yaml: Path | None = None,
) -> list[str]:
    """Resolve class names from CLI values, classes.txt, data.yaml, or a rust default."""
    if names:
        return [name.strip() for name in names if name.strip()]

    if classes_file and classes_file.exists():
        class_names = [line.strip() for line in classes_file.read_text().splitlines() if line.strip()]
        if class_names:
            return class_names

    data_yaml_names = parse_data_yaml_names(data_yaml)
    if data_yaml_names:
        return data_yaml_names

    return ["rust"]


def load_yolo_labels(label_path: Path, expected_length: int | None = None) -> list[list[float]]:
    """Read a YOLO txt file as float rows."""
    if not label_path.exists():
        return []

    rows: list[list[float]] = []
    for line_number, raw_line in enumerate(label_path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        if expected_length is not None and len(parts) != expected_length:
            raise ValueError(f"{label_path}:{line_number} expected {expected_length} values, found {len(parts)}")
        if expected_length is None and len(parts) not in LABEL_FORMAT_LENGTHS.values():
            raise ValueError(f"{label_path}:{line_number} expected 5 bbox values or 9 OBB values, found {len(parts)}")

        class_id = int(float(parts[0]))
        values = [float(value) for value in parts[1:]]
        rows.append([float(class_id), *values])
    return rows


def save_yolo_labels(label_path: Path, rows: Iterable[Sequence[float]]) -> None:
    """Write YOLO rows with stable, compact float formatting."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for row in rows:
        if len(row) not in LABEL_FORMAT_LENGTHS.values():
            raise ValueError(f"YOLO label rows must contain 5 or 9 values, got {len(row)}")
        class_id = int(row[0])
        coords = " ".join(f"{float(value):.6f}".rstrip("0").rstrip(".") for value in row[1:])
        lines.append(f"{class_id} {coords}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def infer_label_format(items: Sequence[DatasetItem]) -> str:
    row_lengths: set[int] = set()
    for item in items:
        if item.label_path is None:
            continue
        for row in load_yolo_labels(item.label_path):
            row_lengths.add(len(row))
            if len(row_lengths) > 1:
                raise ValueError(f"Mixed label row lengths found: {sorted(row_lengths)}")

    if not row_lengths:
        return "bbox"
    row_length = row_lengths.pop()
    for label_format, expected_length in LABEL_FORMAT_LENGTHS.items():
        if row_length == expected_length:
            return label_format
    raise ValueError(f"Unsupported YOLO label row length: {row_length}")


def validate_and_sanitize_labels(
    label_path: Path,
    class_names: Sequence[str],
    label_format: str,
    clip_labels: bool,
    collapse_to_single_class: bool = False,
) -> list[list[float]]:
    """Validate labels, optionally clipping normalized coordinates into [0, 1]."""
    expected_length = LABEL_FORMAT_LENGTHS[label_format]
    sanitized: list[list[float]] = []

    for row_index, row in enumerate(load_yolo_labels(label_path, expected_length=expected_length), start=1):
        class_id = int(row[0])
        coords = row[1:]

        if collapse_to_single_class:
            class_id = 0

        if class_id < 0:
            raise ValueError(f"{label_path}:{row_index} class id must be non-negative")
        if class_id >= len(class_names):
            raise ValueError(
                f"{label_path}:{row_index} class id {class_id} has no class name. "
                f"Pass --classes with at least {class_id + 1} names."
            )

        if clip_labels:
            coords = [clip01(value) for value in coords]
        elif not all(0.0 <= value <= 1.0 for value in coords):
            raise ValueError(f"{label_path}:{row_index} label coordinates must be normalized to [0, 1]")

        if label_format == "bbox":
            width, height = coords[2], coords[3]
            if width <= 0.0 or height <= 0.0:
                raise ValueError(f"{label_path}:{row_index} width and height must be greater than 0")
        elif polygon_area(coords) <= 1e-8:
            continue

        sanitized.append([float(class_id), *coords])

    return sanitized


def write_data_yaml(root: Path, class_names: Sequence[str], include_test: bool) -> Path:
    """Write the Ultralytics data.yaml file for the prepared dataset."""
    data_yaml = root / "data.yaml"
    lines = [
        f"path: {json.dumps(str(root.resolve()))}",
        "train: images/train",
        "val: images/val",
    ]
    if include_test:
        lines.append("test: images/test")
    lines.append("names:")
    for idx, name in enumerate(class_names):
        lines.append(f"  {idx}: {json.dumps(name)}")
    data_yaml.write_text("\n".join(lines) + "\n")
    return data_yaml


def rewrite_data_yaml_path(data_yaml: Path, new_root: Path) -> None:
    """Update the path entry in a data.yaml produced by this project."""
    lines = data_yaml.read_text().splitlines()
    updated = False
    for index, line in enumerate(lines):
        if line.startswith("path:"):
            lines[index] = f"path: {json.dumps(str(new_root.resolve()))}"
            updated = True
            break
    if not updated:
        lines.insert(0, f"path: {json.dumps(str(new_root.resolve()))}")
    data_yaml.write_text("\n".join(lines) + "\n")


def discover_dataset_items(raw_dir: Path) -> tuple[list[DatasetItem], bool]:
    """Discover images and matching labels from flat, YOLO, or Roboflow layouts."""
    split_items: list[DatasetItem] = []

    for split_name, normalized_split in SPLIT_ALIASES.items():
        candidates = [
            (raw_dir / "images" / split_name, raw_dir / "labels" / split_name),
            (raw_dir / split_name / "images", raw_dir / split_name / "labels"),
        ]
        for split_images_root, split_labels_root in candidates:
            if not split_images_root.exists():
                continue

            for image_path in sorted(path for path in split_images_root.rglob("*") if is_image(path)):
                rel_path = image_path.relative_to(split_images_root)
                label_path = split_labels_root / rel_path.with_suffix(".txt")
                split_items.append(
                    DatasetItem(
                        image_path=image_path,
                        label_path=label_path if label_path.exists() else None,
                        rel_path=rel_path,
                        split=normalized_split,
                    )
                )

    if split_items:
        return split_items, True

    images_root = raw_dir / "images" if (raw_dir / "images").exists() else raw_dir
    labels_root = raw_dir / "labels" if (raw_dir / "labels").exists() else raw_dir
    flat_items: list[DatasetItem] = []
    for image_path in sorted(path for path in images_root.rglob("*") if is_image(path)):
        rel_path = image_path.relative_to(images_root)
        label_path = labels_root / rel_path.with_suffix(".txt")
        flat_items.append(
            DatasetItem(
                image_path=image_path,
                label_path=label_path if label_path.exists() else None,
                rel_path=rel_path,
            )
        )
    return flat_items, False


def split_items(
    items: Sequence[DatasetItem],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[DatasetItem]]:
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("--val-ratio must be in the range [0, 1)")
    if not 0.0 <= test_ratio < 1.0:
        raise ValueError("--test-ratio must be in the range [0, 1)")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("--val-ratio + --test-ratio must be less than 1")

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    test_count = int(round(total * test_ratio))
    val_count = int(round(total * val_ratio))

    test_items = shuffled[:test_count]
    val_items = shuffled[test_count : test_count + val_count]
    train_items = shuffled[test_count + val_count :]
    return {"train": train_items, "val": val_items, "test": test_items}


def grouped_existing_splits(items: Sequence[DatasetItem]) -> dict[str, list[DatasetItem]]:
    grouped = {"train": [], "val": [], "test": []}
    for item in items:
        if item.split is None:
            raise ValueError("Existing split item is missing a split value")
        grouped[item.split].append(item)
    return grouped


def copy_or_link_file(src: Path, dst: Path, symlink: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if symlink:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def prepare_yolo_dataset(
    raw_dir: Path,
    output_dir: Path,
    class_names: Sequence[str],
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = 42,
    symlink: bool = False,
    overwrite: bool = False,
    allow_empty_labels: bool = True,
    label_format: str = "auto",
    clip_labels: bool = True,
    collapse_to_single_class: bool = False,
) -> PreparedDataset:
    raw_dir = raw_dir.resolve()
    output_dir = output_dir.resolve()

    if label_format not in {"auto", *LABEL_FORMAT_LENGTHS}:
        raise ValueError("--label-format must be one of: auto, bbox, obb")
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {raw_dir}")

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{output_dir} already exists. Use --overwrite to replace it.")
        shutil.rmtree(output_dir)

    items, has_existing_splits = discover_dataset_items(raw_dir)
    if not items:
        raise ValueError(f"No images found under {raw_dir}")

    resolved_label_format = infer_label_format(items) if label_format == "auto" else label_format
    grouped = grouped_existing_splits(items) if has_existing_splits else split_items(items, val_ratio, test_ratio, seed)
    if not grouped["train"]:
        raise ValueError("No training images found after splitting")
    if not grouped["val"]:
        raise ValueError("No validation images found after splitting. Lower --val-ratio only if you provide val images.")

    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for split, split_items_list in grouped.items():
        for item in split_items_list:
            dst_image = output_dir / "images" / split / item.rel_path
            dst_label = output_dir / "labels" / split / item.rel_path.with_suffix(".txt")

            copy_or_link_file(item.image_path, dst_image, symlink)
            if item.label_path is None:
                if not allow_empty_labels:
                    raise FileNotFoundError(f"Missing label for {item.image_path}")
                save_yolo_labels(dst_label, [])
            else:
                rows = validate_and_sanitize_labels(
                    item.label_path,
                    class_names=class_names,
                    label_format=resolved_label_format,
                    clip_labels=clip_labels,
                    collapse_to_single_class=collapse_to_single_class,
                )
                save_yolo_labels(dst_label, rows)

    include_test = bool(grouped["test"])
    data_yaml = write_data_yaml(output_dir, class_names, include_test=include_test)
    counts = {split: len(values) for split, values in grouped.items()}
    return PreparedDataset(
        root=output_dir,
        data_yaml=data_yaml,
        counts=counts,
        class_names=list(class_names),
        label_format=resolved_label_format,
    )
