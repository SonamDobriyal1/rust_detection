#!/usr/bin/env python3
"""Create augmented copies of the training split for a prepared YOLO/OBB dataset."""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset import IMAGE_EXTENSIONS, load_yolo_labels, rewrite_data_yaml_path, save_yolo_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy a prepared YOLO dataset and add augmented images/labels to the training split. "
            "Transforms support both bbox and OBB labels."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/rust_obb"),
        help="Prepared YOLO dataset directory containing data.yaml.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/rust_obb_aug"),
        help="Output dataset directory with augmented train split.",
    )
    parser.add_argument("--copies", type=int, default=2, help="Augmented copies to create per train image.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for augmentation choices.")
    parser.add_argument("--overwrite", action="store_true", help="Replace output directory if it exists.")
    parser.add_argument("--hflip-prob", type=float, default=0.5, help="Horizontal flip probability per copy.")
    parser.add_argument("--vflip-prob", type=float, default=0.05, help="Vertical flip probability per copy.")
    parser.add_argument(
        "--rotate90-prob",
        type=float,
        default=0.15,
        help="Probability of one random 90-degree rotation per copy.",
    )
    parser.add_argument("--noise-prob", type=float, default=0.25, help="Gaussian noise probability per copy.")
    parser.add_argument("--blur-prob", type=float, default=0.15, help="Gaussian blur probability per copy.")
    return parser.parse_args()


def clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def transform_obb_points(row: list[float], transform) -> list[float]:
    coords = row[1:]
    transformed: list[float] = []
    for x_coord, y_coord in zip(coords[0::2], coords[1::2], strict=False):
        new_x, new_y = transform(x_coord, y_coord)
        transformed.extend([new_x, new_y])
    return [row[0], *transformed]


def hflip_labels(rows: list[list[float]]) -> list[list[float]]:
    flipped: list[list[float]] = []
    for row in rows:
        if len(row) == 5:
            flipped.append([row[0], 1.0 - row[1], row[2], row[3], row[4]])
        elif len(row) == 9:
            flipped.append(transform_obb_points(row, lambda x_coord, y_coord: (1.0 - x_coord, y_coord)))
        else:
            raise ValueError(f"Unsupported label row length: {len(row)}")
    return flipped


def vflip_labels(rows: list[list[float]]) -> list[list[float]]:
    flipped: list[list[float]] = []
    for row in rows:
        if len(row) == 5:
            flipped.append([row[0], row[1], 1.0 - row[2], row[3], row[4]])
        elif len(row) == 9:
            flipped.append(transform_obb_points(row, lambda x_coord, y_coord: (x_coord, 1.0 - y_coord)))
        else:
            raise ValueError(f"Unsupported label row length: {len(row)}")
    return flipped


def rotate90_labels(rows: list[list[float]], turns_clockwise: int) -> list[list[float]]:
    turns_clockwise %= 4
    rotated = rows
    for _ in range(turns_clockwise):
        next_rows: list[list[float]] = []
        for row in rotated:
            if len(row) == 5:
                next_rows.append([row[0], row[2], 1.0 - row[1], row[4], row[3]])
            elif len(row) == 9:
                next_rows.append(transform_obb_points(row, lambda x_coord, y_coord: (y_coord, 1.0 - x_coord)))
            else:
                raise ValueError(f"Unsupported label row length: {len(row)}")
        rotated = next_rows
    return rotated


def polygon_area(coords: list[float]) -> float:
    points = list(zip(coords[0::2], coords[1::2], strict=False))
    area = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def sanitize_labels(rows: list[list[float]]) -> list[list[float]]:
    sanitized: list[list[float]] = []
    for row in rows:
        class_id = row[0]
        coords = [clip01(value) for value in row[1:]]
        if len(row) == 5:
            if coords[2] <= 0.0 or coords[3] <= 0.0:
                continue
        elif len(row) == 9:
            if polygon_area(coords) <= 1e-8:
                continue
        else:
            raise ValueError(f"Unsupported label row length: {len(row)}")
        sanitized.append([class_id, *coords])
    return sanitized


def augment_image_and_labels(image_path: Path, labels: list[list[float]], rng: random.Random, args: argparse.Namespace):
    from PIL import Image, ImageEnhance, ImageFilter
    import numpy as np

    image = Image.open(image_path).convert("RGB")
    rows = [row[:] for row in labels]

    if rng.random() < args.hflip_prob:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rows = hflip_labels(rows)

    if rng.random() < args.vflip_prob:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        rows = vflip_labels(rows)

    if rng.random() < args.rotate90_prob:
        turns = rng.choice([1, 2, 3])
        image = image.transpose(
            {
                1: Image.Transpose.ROTATE_270,
                2: Image.Transpose.ROTATE_180,
                3: Image.Transpose.ROTATE_90,
            }[turns]
        )
        rows = rotate90_labels(rows, turns_clockwise=turns)

    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.75, 1.25))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.75, 1.30))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.75, 1.25))
    image = ImageEnhance.Sharpness(image).enhance(rng.uniform(0.75, 1.35))

    if rng.random() < args.blur_prob:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.2)))

    if rng.random() < args.noise_prob:
        array = np.asarray(image).astype(np.float32)
        noise = rng.uniform(3.0, 12.0)
        array += np.random.default_rng(rng.randrange(2**32)).normal(0.0, noise, array.shape)
        image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))

    return image, sanitize_labels(rows)


def find_train_images(dataset_dir: Path) -> list[Path]:
    train_images_dir = dataset_dir / "images" / "train"
    return sorted(path for path in train_images_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def main() -> None:
    args = parse_args()

    if args.copies < 1:
        raise ValueError("--copies must be at least 1")
    if not args.dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {args.dataset_dir}")
    if not (args.dataset_dir / "data.yaml").exists():
        raise FileNotFoundError(f"Missing data.yaml in {args.dataset_dir}")
    if args.output_dir.resolve() == args.dataset_dir.resolve():
        raise ValueError("--output-dir must be different from --dataset-dir")
    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.output_dir} already exists. Use --overwrite to replace it.")
        shutil.rmtree(args.output_dir)

    shutil.copytree(args.dataset_dir, args.output_dir)
    rewrite_data_yaml_path(args.output_dir / "data.yaml", args.output_dir)

    rng = random.Random(args.seed)
    source_train_images = find_train_images(args.dataset_dir)
    if not source_train_images:
        raise ValueError(f"No train images found under {args.dataset_dir / 'images' / 'train'}")

    created = 0
    for image_path in source_train_images:
        rel_path = image_path.relative_to(args.dataset_dir / "images" / "train")
        label_path = args.dataset_dir / "labels" / "train" / rel_path.with_suffix(".txt")
        labels = load_yolo_labels(label_path)

        for copy_index in range(args.copies):
            augmented_image, augmented_labels = augment_image_and_labels(image_path, labels, rng, args)
            augmented_rel = rel_path.with_name(f"{rel_path.stem}_aug{copy_index + 1:02d}.jpg")
            output_image = args.output_dir / "images" / "train" / augmented_rel
            output_label = args.output_dir / "labels" / "train" / augmented_rel.with_suffix(".txt")

            output_image.parent.mkdir(parents=True, exist_ok=True)
            augmented_image.save(output_image, quality=94)
            save_yolo_labels(output_label, augmented_labels)
            created += 1

    print(f"Augmented dataset: {args.output_dir}")
    print(f"Original train images: {len(source_train_images)}")
    print(f"Created augmented images: {created}")
    print(f"data.yaml: {args.output_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
