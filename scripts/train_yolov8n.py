#!/usr/bin/env python3
"""Train a YOLOv8n-OBB model on the prepared rust dataset."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Ultralytics YOLOv8n or YOLOv8n-OBB on a custom dataset.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/rust_obb/data.yaml"),
        help="Path to Ultralytics data.yaml.",
    )
    parser.add_argument("--model", default="yolov8n-obb.pt", help="Starting model checkpoint.")
    parser.add_argument(
        "--task",
        choices=["auto", "detect", "obb"],
        default="obb",
        help="Ultralytics task. Use obb for the uploaded Rust_dataset.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size. Use -1 for Ultralytics auto-batch.")
    parser.add_argument("--device", default=None, help="Device, e.g. cpu, 0, or 0,1. Defaults to Ultralytics auto.")
    parser.add_argument("--workers", type=int, default=4, help="Data loader workers.")
    parser.add_argument("--project", default="runs/obb", help="Output project directory.")
    parser.add_argument("--name", default="rust_yolov8n_obb", help="Run name.")
    parser.add_argument("--seed", type=int, default=42, help="Training seed.")
    parser.add_argument("--patience", type=int, default=30, help="Early-stopping patience.")
    parser.add_argument("--cache", action="store_true", help="Cache images for faster training.")
    parser.add_argument("--resume", action="store_true", help="Resume training from the checkpoint in --model.")
    parser.add_argument("--optimizer", default="auto", help="Optimizer passed to Ultralytics.")
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate. Defaults to Ultralytics setting.")
    parser.add_argument("--close-mosaic", type=int, default=10, help="Disable mosaic for final N epochs.")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision.")
    return parser.parse_args()

def main() -> None:
    args = parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset YAML does not exist: {args.data}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Missing dependency: install with `pip install -r requirements.txt`.") from exc

    model_task = None if args.task == "auto" else args.task
    model = YOLO(args.model, task=model_task)
    train_kwargs = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "seed": args.seed,
        "patience": args.patience,
        "cache": args.cache,
        "resume": args.resume,
        "optimizer": args.optimizer,
        "close_mosaic": args.close_mosaic,
        "amp": not args.no_amp,
        "plots": True,
        "val": True,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device
    if args.lr0 is not None:
        train_kwargs["lr0"] = args.lr0

    results = model.train(**train_kwargs)
    save_dir = getattr(results, "save_dir", None)
    if save_dir is None and getattr(model, "trainer", None) is not None:
        save_dir = getattr(model.trainer, "save_dir", None)

    if save_dir is None:
        print("Training complete.")
        return

    save_dir = Path(save_dir)
    print(f"Training complete. Results saved to: {save_dir}")
    print(f"Best checkpoint: {save_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
  