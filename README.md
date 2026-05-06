# Rust Detection YOLOv8n-OBB Training

This repo is configured for single-class rust detection using the uploaded
Roboflow dataset in `Rust_dataset/`. The dataset uses YOLO oriented bounding
boxes, so train with `yolov8n-obb.pt`.

## Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Layout

The uploaded dataset is expected here:

```text
Rust_dataset/
  data.yaml
  train/images/
  train/labels/
  valid/images/
  valid/labels/
  test/images/
  test/labels/
```

Each label row is OBB format:

```text
class_id x1 y1 x2 y2 x3 y3 x4 y4
```

All label rows are mapped to class `0`, and `Rust_dataset/data.yaml` contains:

```yaml
names:
  0: rust
```

## Prepare Dataset

This copies labels, sanitizes OBB coordinates into `[0, 1]`, symlinks images, and writes a corrected `data.yaml`:

```bash
python3 scripts/prepare_dataset.py \
  --raw-dir Rust_dataset \
  --output-dir data/rust_obb \
  --classes rust \
  --single-class \
  --label-format obb \
  --symlink \
  --overwrite
```

## Optional Augmentation

This creates an augmented training set while preserving OBB labels:

```bash
python3 scripts/augment_dataset.py \
  --dataset-dir data/rust_obb \
  --output-dir data/rust_obb_aug \
  --copies 1 \
  --overwrite
```

Use `data/rust_obb_aug/data.yaml` for training if you run augmentation.

## Train

Train on the prepared dataset:

```bash
python3 scripts/train_yolov8n.py \
  --data data/rust_obb/data.yaml \
  --model yolov8n-obb.pt \
  --task obb \
  --epochs 100 \
  --imgsz 640 \
  --batch 16
```

Train on the augmented dataset:

```bash
python3 scripts/train_yolov8n.py \
  --data data/rust_obb_aug/data.yaml \
  --model yolov8n-obb.pt \
  --task obb \
  --epochs 100 \
  --imgsz 640 \
  --batch 16
```

The best checkpoint is saved under:

```text
runs/obb/rust_yolov8n_obb/weights/best.pt
```

Use `--device cpu` for CPU, `--device 0` for one GPU, and `--batch -1` for Ultralytics auto-batch.
