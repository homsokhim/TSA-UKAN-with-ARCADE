from pathlib import Path
import csv
import json
import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

# Run from project root:
# python experiments/evaluate_yolo26_pixel_metrics_050.py

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = PROJECT_ROOT / "datasets/processed/stenosis_yolo/data.yaml"
MODEL_PATH = PROJECT_ROOT / "results/yolo26_seg/training/weights/best.pt"
OUTPUT_DIR = PROJECT_ROOT / "results/yolo26_seg"

CONF_THRESHOLD = 0.50
MASK_THRESHOLD = 0.50
IMAGE_SIZE = 512
DEVICE = 0 if torch.cuda.is_available() else "cpu"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_test_paths():
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["path"])
    test_entry = Path(cfg["test"])
    image_dir = test_entry if test_entry.is_absolute() else root / test_entry

    parts = list(image_dir.parts)
    if "images" not in parts:
        raise ValueError(f"Expected an 'images' directory in: {image_dir}")
    parts[parts.index("images")] = "labels"
    label_dir = Path(*parts)
    return image_dir, label_dir


def make_gt_mask(label_path, height, width):
    mask = np.zeros((height, width), dtype=np.uint8)
    if not label_path.exists():
        return mask

    with open(label_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            values = line.strip().split()
            if not values:
                continue
            if len(values) < 7 or (len(values) - 1) % 2:
                raise ValueError(f"Invalid polygon at {label_path}:{line_no}")
            points = np.asarray([float(v) for v in values[1:]], dtype=np.float64).reshape(-1, 2)
            points[:, 0] = np.clip(points[:, 0] * width, 0, width - 1)
            points[:, 1] = np.clip(points[:, 1] * height, 0, height - 1)
            points = np.rint(points).astype(np.int32)
            if len(points) >= 3:
                cv2.fillPoly(mask, [points], 1)
    return mask


def scores(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())

    d_dice = 2 * tp + fp + fn
    d_iou = tp + fp + fn
    dice = 1.0 if d_dice == 0 else 2 * tp / d_dice
    iou = 1.0 if d_iou == 0 else tp / d_iou
    precision = 0.0 if tp + fp == 0 else tp / (tp + fp)
    recall = 0.0 if tp + fn == 0 else tp / (tp + fn)
    return {
        "dice": dice, "iou": iou, "precision": precision, "recall": recall,
        "tp": tp, "fp": fp, "fn": fn
    }


def main():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(DATA_YAML)
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    image_dir, label_dir = get_test_paths()
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Test images or labels folder missing: {image_dir}, {label_dir}")

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {image_dir}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Test images: {len(image_paths)}")
    print(f"Image folder: {image_dir}")
    print(f"Label folder: {label_dir}")
    print(f"Confidence threshold: {CONF_THRESHOLD}; mask threshold: {MASK_THRESHOLD}")

    model = YOLO(str(MODEL_PATH))
    predictions = model.predict(
        source=[str(p) for p in image_paths],
        imgsz=IMAGE_SIZE,
        conf=CONF_THRESHOLD,
        device=DEVICE,
        retina_masks=True,
        stream=True,
        verbose=False,
    )

    rows = []
    for i, (image_path, result) in enumerate(zip(image_paths, predictions), start=1):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot read image: {image_path}")
        h, w = image.shape[:2]
        gt = make_gt_mask(label_dir / f"{image_path.stem}.txt", h, w)

        pred = np.zeros((h, w), dtype=np.uint8)
        if result.masks is not None:
            masks = result.masks.data.detach().cpu().numpy()
            for m in masks:
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                pred |= (m >= MASK_THRESHOLD).astype(np.uint8)

        row = {"image": image_path.name, **scores(pred, gt)}
        rows.append(row)
        if i % 25 == 0 or i == len(image_paths):
            print(f"Processed {i}/{len(image_paths)}")

    metric_names = ("dice", "iou", "precision", "recall")
    macro = {k: float(np.mean([r[k] for r in rows])) for k in metric_names}

    total_tp = sum(r["tp"] for r in rows)
    total_fp = sum(r["fp"] for r in rows)
    total_fn = sum(r["fn"] for r in rows)
    micro = {
        "dice": 1.0 if 2 * total_tp + total_fp + total_fn == 0 else 2 * total_tp / (2 * total_tp + total_fp + total_fn),
        "iou": 1.0 if total_tp + total_fp + total_fn == 0 else total_tp / (total_tp + total_fp + total_fn),
        "precision": 0.0 if total_tp + total_fp == 0 else total_tp / (total_tp + total_fp),
        "recall": 0.0 if total_tp + total_fn == 0 else total_tp / (total_tp + total_fn),
    }

    csv_path = OUTPUT_DIR / "yolo26_conf050_mask050_pixel_metrics_per_image.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model": "YOLO26n-Seg",
        "checkpoint": str(MODEL_PATH),
        "test_images": str(image_dir),
        "test_labels": str(label_dir),
        "number_of_test_images": len(rows),
        "confidence_threshold": CONF_THRESHOLD,
        "mask_threshold_applied_to_returned_masks": MASK_THRESHOLD,
        "image_size_argument": IMAGE_SIZE,
        "prediction": "Union of all predicted instance masks per image",
        "ground_truth": "YOLO polygons rasterized at original image dimensions",
        "macro_average_per_image": macro,
        "micro_global_pixels": micro,
        "metric_conventions": {
            "both_masks_empty": "Dice=1 and IoU=1",
            "precision_zero_division": 0,
            "recall_zero_division": 0
        },
        "total_tp_pixels": total_tp,
        "total_fp_pixels": total_fp,
        "total_fn_pixels": total_fn,
        "note": (
            "These are pixel-level binary metrics, not Ultralytics instance mAP. "
            "Ultralytics may return already-binarized masks; in that case applying "
            "0.50 to returned masks does not change their values."
        )
    }

    json_path = OUTPUT_DIR / "yolo26_conf050_mask050_pixel_metrics_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n===== PIXEL-LEVEL MACRO METRICS =====")
    for key in metric_names:
        print(f"{key}: {macro[key]:.6f}")
    print("\nSaved summary:", json_path)
    print("Saved per-image CSV:", csv_path)


if __name__ == "__main__":
    main()
