
import sys
import json
import csv
import cv2
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from ultralytics import YOLO


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "stenosis_yolo"
)

ORIGINAL_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "arcade"
    / "stenosis"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "results"
    / "yolo26_seg"
    / "training"
    / "weights"
    / "best.pt"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "yolo26_seg"
    / "test_evaluation"
)

IMAGE_DIR = DATASET_ROOT / "images" / "test"
LABEL_DIR = DATASET_ROOT / "labels" / "test"

PREDICTED_MASK_DIR = OUTPUT_ROOT / "predicted_masks"
OVERLAY_DIR = OUTPUT_ROOT / "overlays"
COMPARISON_DIR = OUTPUT_ROOT / "comparisons"


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 512

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.70

DEVICE = 0

# YOLO prediction mask threshold
MASK_THRESHOLD = 0.50

# OpenCV colors (BGR)
GT_COLOR = (0, 255, 0)       # Green
PRED_COLOR = (0, 0, 255)     # Red
OVERLAP_COLOR = (0, 255, 255)  # Yellow

FILL_ALPHA = 0.35


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

def create_directories():

    for directory in [
        PREDICTED_MASK_DIR,
        OVERLAY_DIR,
        COMPARISON_DIR
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# ENVIRONMENT CHECK
# ============================================================

def check_environment():

    print("=" * 65)
    print("YOLO26-SEG TEST EVALUATION")
    print("=" * 65)

    print("PyTorch:", torch.__version__)

    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA is not available.")

    print("GPU:", torch.cuda.get_device_name(0))

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not IMAGE_DIR.exists():

        raise FileNotFoundError(
            f"Test images not found: {IMAGE_DIR}"
        )

    if not LABEL_DIR.exists():

        raise FileNotFoundError(
            f"Test labels not found: {LABEL_DIR}"
        )

    print("Model:", MODEL_PATH)

    print("Test images:", IMAGE_DIR)

    print("=" * 65)


# ============================================================
# LOAD YOLO GROUND-TRUTH POLYGON
# ============================================================

def load_yolo_ground_truth(label_path, width, height):

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    if not label_path.exists():

        return mask

    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as file:

        lines = file.readlines()

    polygons = []

    for line in lines:

        values = line.strip().split()

        if not values:
            continue

        class_id = int(float(values[0]))

        if class_id != 0:
            continue

        coordinates = np.array(
            [float(x) for x in values[1:]],
            dtype=np.float64
        )

        if len(coordinates) < 6 or len(coordinates) % 2 != 0:
            continue

        points = coordinates.reshape(-1, 2)

        points[:, 0] *= width
        points[:, 1] *= height

        points[:, 0] = np.clip(
            points[:, 0], 0, width - 1
        )

        points[:, 1] = np.clip(
            points[:, 1], 0, height - 1
        )

        polygon = np.rint(points).astype(np.int32)

        polygons.append(polygon)

    if polygons:

        cv2.fillPoly(
            mask,
            polygons,
            1
        )

    return mask


# ============================================================
# GET YOLO PREDICTED MASK
# ============================================================

def get_predicted_mask(result, width, height):

    combined_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    if result.masks is None:

        return combined_mask

    masks = result.masks.data.cpu().numpy()

    classes = result.boxes.cls.cpu().numpy()

    for index, prediction_mask in enumerate(masks):

        class_id = int(classes[index])

        if class_id != 0:
            continue

        resized_mask = cv2.resize(
            prediction_mask,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

        binary_mask = (
            resized_mask >= MASK_THRESHOLD
        ).astype(np.uint8)

        combined_mask = np.logical_or(
            combined_mask,
            binary_mask
        ).astype(np.uint8)

    return combined_mask


# ============================================================
# CALCULATE PIXEL-LEVEL METRICS
# ============================================================

def calculate_metrics(gt_mask, pred_mask):

    gt = gt_mask.astype(bool)

    pred = pred_mask.astype(bool)

    TP = np.logical_and(gt, pred).sum()

    FP = np.logical_and(~gt, pred).sum()

    FN = np.logical_and(gt, ~pred).sum()

    TN = np.logical_and(~gt, ~pred).sum()

    # Dice
    dice_denominator = (
        2 * TP + FP + FN
    )

    dice = (
        2 * TP / dice_denominator
        if dice_denominator > 0
        else 1.0
    )

    # IoU
    iou_denominator = TP + FP + FN

    iou = (
        TP / iou_denominator
        if iou_denominator > 0
        else 1.0
    )

    # Precision
    precision_denominator = TP + FP

    precision = (
        TP / precision_denominator
        if precision_denominator > 0
        else 0.0
    )

    # Recall
    recall_denominator = TP + FN

    recall = (
        TP / recall_denominator
        if recall_denominator > 0
        else 0.0
    )

    return {

        "dice": float(dice),

        "iou": float(iou),

        "precision": float(precision),

        "recall": float(recall),

        "TP": int(TP),

        "FP": int(FP),

        "FN": int(FN),

        "TN": int(TN)

    }


# ============================================================
# CREATE VISUALIZATION
# ============================================================

def create_comparison(image, gt_mask, pred_mask):

    output = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2BGR
    )

    gt_only = np.logical_and(
        gt_mask == 1,
        pred_mask == 0
    )

    pred_only = np.logical_and(
        gt_mask == 0,
        pred_mask == 1
    )

    overlap = np.logical_and(
        gt_mask == 1,
        pred_mask == 1
    )

    overlay = output.copy()

    overlay[gt_only] = GT_COLOR

    overlay[pred_only] = PRED_COLOR

    overlay[overlap] = OVERLAP_COLOR

    output = cv2.addWeighted(
        overlay,
        FILL_ALPHA,
        output,
        1 - FILL_ALPHA,
        0
    )

    return output


# ============================================================
# RUN YOLO OFFICIAL VALIDATION METRICS
# ============================================================

def evaluate_map(model):

    print("\n" + "=" * 65)
    print("CALCULATING MASK mAP50 AND MASK mAP50-95")
    print("=" * 65)

    results = model.val(

        data=str(
            DATASET_ROOT / "data.yaml"
        ),

        split="test",

        imgsz=IMAGE_SIZE,

        batch=2,

        conf=0.001,

        iou=IOU_THRESHOLD,

        device=DEVICE,

        workers=0,

        plots=True,

        project=str(OUTPUT_ROOT),

        name="official_yolo_metrics",

        exist_ok=True,

        verbose=True

    )

    metrics = {

        "box_precision": float(
            results.box.mp
        ),

        "box_recall": float(
            results.box.mr
        ),

        "box_map50": float(
            results.box.map50
        ),

        "box_map50_95": float(
            results.box.map
        ),

        "mask_precision": float(
            results.seg.mp
        ),

        "mask_recall": float(
            results.seg.mr
        ),

        "mask_map50": float(
            results.seg.map50
        ),

        "mask_map50_95": float(
            results.seg.map
        )

    }

    return metrics


# ============================================================
# TEST EVALUATION
# ============================================================

def evaluate_test_set(model):

    image_paths = sorted([

        path for path in IMAGE_DIR.iterdir()

        if path.suffix.lower() in [
            ".png", ".jpg", ".jpeg"
        ]

    ])

    if not image_paths:

        raise RuntimeError("No test images found.")

    print("\nTotal test images:", len(image_paths))

    per_image_results = []

    global_TP = 0
    global_FP = 0
    global_FN = 0
    global_TN = 0

    print("\nStarting test prediction...")

    for index, image_path in enumerate(image_paths):

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            print("Cannot read:", image_path.name)

            continue

        height, width = image.shape[:2]

        label_path = (
            LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        # Ground truth
        gt_mask = load_yolo_ground_truth(
            label_path,
            width,
            height
        )

        # Prediction
        prediction_results = model.predict(

            source=str(image_path),

            imgsz=IMAGE_SIZE,

            conf=CONFIDENCE_THRESHOLD,

            iou=IOU_THRESHOLD,

            device=DEVICE,

            retina_masks=True,

            verbose=False

        )

        pred_mask = get_predicted_mask(
            prediction_results[0],
            width,
            height
        )

        # Metrics
        metrics = calculate_metrics(
            gt_mask,
            pred_mask
        )

        global_TP += metrics["TP"]
        global_FP += metrics["FP"]
        global_FN += metrics["FN"]
        global_TN += metrics["TN"]

        per_image_results.append({

            "image": image_path.name,

            "gt_pixels": int(gt_mask.sum()),

            "predicted_pixels": int(pred_mask.sum()),

            **metrics

        })

        # Save predicted mask
        cv2.imwrite(

            str(
                PREDICTED_MASK_DIR
                / f"{image_path.stem}_pred.png"
            ),

            pred_mask * 255

        )

        # Save ground truth overlay
        gt_overlay = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR
        )

        gt_colored = gt_overlay.copy()

        gt_colored[gt_mask == 1] = GT_COLOR

        gt_overlay = cv2.addWeighted(
            gt_colored,
            FILL_ALPHA,
            gt_overlay,
            1 - FILL_ALPHA,
            0
        )

        cv2.imwrite(

            str(
                OVERLAY_DIR
                / f"{image_path.stem}_ground_truth.png"
            ),

            gt_overlay

        )

        # Save comparison
        comparison = create_comparison(
            image,
            gt_mask,
            pred_mask
        )

        cv2.imwrite(

            str(
                COMPARISON_DIR
                / f"{image_path.stem}_comparison.png"
            ),

            comparison

        )

        print(

            f"[{index + 1}/{len(image_paths)}] "
            f"{image_path.name} | "
            f"Dice: {metrics['dice']:.4f} | "
            f"IoU: {metrics['iou']:.4f}"

        )

    # Save per-image CSV
    df = pd.DataFrame(per_image_results)

    csv_path = (
        OUTPUT_ROOT / "per_image_metrics.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    # Macro average
    macro_metrics = {

        "macro_dice": float(df["dice"].mean()),

        "macro_iou": float(df["iou"].mean()),

        "macro_precision": float(
            df["precision"].mean()
        ),

        "macro_recall": float(
            df["recall"].mean()
        )

    }

    # Global pixel metrics
    global_dice = (
        2 * global_TP
        / (2 * global_TP + global_FP + global_FN)
        if (2 * global_TP + global_FP + global_FN) > 0
        else 1.0
    )

    global_iou = (
        global_TP
        / (global_TP + global_FP + global_FN)
        if (global_TP + global_FP + global_FN) > 0
        else 1.0
    )

    global_precision = (
        global_TP / (global_TP + global_FP)
        if (global_TP + global_FP) > 0
        else 0.0
    )

    global_recall = (
        global_TP / (global_TP + global_FN)
        if (global_TP + global_FN) > 0
        else 0.0
    )

    global_metrics = {

        "global_dice": float(global_dice),

        "global_iou": float(global_iou),

        "global_precision": float(global_precision),

        "global_recall": float(global_recall)

    }

    confusion = {

        "TP": int(global_TP),

        "FP": int(global_FP),

        "FN": int(global_FN),

        "TN": int(global_TN)

    }

    return {

        "number_of_test_images": len(df),

        "macro_metrics": macro_metrics,

        "global_metrics": global_metrics,

        "confusion_counts": confusion

    }


# ============================================================
# MAIN
# ============================================================

def main():

    create_directories()

    check_environment()

    print("\nLoading best YOLO26-Seg checkpoint...")

    model = YOLO(str(MODEL_PATH))

    # Pixel-level metrics and saved masks
    pixel_results = evaluate_test_set(model)

    # Official YOLO object-level metrics
    map_results = evaluate_map(model)

    # Final report
    final_results = {

        "model": "YOLO26n-Seg",

        "checkpoint": str(MODEL_PATH),

        "dataset": "ARCADE Stenosis",

        "test_split": "test",

        "confidence_threshold": CONFIDENCE_THRESHOLD,

        "mask_threshold": MASK_THRESHOLD,

        "image_size": IMAGE_SIZE,

        "pixel_level_results": pixel_results,

        "official_yolo_metrics": map_results

    }

    summary_path = (
        OUTPUT_ROOT / "evaluation_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("YOLOv26-SEG TEST EVALUATION COMPLETED")
    print("=" * 65)

    print("\nPIXEL-LEVEL MACRO METRICS")

    for key, value in pixel_results["macro_metrics"].items():

        print(f"{key}: {value:.4f}")

    print("\nGLOBAL PIXEL METRICS")

    for key, value in pixel_results["global_metrics"].items():

        print(f"{key}: {value:.4f}")

    print("\nOFFICIAL YOLO METRICS")

    for key, value in map_results.items():

        print(f"{key}: {value:.4f}")

    print("\nSaved summary:", summary_path)

    print("Saved per-image CSV:", OUTPUT_ROOT / "per_image_metrics.csv")

    print("Predicted masks:", PREDICTED_MASK_DIR)

    print("Overlays:", OVERLAY_DIR)

    print("Comparisons:", COMPARISON_DIR)


if __name__ == "__main__":

    main()
