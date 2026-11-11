
import sys
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_ROOT = (
    PROJECT_ROOT / "datasets" / "arcade" / "stenosis"
)

YOLO_ROOT = (
    PROJECT_ROOT / "datasets" / "processed" / "stenosis_yolo"
)

OUTPUT_ROOT = (
    PROJECT_ROOT / "results" / "coco_vs_yolo_comparison"
)


# ============================================================
# SETTINGS
# ============================================================

SPLITS = ["train", "val", "test"]

CATEGORY_ID = 26
YOLO_CLASS_ID = 0

# Save comparison images for the first N annotated images
MAX_VISUALIZATIONS_PER_SPLIT = 15

# Colors in OpenCV BGR format
COCO_COLOR = (0, 0, 255)       # Red
YOLO_COLOR = (0, 255, 0)       # Green
OVERLAP_COLOR = (0, 255, 255)  # Yellow

FILL_ALPHA = 0.30
THICKNESS = 2


# ============================================================
# LOAD ORIGINAL COCO ANNOTATIONS
# ============================================================

def load_coco_annotations(split):

    json_path = (
        ORIGINAL_ROOT
        / split
        / "annotations"
        / f"{split}.json"
    )

    if not json_path.exists():
        raise FileNotFoundError(json_path)

    with open(json_path, "r", encoding="utf-8") as file:
        coco = json.load(file)

    images = {
        image["id"]: image
        for image in coco["images"]
    }

    annotations = {}

    for ann in coco["annotations"]:

        if ann["category_id"] != CATEGORY_ID:
            continue

        image_id = ann["image_id"]

        annotations.setdefault(image_id, []).append(ann)

    return images, annotations


# ============================================================
# COCO POLYGON TO PIXEL COORDINATES
# ============================================================

def coco_to_polygons(annotations, width, height):

    polygons = []

    for ann in annotations:

        segmentation = ann.get("segmentation", [])

        if not isinstance(segmentation, list):
            continue

        for segment in segmentation:

            if len(segment) < 6 or len(segment) % 2 != 0:
                continue

            points = np.array(
                segment,
                dtype=np.float64
            ).reshape(-1, 2)

            # COCO polygon coordinates are already in pixels.
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)

            polygons.append(
                np.rint(points).astype(np.int32)
            )

    return polygons


# ============================================================
# READ YOLO POLYGON LABELS
# ============================================================

def read_yolo_polygons(label_path, width, height):

    polygons = []

    if not label_path.exists():
        return polygons

    with open(label_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    for line in lines:

        values = line.strip().split()

        if not values:
            continue

        class_id = int(float(values[0]))

        if class_id != YOLO_CLASS_ID:
            continue

        coordinates = np.array(
            [float(x) for x in values[1:]],
            dtype=np.float64
        )

        if len(coordinates) < 6 or len(coordinates) % 2 != 0:
            continue

        points = coordinates.reshape(-1, 2)

        # YOLO normalized coordinates -> pixel coordinates
        points[:, 0] *= width
        points[:, 1] *= height

        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)

        polygons.append(
            np.rint(points).astype(np.int32)
        )

    return polygons


# ============================================================
# CREATE BINARY MASK
# ============================================================

def create_mask(polygons, width, height):

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    if polygons:
        cv2.fillPoly(
            mask,
            polygons,
            1
        )

    return mask


# ============================================================
# CALCULATE DICE AND IOU
# ============================================================

def calculate_metrics(gt_mask, yolo_mask):

    gt = gt_mask.astype(bool)
    pred = yolo_mask.astype(bool)

    intersection = np.logical_and(gt, pred).sum()

    gt_pixels = gt.sum()
    yolo_pixels = pred.sum()

    union = np.logical_or(gt, pred).sum()

    if gt_pixels + yolo_pixels == 0:

        dice = 1.0

    else:

        dice = (
            2.0 * intersection
            / (gt_pixels + yolo_pixels)
        )

    if union == 0:

        iou = 1.0

    else:

        iou = intersection / union

    difference_pixels = np.logical_xor(gt, pred).sum()

    return {
        "dice": dice,
        "iou": iou,
        "gt_pixels": int(gt_pixels),
        "yolo_pixels": int(yolo_pixels),
        "intersection_pixels": int(intersection),
        "difference_pixels": int(difference_pixels)
    }


# ============================================================
# DRAW COMPARISON OVERLAY
# ============================================================

def draw_comparison(image, gt_polygons, yolo_polygons):

    gt_mask = create_mask(
        gt_polygons,
        image.shape[1],
        image.shape[0]
    )

    yolo_mask = create_mask(
        yolo_polygons,
        image.shape[1],
        image.shape[0]
    )

    output = image.copy()

    # COCO only = red
    coco_only = np.logical_and(
        gt_mask == 1,
        yolo_mask == 0
    )

    # YOLO only = green
    yolo_only = np.logical_and(
        gt_mask == 0,
        yolo_mask == 1
    )

    # Overlap = yellow
    overlap = np.logical_and(
        gt_mask == 1,
        yolo_mask == 1
    )

    overlay = output.copy()

    overlay[coco_only] = COCO_COLOR
    overlay[yolo_only] = YOLO_COLOR
    overlay[overlap] = OVERLAP_COLOR

    output = cv2.addWeighted(
        overlay,
        FILL_ALPHA,
        output,
        1 - FILL_ALPHA,
        0
    )

    # Draw polygon boundaries
    if gt_polygons:
        cv2.polylines(
            output,
            gt_polygons,
            True,
            COCO_COLOR,
            THICKNESS
        )

    if yolo_polygons:
        cv2.polylines(
            output,
            yolo_polygons,
            True,
            YOLO_COLOR,
            THICKNESS
        )

    return output, gt_mask, yolo_mask


# ============================================================
# PROCESS ONE SPLIT
# ============================================================

def compare_split(split):

    print("\n" + "=" * 65)
    print(f"COMPARING {split.upper()}")
    print("=" * 65)

    images, annotations = load_coco_annotations(split)

    image_dir = YOLO_ROOT / "images" / split
    label_dir = YOLO_ROOT / "labels" / split

    output_dir = OUTPUT_ROOT / split
    output_dir.mkdir(parents=True, exist_ok=True)

    image_ids = sorted(images.keys())

    results = []

    visualized_count = 0

    for image_id in image_ids:

        image_info = images[image_id]

        image_name = Path(
            image_info["file_name"]
        ).name

        image_path = image_dir / image_name

        label_path = (
            label_dir / f"{Path(image_name).stem}.txt"
        )

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            print(f"Cannot read image: {image_path}")
            continue

        height, width = image.shape[:2]

        # Original COCO annotations
        coco_anns = annotations.get(image_id, [])

        gt_polygons = coco_to_polygons(
            coco_anns,
            width,
            height
        )

        # Converted YOLO annotations
        yolo_polygons = read_yolo_polygons(
            label_path,
            width,
            height
        )

        # Create masks and calculate metrics
        gt_mask = create_mask(
            gt_polygons,
            width,
            height
        )

        yolo_mask = create_mask(
            yolo_polygons,
            width,
            height
        )

        metrics = calculate_metrics(
            gt_mask,
            yolo_mask
        )

        # Polygon counts
        gt_polygon_count = len(gt_polygons)
        yolo_polygon_count = len(yolo_polygons)

        # Number of original COCO annotation objects
        coco_annotation_count = len(coco_anns)

        results.append({

            "image": image_name,

            "coco_annotations": coco_annotation_count,

            "coco_polygons": gt_polygon_count,

            "yolo_polygons": yolo_polygon_count,

            "polygon_count_match": (
                gt_polygon_count == yolo_polygon_count
            ),

            **metrics

        })

        # Save comparison images
        # Save annotated images and selected empty images
        should_save = (
            gt_polygon_count > 0
            and visualized_count < MAX_VISUALIZATIONS_PER_SPLIT
        ) or (
            gt_polygon_count == 0
            and split == "train"
        )

        if should_save:

            color_image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR
            )

            comparison, _, _ = draw_comparison(
                color_image,
                gt_polygons,
                yolo_polygons
            )

            title = (
                f"{image_name} | "
                f"Dice: {metrics['dice']:.4f} | "
                f"IoU: {metrics['iou']:.4f}"
            )

            cv2.putText(
                comparison,
                title,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 0),
                1,
                cv2.LINE_AA
            )

            output_path = (
                output_dir
                / f"{Path(image_name).stem}_comparison.png"
            )

            cv2.imwrite(
                str(output_path),
                comparison
            )

            # Save pixel difference mask
            difference = np.logical_xor(
                gt_mask,
                yolo_mask
            ).astype(np.uint8) * 255

            difference_path = (
                output_dir
                / f"{Path(image_name).stem}_difference.png"
            )

            cv2.imwrite(
                str(difference_path),
                difference
            )

            if gt_polygon_count > 0:
                visualized_count += 1

    # Save per-image results
    df = pd.DataFrame(results)

    csv_path = output_dir / "comparison_metrics.csv"

    df.to_csv(
        csv_path,
        index=False
    )

    # Summary
    summary = {

        "split": split,

        "total_images": len(results),

        "total_coco_annotations": int(
            df["coco_annotations"].sum()
        ),

        "total_coco_polygons": int(
            df["coco_polygons"].sum()
        ),

        "total_yolo_polygons": int(
            df["yolo_polygons"].sum()
        ),

        "polygon_count_mismatches": int(
            (~df["polygon_count_match"]).sum()
        ),

        "mean_dice": float(df["dice"].mean()),

        "mean_iou": float(df["iou"].mean()),

        "total_difference_pixels": int(
            df["difference_pixels"].sum()
        ),

        "exact_mask_matches": int(
            (df["difference_pixels"] == 0).sum()
        )

    }

    summary_path = output_dir / "summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nSPLIT SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(f"\nSaved CSV: {csv_path}")

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("COCO GROUND TRUTH vs YOLO CONVERTED ANNOTATIONS")
    print("=" * 65)

    all_summaries = []

    for split in SPLITS:

        summary = compare_split(split)

        all_summaries.append(summary)

    # Save overall summary
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    overall_path = (
        OUTPUT_ROOT / "overall_summary.json"
    )

    with open(overall_path, "w", encoding="utf-8") as file:

        json.dump(
            all_summaries,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("COMPARISON COMPLETED")
    print("=" * 65)

    print(f"Results folder: {OUTPUT_ROOT}")

    print(f"Overall summary: {overall_path}")


if __name__ == "__main__":
    main()
