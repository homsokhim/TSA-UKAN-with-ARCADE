
import json
import csv
import random
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "datasets" / "arcade" / "stenosis"

RESULT_ROOT = PROJECT_ROOT / "results" / "annotation_quality"

SPLITS = ["train", "val", "test"]

STENOSIS_CATEGORY_ID = 26

SAMPLES_PER_SPLIT = 20

RANDOM_SEED = 42

EXPECTED_IMAGE_SIZE = (512, 512)


# ============================================================
# 2. CREATE OUTPUT DIRECTORIES
# ============================================================

RESULT_ROOT.mkdir(parents=True, exist_ok=True)

for split in SPLITS:
    (RESULT_ROOT / split).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 3. VALIDATE POLYGON
# ============================================================

def validate_polygon(polygon, width, height):

    errors = []

    if not isinstance(polygon, list):
        return False, ["Polygon is not a list"]

    if len(polygon) < 6:
        return False, ["Polygon has fewer than 3 points"]

    if len(polygon) % 2 != 0:
        return False, ["Polygon has an odd number of coordinates"]

    coordinates = np.asarray(polygon, dtype=np.float64)

    if not np.all(np.isfinite(coordinates)):
        return False, ["Polygon contains non-finite coordinates"]

    xs = coordinates[0::2]
    ys = coordinates[1::2]

    if np.any(xs < 0) or np.any(xs >= width):
        errors.append("X coordinate outside image boundaries")

    if np.any(ys < 0) or np.any(ys >= height):
        errors.append("Y coordinate outside image boundaries")

    points = list(zip(xs.tolist(), ys.tolist()))

    if len(set(points)) < 3:
        errors.append("Polygon has fewer than 3 unique points")

    return len(errors) == 0, errors


# ============================================================
# 4. GENERATE BINARY MASK
# ============================================================

def create_binary_mask(image_info, annotations):

    width = image_info["width"]
    height = image_info["height"]

    mask = Image.new("L", (width, height), 0)

    draw = ImageDraw.Draw(mask)

    valid_polygons = 0
    invalid_polygons = 0

    for annotation in annotations:

        if annotation.get("category_id") != STENOSIS_CATEGORY_ID:
            continue

        segmentation = annotation.get("segmentation")

        if not isinstance(segmentation, list):
            invalid_polygons += 1
            continue

        for polygon in segmentation:

            valid, errors = validate_polygon(
                polygon,
                width,
                height
            )

            if not valid:
                invalid_polygons += 1
                continue

            points = [
                (
                    float(polygon[i]),
                    float(polygon[i + 1])
                )
                for i in range(0, len(polygon), 2)
            ]

            draw.polygon(points, fill=255)

            valid_polygons += 1

    return (
        np.asarray(mask),
        valid_polygons,
        invalid_polygons
    )


# ============================================================
# 5. VISUALIZE SAMPLE
# ============================================================

def save_sample_visualization(
    image_path,
    image_info,
    annotations,
    mask,
    split,
    sample_number
):

    original = Image.open(image_path).convert("RGB")

    original_np = np.asarray(original)

    mask_region = mask > 0

    overlay = original_np.copy()

    red = np.array([255, 0, 0], dtype=np.float32)

    alpha = 0.5

    overlay[mask_region] = (
        (1 - alpha) * original_np[mask_region]
        + alpha * red
    ).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original_np)
    axes[0].set_title("Original Image")

    axes[1].imshow(original_np)

    masked = np.ma.masked_where(
        mask == 0,
        mask
    )

    axes[1].imshow(
        masked,
        cmap="Reds",
        alpha=0.8,
        vmin=1,
        vmax=255
    )

    axes[1].set_title("Ground Truth Polygon")

    axes[2].imshow(overlay)
    axes[2].set_title("Stenosis Overlay")

    for ax in axes:
        ax.axis("off")

    annotation_count = len(annotations)

    plt.suptitle(
        f"{split.upper()} | "
        f"Image ID: {image_info['id']} | "
        f"Annotations: {annotation_count}"
    )

    plt.tight_layout()

    output_path = (
        RESULT_ROOT
        / split
        / f"sample_{sample_number:02d}_image_{image_info['id']}.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    return str(output_path)


# ============================================================
# 6. CHECK EACH DATASET SPLIT
# ============================================================

def check_split(split):

    print("\n" + "=" * 65)
    print(f"CHECKING {split.upper()} DATASET")
    print("=" * 65)

    json_path = (
        DATASET_ROOT
        / split
        / "annotations"
        / f"{split}.json"
    )

    image_dir = DATASET_ROOT / split / "images"

    if not json_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {json_path}"
        )

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}"
        )

    with open(json_path, "r", encoding="utf-8") as file:
        coco = json.load(file)

    images = coco["images"]
    annotations = coco["annotations"]

    image_map = {
        image["id"]: image
        for image in images
    }

    annotation_map = defaultdict(list)

    for ann in annotations:

        if ann.get("category_id") == STENOSIS_CATEGORY_ID:
            annotation_map[ann["image_id"]].append(ann)

    # Counters
    valid_images = 0
    missing_images = 0
    invalid_polygons = 0
    valid_polygons = 0
    empty_masks = 0
    images_with_annotations = 0
    images_without_annotations = 0
    images_with_multiple_annotations = 0
    dimension_mismatches = 0

    annotation_rows = []

    image_ids = sorted(image_map.keys())

    # Random sample selection
    rng = random.Random(RANDOM_SEED)

    sample_ids = set(
        rng.sample(
            image_ids,
            min(SAMPLES_PER_SPLIT, len(image_ids))
        )
    )

    sample_counter = 0

    for image_id in image_ids:

        image_info = image_map[image_id]

        image_path = image_dir / image_info["file_name"]

        image_annotations = annotation_map[image_id]

        annotation_count = len(image_annotations)

        if annotation_count == 0:
            images_without_annotations += 1
        else:
            images_with_annotations += 1

        if annotation_count > 1:
            images_with_multiple_annotations += 1

        if not image_path.exists():

            missing_images += 1

            annotation_rows.append({
                "split": split,
                "image_id": image_id,
                "filename": image_info["file_name"],
                "annotations": annotation_count,
                "valid_polygons": 0,
                "invalid_polygons": 0,
                "mask_pixels": 0,
                "status": "MISSING_IMAGE"
            })

            continue

        valid_images += 1

        with Image.open(image_path) as image:
            actual_width, actual_height = image.size

        if (
            actual_width != image_info["width"]
            or actual_height != image_info["height"]
        ):
            dimension_mismatches += 1

        mask, valid_count, invalid_count = create_binary_mask(
            image_info,
            image_annotations
        )

        valid_polygons += valid_count
        invalid_polygons += invalid_count

        mask_pixels = int(np.count_nonzero(mask))

        if mask_pixels == 0:
            empty_masks += 1

        status = "OK"

        if invalid_count > 0:
            status = "INVALID_POLYGON"

        if mask_pixels == 0 and annotation_count > 0:
            status = "EMPTY_MASK"

        if (
            actual_width != image_info["width"]
            or actual_height != image_info["height"]
        ):
            status = "DIMENSION_MISMATCH"

        annotation_rows.append({
            "split": split,
            "image_id": image_id,
            "filename": image_info["file_name"],
            "annotations": annotation_count,
            "valid_polygons": valid_count,
            "invalid_polygons": invalid_count,
            "mask_pixels": mask_pixels,
            "status": status
        })

        # Save sample visualizations
        if image_id in sample_ids:

            sample_counter += 1

            save_sample_visualization(
                image_path,
                image_info,
                image_annotations,
                mask,
                split,
                sample_counter
            )

    # Save CSV report
    csv_path = RESULT_ROOT / f"{split}_report.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=annotation_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(annotation_rows)

    # Summary
    summary = {
        "split": split,
        "images_in_json": len(images),
        "valid_images_found": valid_images,
        "missing_images": missing_images,
        "annotations": len(annotations),
        "valid_polygons": valid_polygons,
        "invalid_polygons": invalid_polygons,
        "images_with_annotations": images_with_annotations,
        "images_without_annotations": images_without_annotations,
        "images_with_multiple_annotations": images_with_multiple_annotations,
        "empty_masks": empty_masks,
        "dimension_mismatches": dimension_mismatches,
        "sample_visualizations": sample_counter
    }

    print("\nRESULTS:")

    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


# ============================================================
# 7. MAIN
# ============================================================

def main():

    all_summaries = []

    for split in SPLITS:

        summary = check_split(split)

        all_summaries.append(summary)

    # Save combined JSON summary
    summary_path = RESULT_ROOT / "quality_summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_summaries,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("ANNOTATION QUALITY CHECK COMPLETED")
    print("=" * 65)

    print("Summary:", summary_path)
    print("Reports:", RESULT_ROOT)
    print("Visualizations:", RESULT_ROOT)


if __name__ == "__main__":
    main()
