
import json
import csv
import shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_ROOT = PROJECT_ROOT / "datasets" / "arcade" / "stenosis"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "stenosis_binary_segmentation"
)

RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "binary_mask_conversion"
)

SPLITS = ["train", "val", "test"]

STENOSIS_CATEGORY_ID = 26


# ============================================================
# 2. CREATE OUTPUT DIRECTORIES
# ============================================================

for split in SPLITS:
    (OUTPUT_ROOT / split / "images").mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT_ROOT / split / "binary_masks").mkdir(
        parents=True, exist_ok=True
    )

    (RESULT_ROOT / split).mkdir(
        parents=True, exist_ok=True
    )


# ============================================================
# 3. CONVERT ONE SPLIT
# ============================================================

def convert_split(split):

    print("\n" + "=" * 60)
    print(f"CONVERTING {split.upper()}")
    print("=" * 60)

    source_image_dir = SOURCE_ROOT / split / "images"

    json_path = (
        SOURCE_ROOT / split /
        "annotations" / f"{split}.json"
    )

    output_image_dir = OUTPUT_ROOT / split / "images"
    output_mask_dir = OUTPUT_ROOT / split / "binary_masks"

    if not source_image_dir.exists():
        raise FileNotFoundError(source_image_dir)

    if not json_path.exists():
        raise FileNotFoundError(json_path)

    with open(json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco["images"]
    annotations = coco["annotations"]

    # Map image IDs to image information
    image_map = {}

    for image_info in images:

        image_id = image_info["id"]

        if image_id in image_map:
            raise ValueError(
                f"Duplicate image ID: {image_id}"
            )

        image_map[image_id] = image_info

    # Group stenosis annotations by image ID
    annotation_map = defaultdict(list)

    for ann in annotations:

        category_id = ann.get("category_id")

        if category_id != STENOSIS_CATEGORY_ID:
            continue

        image_id = ann["image_id"]

        if image_id not in image_map:
            raise ValueError(
                f"Annotation references unknown image ID: {image_id}"
            )

        annotation_map[image_id].append(ann)

    # Statistics
    total_images = 0
    total_annotations = 0
    total_polygons = 0
    empty_masks = 0
    positive_images = 0
    copied_images = 0

    report_rows = []

    # Process every image
    for image_id, image_info in image_map.items():

        filename = image_info["file_name"]

        source_path = source_image_dir / filename

        if not source_path.exists():
            raise FileNotFoundError(
                f"Image missing: {source_path}"
            )

        width = int(image_info["width"])
        height = int(image_info["height"])

        # Open original image
        with Image.open(source_path) as original:
            original = original.convert("RGB")

            if original.size != (width, height):
                raise ValueError(
                    f"Dimension mismatch: {filename}. "
                    f"COCO: {(width, height)}, "
                    f"Actual: {original.size}"
                )

            # Copy original image without modifying it
            output_image_path = output_image_dir / filename

            if not output_image_path.exists():
                shutil.copy2(source_path, output_image_path)

        copied_images += 1

        # Create black binary mask
        mask = Image.new("L", (width, height), 0)

        draw = ImageDraw.Draw(mask)

        image_annotations = annotation_map[image_id]

        total_annotations += len(image_annotations)

        # Draw every stenosis polygon into the same mask
        for ann in image_annotations:

            segmentation = ann.get("segmentation")

            if not isinstance(segmentation, list) or not segmentation:
                raise ValueError(
                    f"Invalid segmentation in annotation {ann['id']}"
                )

            for polygon in segmentation:

                if not isinstance(polygon, list):
                    raise ValueError(
                        f"Invalid polygon in annotation {ann['id']}"
                    )

                if len(polygon) < 6 or len(polygon) % 2 != 0:
                    raise ValueError(
                        f"Invalid polygon coordinate count: "
                        f"annotation {ann['id']}"
                    )

                coordinates = np.asarray(
                    polygon, dtype=np.float64
                )

                if not np.all(np.isfinite(coordinates)):
                    raise ValueError(
                        f"Non-finite coordinates: annotation {ann['id']}"
                    )

                xs = coordinates[0::2]
                ys = coordinates[1::2]

                if (
                    np.any(xs < 0)
                    or np.any(xs >= width)
                    or np.any(ys < 0)
                    or np.any(ys >= height)
                ):
                    raise ValueError(
                        f"Polygon outside image boundaries: "
                        f"annotation {ann['id']}"
                    )

                points = [
                    (float(polygon[i]), float(polygon[i + 1]))
                    for i in range(0, len(polygon), 2)
                ]

                draw.polygon(points, fill=255)

                total_polygons += 1

        # Convert to NumPy and verify pixel values
        mask_array = np.asarray(mask)

        unique_values = set(np.unique(mask_array).tolist())

        if not unique_values.issubset({0, 255}):
            raise ValueError(
                f"Unexpected mask values in {filename}: "
                f"{unique_values}"
            )

        mask_pixels = int(np.count_nonzero(mask_array))

        if mask_pixels == 0:
            empty_masks += 1
        else:
            positive_images += 1

        # Save binary mask
        output_mask_path = output_mask_dir / filename

        mask.save(output_mask_path)

        report_rows.append({
            "image_id": image_id,
            "filename": filename,
            "annotations": len(image_annotations),
            "mask_pixels": mask_pixels,
            "positive": mask_pixels > 0,
            "mask_values": ",".join(
                map(str, sorted(unique_values))
            )
        })

        total_images += 1

    # Save CSV report
    csv_path = RESULT_ROOT / f"{split}_conversion_report.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=report_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(report_rows)

    # Summary
    summary = {
        "split": split,
        "total_images": total_images,
        "copied_images": copied_images,
        "total_annotations": total_annotations,
        "total_polygons": total_polygons,
        "positive_images": positive_images,
        "empty_masks": empty_masks,
        "output_images": len(
            list(output_image_dir.glob("*.png"))
        ),
        "output_masks": len(
            list(output_mask_dir.glob("*.png"))
        )
    }

    print("\nCONVERSION RESULTS")

    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


# ============================================================
# 4. MAIN
# ============================================================

def main():

    summaries = []

    for split in SPLITS:

        summary = convert_split(split)

        summaries.append(summary)

    summary_path = RESULT_ROOT / "conversion_summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summaries, f, indent=4)

    print("\n" + "=" * 60)
    print("BINARY MASK CONVERSION COMPLETED")
    print("=" * 60)

    print("Output dataset:", OUTPUT_ROOT)
    print("Reports:", RESULT_ROOT)


if __name__ == "__main__":
    main()
