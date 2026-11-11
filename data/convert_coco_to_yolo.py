
import json
import shutil
from pathlib import Path

import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_ROOT = PROJECT_ROOT / "datasets" / "arcade" / "stenosis"

OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "processed" / "stenosis_yolo"

SPLITS = ["train", "val", "test"]

STENOSIS_CATEGORY_ID = 26

YOLO_CLASS_ID = 0

# ============================================================
# 2. CONVERT COCO POLYGON TO YOLO POLYGON
# ============================================================

def convert_polygon(polygon, width, height):

    coordinates = np.asarray(
        polygon,
        dtype=np.float64
    )

    # A polygon needs at least 3 points
    if coordinates.size < 6:
        return None

    if coordinates.size % 2 != 0:
        return None

    coordinates = coordinates.reshape(-1, 2)

    # Reject invalid coordinates
    if not np.isfinite(coordinates).all():
        return None

    # Check image boundaries
    if (
        np.any(coordinates[:, 0] < 0)
        or np.any(coordinates[:, 0] > width)
        or np.any(coordinates[:, 1] < 0)
        or np.any(coordinates[:, 1] > height)
    ):
        return None

    # Normalize coordinates to 0-1
    coordinates[:, 0] /= width
    coordinates[:, 1] /= height

    values = coordinates.flatten()

    label = str(YOLO_CLASS_ID) + " " + " ".join(
        f"{value:.6f}" for value in values
    )

    return label


# ============================================================
# 3. PROCESS ONE DATASET SPLIT
# ============================================================

def process_split(split):

    print("\n" + "=" * 60)
    print(f"PROCESSING {split.upper()} DATASET")
    print("=" * 60)

    source_images = SOURCE_ROOT / split / "images"

    annotation_file = (
        SOURCE_ROOT
        / split
        / "annotations"
        / f"{split}.json"
    )

    output_images = OUTPUT_ROOT / "images" / split
    output_labels = OUTPUT_ROOT / "labels" / split

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    if not annotation_file.exists():
        raise FileNotFoundError(annotation_file)

    if not source_images.exists():
        raise FileNotFoundError(source_images)

    # Load COCO annotations
    with open(annotation_file, "r") as file:
        coco = json.load(file)

    images = coco["images"]
    annotations = coco["annotations"]

    # Map image ID to image information
    image_map = {
        image["id"]: image
        for image in images
    }

    # Group stenosis annotations by image
    annotation_map = {}

    for annotation in annotations:

        if annotation["category_id"] != STENOSIS_CATEGORY_ID:
            continue

        image_id = annotation["image_id"]

        annotation_map.setdefault(
            image_id, []
        ).append(annotation)

    image_count = 0
    polygon_count = 0
    empty_count = 0
    invalid_count = 0
    unsupported_count = 0

    # Process every image
    for image_info in images:

        image_id = image_info["id"]

        filename = Path(
            image_info["file_name"]
        ).name

        width = image_info["width"]
        height = image_info["height"]

        source_path = source_images / filename

        if not source_path.exists():
            raise FileNotFoundError(
                f"Image not found: {source_path}"
            )

        # Copy original image
        shutil.copy2(
            source_path,
            output_images / filename
        )

        label_filename = Path(filename).with_suffix(".txt")

        label_path = output_labels / label_filename

        labels = []

        # Find annotations belonging to this image
        image_annotations = annotation_map.get(
            image_id, []
        )

        for annotation in image_annotations:

            segmentation = annotation.get("segmentation", [])

            # YOLO polygon conversion requires polygon coordinates
            if not isinstance(segmentation, list):
                unsupported_count += 1
                continue

            for polygon in segmentation:

                label = convert_polygon(
                    polygon,
                    width,
                    height
                )

                if label is None:
                    invalid_count += 1
                    continue

                labels.append(label)
                polygon_count += 1

        # Write labels; empty file means no stenosis annotation
        with open(label_path, "w") as file:

            if labels:
                file.write("\n".join(labels))
            else:
                empty_count += 1

        image_count += 1

    print(f"Images copied: {image_count}")
    print(f"Valid polygons: {polygon_count}")
    print(f"Images without valid polygons: {empty_count}")
    print(f"Invalid polygons: {invalid_count}")
    print(f"Unsupported segmentation formats: {unsupported_count}")

    return {
        "split": split,
        "images": image_count,
        "polygons": polygon_count,
        "empty_images": empty_count,
        "invalid_polygons": invalid_count,
        "unsupported_formats": unsupported_count
    }


# ============================================================
# 4. CREATE YOLO DATASET YAML
# ============================================================

def create_yaml():

    dataset_path = OUTPUT_ROOT.as_posix()

    yaml_content = f"""path: {dataset_path}

train: images/train
val: images/val
test: images/test

names:
  0: stenosis
"""

    yaml_path = OUTPUT_ROOT / "data.yaml"

    with open(yaml_path, "w") as file:
        file.write(yaml_content)

    print(f"\nYOLO YAML created: {yaml_path}")


# ============================================================
# 5. MAIN
# ============================================================

def main():

    print("=" * 60)
    print("ARCADE COCO TO YOLO SEGMENTATION CONVERSION")
    print("=" * 60)

    summaries = []

    for split in SPLITS:

        summary = process_split(split)

        summaries.append(summary)

    create_yaml()

    # Save conversion report
    report_path = OUTPUT_ROOT / "conversion_summary.json"

    with open(report_path, "w") as file:
        json.dump(summaries, file, indent=4)

    print("\n" + "=" * 60)
    print("CONVERSION COMPLETED")
    print("=" * 60)

    print(f"Output directory: {OUTPUT_ROOT}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
