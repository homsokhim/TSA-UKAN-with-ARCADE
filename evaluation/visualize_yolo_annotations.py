
import sys
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "stenosis_yolo"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "yolo_visualization"
)


# ============================================================
# SETTINGS
# ============================================================

SPLITS = ["train", "val", "test"]

# Number of images to visualize from each split
NUM_IMAGES = 10

# YOLO class ID for stenosis
TARGET_CLASS_ID = 0

# Polygon appearance
POLYGON_COLOR = (0, 255, 0)  # Green
POLYGON_THICKNESS = 2

# Fill polygon with transparent color
FILL_POLYGON = True
FILL_ALPHA = 0.25

# Random seed for reproducible image selection
RANDOM_SEED = 42


# ============================================================
# READ YOLO LABEL
# ============================================================

def read_yolo_segmentation(label_path, image_width, image_height):
    """
    Read YOLO segmentation polygon labels.

    Format:
    class_id x1 y1 x2 y2 x3 y3 ...

    Coordinates are normalized between 0 and 1.
    """

    polygons = []

    if not label_path.exists():
        return polygons

    with open(label_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    for line_number, line in enumerate(lines, start=1):

        line = line.strip()

        if not line:
            continue

        values = line.split()

        try:
            class_id = int(float(values[0]))
            coordinates = list(map(float, values[1:]))

        except (ValueError, IndexError):
            print(
                f"Invalid label: {label_path.name}, "
                f"line {line_number}"
            )
            continue

        if class_id != TARGET_CLASS_ID:
            continue

        if len(coordinates) < 6 or len(coordinates) % 2 != 0:
            print(
                f"Invalid polygon: {label_path.name}, "
                f"line {line_number}"
            )
            continue

        points = []

        for i in range(0, len(coordinates), 2):

            x = coordinates[i] * image_width
            y = coordinates[i + 1] * image_height

            points.append([int(round(x)), int(round(y))])

        polygon = np.array(points, dtype=np.int32)

        polygons.append(polygon)

    return polygons


# ============================================================
# DRAW POLYGONS
# ============================================================

def draw_polygons(image, polygons):

    output = image.copy()

    overlay = image.copy()

    for polygon in polygons:

        # Draw filled polygon
        if FILL_POLYGON:

            cv2.fillPoly(
                overlay,
                [polygon],
                POLYGON_COLOR
            )

        # Draw polygon boundary
        cv2.polylines(
            output,
            [polygon],
            isClosed=True,
            color=POLYGON_COLOR,
            thickness=POLYGON_THICKNESS
        )

    # Apply transparent fill
    if FILL_POLYGON and polygons:

        output = cv2.addWeighted(
            overlay,
            FILL_ALPHA,
            output,
            1 - FILL_ALPHA,
            0
        )

        # Redraw boundaries so they remain visible
        for polygon in polygons:

            cv2.polylines(
                output,
                [polygon],
                isClosed=True,
                color=POLYGON_COLOR,
                thickness=POLYGON_THICKNESS
            )

    return output


# ============================================================
# VISUALIZE ONE SPLIT
# ============================================================

def visualize_split(split):

    image_dir = DATASET_ROOT / "images" / split
    label_dir = DATASET_ROOT / "labels" / split

    output_dir = OUTPUT_ROOT / split

    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_dir.exists() or not label_dir.exists():

        print(f"Dataset folders not found for: {split}")
        return

    image_paths = sorted([
        path for path in image_dir.iterdir()
        if path.suffix.lower() in [".png", ".jpg", ".jpeg"]
    ])

    if not image_paths:

        print(f"No images found in {split}")
        return

    # Select images reproducibly
    rng = np.random.default_rng(
        RANDOM_SEED + SPLITS.index(split)
    )

    selected_count = min(NUM_IMAGES, len(image_paths))

    selected_indices = rng.choice(
        len(image_paths),
        size=selected_count,
        replace=False
    )

    selected_images = [
        image_paths[int(index)]
        for index in sorted(selected_indices)
    ]

    print("\n" + "=" * 55)
    print(f"VISUALIZING: {split.upper()}")
    print("=" * 55)

    for image_path in selected_images:

        label_path = (
            label_dir / f"{image_path.stem}.txt"
        )

        # Read original image
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            print(f"Cannot read image: {image_path.name}")
            continue

        height, width = image.shape[:2]

        # Convert grayscale to BGR for colored polygons
        image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR
        )

        # Read segmentation polygons
        polygons = read_yolo_segmentation(
            label_path,
            width,
            height
        )

        # Draw polygons
        visualized_image = draw_polygons(
            image,
            polygons
        )

        # Add information text
        info_text = (
            f"{image_path.name} | "
            f"Polygons: {len(polygons)}"
        )

        cv2.putText(
            visualized_image,
            info_text,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA
        )

        # Save visualization
        output_path = (
            output_dir / f"{image_path.stem}_visualized.png"
        )

        cv2.imwrite(
            str(output_path),
            visualized_image
        )

        print(
            f"Saved: {output_path.name} "
            f"| Polygons: {len(polygons)}"
        )

    print(f"\nOutput folder: {output_dir}")


# ============================================================
# VISUALIZE EMPTY-LABEL IMAGES
# ============================================================

def visualize_empty_images():

    split = "train"

    image_dir = DATASET_ROOT / "images" / split
    label_dir = DATASET_ROOT / "labels" / split

    output_dir = OUTPUT_ROOT / "empty_images"

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print("VISUALIZING EMPTY-LABEL IMAGES")
    print("=" * 55)

    empty_count = 0

    for label_path in sorted(label_dir.glob("*.txt")):

        # Empty label file means no annotated polygon
        if label_path.read_text(
            encoding="utf-8"
        ).strip():
            continue

        image_path = image_dir / f"{label_path.stem}.png"

        if not image_path.exists():
            continue

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            continue

        image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR
        )

        cv2.putText(
            image,
            "EMPTY LABEL - 0 POLYGONS",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA
        )

        output_path = (
            output_dir / f"{label_path.stem}_empty.png"
        )

        cv2.imwrite(
            str(output_path),
            image
        )

        empty_count += 1

        print(f"Saved: {output_path.name}")

    print(f"Total empty-label images visualized: {empty_count}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("YOLO ANNOTATION VISUALIZATION")
    print("=" * 60)

    print(f"Dataset: {DATASET_ROOT}")
    print(f"Output:  {OUTPUT_ROOT}")

    if not DATASET_ROOT.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATASET_ROOT}"
        )

    for split in SPLITS:

        visualize_split(split)

    visualize_empty_images()

    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETED")
    print("=" * 60)

    print(f"Check results here:\n{OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
