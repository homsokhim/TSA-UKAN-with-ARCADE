
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent.parent

DATASET = (
    ROOT / "datasets" / "processed"
    / "stenosis_binary_segmentation"
)

RESULTS = ROOT / "results" / "binary_mask_verification"
RESULTS.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

EXPECTED_EMPTY = {
    "218.png",
    "738.png",
    "888.png"
}


def verify_split(split):

    print(f"\nChecking {split.upper()}")

    image_dir = DATASET / split / "images"
    mask_dir = DATASET / split / "binary_masks"

    image_files = {
        p.name for p in image_dir.glob("*.png")
    }

    mask_files = {
        p.name for p in mask_dir.glob("*.png")
    }

    if image_files != mask_files:
        raise ValueError(
            f"{split}: Image and mask filenames do not match."
        )

    total = 0
    empty = []
    positive = 0
    total_foreground_pixels = 0

    for filename in sorted(image_files):

        image_path = image_dir / filename
        mask_path = mask_dir / filename

        with Image.open(image_path) as img:
            image_size = img.size

        with Image.open(mask_path) as mask:
            mask = mask.convert("L")
            mask_array = np.asarray(mask)

        if image_size != (
            mask_array.shape[1],
            mask_array.shape[0]
        ):
            raise ValueError(
                f"Dimension mismatch: {filename}"
            )

        unique_values = set(
            np.unique(mask_array).tolist()
        )

        if not unique_values.issubset({0, 255}):
            raise ValueError(
                f"Invalid pixel values in {filename}: "
                f"{unique_values}"
            )

        foreground = int(
            np.count_nonzero(mask_array == 255)
        )

        if foreground == 0:
            empty.append(filename)
        else:
            positive += 1

        total_foreground_pixels += foreground
        total += 1

    print("Images:", len(image_files))
    print("Masks:", len(mask_files))
    print("Positive masks:", positive)
    print("Empty masks:", len(empty))
    print("Foreground pixels:", total_foreground_pixels)

    if split == "train":
        print("Expected empty images:", sorted(EXPECTED_EMPTY))
        print("Actual empty images:", sorted(empty))

        if set(empty) != EXPECTED_EMPTY:
            raise ValueError(
                "Unexpected empty training masks."
            )

    return {
        "split": split,
        "images": len(image_files),
        "masks": len(mask_files),
        "positive_masks": positive,
        "empty_masks": len(empty),
        "empty_filenames": sorted(empty),
        "foreground_pixels": total_foreground_pixels
    }



def create_visualization():

    split = "train"

    image_dir = DATASET / split / "images"
    mask_dir = DATASET / split / "binary_masks"

    sample_names = [
        "1.png",
        "218.png",
        "738.png",
        "888.png"
    ]

    panel_size = 512
    label_height = 30
    row_height = panel_size + label_height

    canvas = Image.new(
        "RGB",
        (panel_size * 3, row_height * len(sample_names)),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    for row, filename in enumerate(sample_names):

        image = Image.open(
            image_dir / filename
        ).convert("RGB")

        mask = Image.open(
            mask_dir / filename
        ).convert("L")

        mask_array = np.asarray(mask)

        # Create red overlay
        overlay_array = np.asarray(image).copy()

        foreground = mask_array == 255

        overlay_array[foreground] = (
            0.5 * overlay_array[foreground]
            + 0.5 * np.array([255, 0, 0])
        ).astype(np.uint8)

        overlay = Image.fromarray(overlay_array)

        y = row * row_height

        # Column 1: Original image
        canvas.paste(image, (0, y + label_height))
        draw.text(
            (10, y + 8),
            f"{filename} - Original",
            fill="black"
        )

        # Column 2: Binary mask
        canvas.paste(
            mask.convert("RGB"),
            (panel_size, y + label_height)
        )
        draw.text(
            (panel_size + 10, y + 8),
            "Binary Mask (white = stenosis)",
            fill="black"
        )

        # Column 3: Overlay
        canvas.paste(
            overlay,
            (panel_size * 2, y + label_height)
        )
        draw.text(
            (panel_size * 2 + 10, y + 8),
            "Ground Truth Overlay (red = stenosis)",
            fill="black"
        )

    output_path = RESULTS / "mask_verification.png"

    canvas.save(output_path)

    print("\nVisualization saved:", output_path)



def main():

    summaries = []

    for split in SPLITS:
        summaries.append(verify_split(split))

    summary_path = RESULTS / "verification_summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summaries, f, indent=4)

    create_visualization()

    print("\nALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
