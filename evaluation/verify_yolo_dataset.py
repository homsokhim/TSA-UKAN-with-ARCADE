
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "stenosis_yolo"
)

SPLITS = ["train", "val", "test"]

total_images = 0
total_polygons = 0
total_empty = 0
total_invalid = 0


def verify_split(split):

    global total_images
    global total_polygons
    global total_empty
    global total_invalid

    image_dir = DATASET_ROOT / "images" / split
    label_dir = DATASET_ROOT / "labels" / split

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
    )

    image_names = {p.stem for p in images}

    label_files = {
        p.stem: p
        for p in label_dir.glob("*.txt")
    }

    missing_labels = image_names - set(label_files)
    extra_labels = set(label_files) - image_names

    split_polygons = 0
    split_empty = 0
    split_invalid = 0

    for image in images:

        label_path = label_files.get(image.stem)

        if label_path is None:
            continue

        content = label_path.read_text().strip()

        if not content:
            split_empty += 1
            continue

        for line in content.splitlines():

            parts = line.split()

            try:
                values = np.asarray(
                    [float(x) for x in parts],
                    dtype=np.float64
                )

                valid = (
                    len(parts) >= 7
                    and values[0] == 0
                    and np.isfinite(values).all()
                    and np.all(values[1:] >= 0)
                    and np.all(values[1:] <= 1)
                    and (len(parts) - 1) % 2 == 0
                )

            except ValueError:
                valid = False

            if valid:
                split_polygons += 1
            else:
                split_invalid += 1
                print(
                    f"Invalid label: {label_path.name}: {line}"
                )

    total_images += len(images)
    total_polygons += split_polygons
    total_empty += split_empty
    total_invalid += split_invalid

    print(f"\n{split.upper()} RESULTS")
    print(f"Images: {len(images)}")
    print(f"Label files: {len(label_files)}")
    print(f"Polygons: {split_polygons}")
    print(f"Empty labels: {split_empty}")
    print(f"Invalid labels: {split_invalid}")
    print(f"Missing labels: {len(missing_labels)}")
    print(f"Extra labels: {len(extra_labels)}")

    if missing_labels:
        print("Missing:", sorted(missing_labels)[:10])

    if extra_labels:
        print("Extra:", sorted(extra_labels)[:10])


def main():

    print("=" * 55)
    print("YOLO DATASET VERIFICATION")
    print("=" * 55)

    for split in SPLITS:
        verify_split(split)

    print("\n" + "=" * 55)
    print("FINAL SUMMARY")
    print("=" * 55)

    print(f"Total images: {total_images}")
    print(f"Total polygons: {total_polygons}")
    print(f"Empty labels: {total_empty}")
    print(f"Invalid polygons: {total_invalid}")

    if (
        total_images == 1500
        and total_polygons == 2417
        and total_empty == 3
        and total_invalid == 0
    ):
        print("\nBASIC VERIFICATION PASSED!")
    else:
        print("\nCHECK RESULTS BEFORE TRAINING!")


if __name__ == "__main__":
    main()
