
import sys
import csv
from pathlib import Path

import numpy as np
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.ukan_arcade_dataset import ARCADEUKANDataset

OUTPUT_DIR = PROJECT_ROOT / "results" / "stenosis_size_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val"]


def analyze_split(split):

    dataset = ARCADEUKANDataset(
        split=split,
        image_size=512
    )

    records = []

    for index in range(len(dataset)):

        _, mask = dataset[index]

        mask = mask.squeeze(0).numpy()
        binary = (mask > 0.5).astype(np.uint8)

        num_labels, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                binary,
                connectivity=8
            )
        )

        image_area = int(binary.sum())

        component_areas = []

        for component_id in range(1, num_labels):

            area = int(
                stats[component_id, cv2.CC_STAT_AREA]
            )

            component_areas.append(area)

        records.append({
            "split": split,
            "image_index": index + 1,
            "foreground_area": image_area,
            "component_count": len(component_areas),
            "component_areas": component_areas
        })

    return records


def main():

    all_records = []

    for split in SPLITS:

        print(f"\nAnalyzing {split} dataset...")

        records = analyze_split(split)
        all_records.extend(records)

        print("Images:", len(records))
        print(
            "Images with foreground:",
            sum(r["foreground_area"] > 0 for r in records)
        )

        areas = [
            area
            for record in records
            for area in record["component_areas"]
        ]

        if areas:

            print("Total components:", len(areas))
            print("Minimum area:", min(areas))
            print("Maximum area:", max(areas))
            print("Mean area:", np.mean(areas))
            print("Median area:", np.median(areas))

            for q in [25, 50, 75, 90, 95]:
                print(
                    f"Area percentile {q}:",
                    np.percentile(areas, q)
                )

    csv_path = OUTPUT_DIR / "component_analysis.csv"

    with open(csv_path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "split",
            "image_index",
            "foreground_area",
            "component_count",
            "component_areas"
        ])

        for r in all_records:
            writer.writerow([
                r["split"],
                r["image_index"],
                r["foreground_area"],
                r["component_count"],
                ";".join(map(str, r["component_areas"]))
            ])

    print("\nSaved:", csv_path)


if __name__ == "__main__":
    main()
