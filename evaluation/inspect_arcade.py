
import json
from pathlib import Path
from collections import Counter

ROOT = Path("datasets/arcade")

for dataset_name in ["stenosis", "syntax"]:
    print("\n" + "=" * 60)
    print(f"DATASET: {dataset_name.upper()}")
    print("=" * 60)

    for split in ["train", "val", "test"]:
        json_path = (
            ROOT / dataset_name / split /
            "annotations" / f"{split}.json"
        )

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        images = data["images"]
        annotations = data["annotations"]
        categories = data["categories"]

        class_counts = Counter(
            ann["category_id"] for ann in annotations
        )

        print(f"\n--- {split.upper()} ---")
        print("Images:", len(images))
        print("Annotations:", len(annotations))
        print("Categories:", len(categories))

        print("\nCategory definitions:")
        for category in categories:
            print(
                f"ID: {category['id']}, "
                f"Name: {category['name']}"
            )

        print("\nAnnotation distribution:")
        for category in categories:
            count = class_counts[category["id"]]
            print(
                f"Class {category['id']} "
                f"({category['name']}): {count}"
            )

        polygon_count = sum(
            isinstance(ann.get("segmentation"), list)
            and len(ann["segmentation"]) > 0
            for ann in annotations
        )

        print("\nAnnotations with polygon data:", polygon_count)
