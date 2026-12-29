from pathlib import Path
import json
from ultralytics import YOLO


def main():
    ROOT = Path(__file__).resolve().parent.parent

    MODEL_PATH = ROOT / "results/yolo26_seg/training/weights/best.pt"
    DATA_YAML = ROOT / "datasets/processed/stenosis_yolo/data.yaml"

    OUTPUT = ROOT / "results/yolo26_seg/test_evaluation_threshold_050"
    OUTPUT.mkdir(parents=True, exist_ok=True)

    CONF = 0.50
    MASK_THRESHOLD = 0.50
    IMAGE_SIZE = 512

    model = YOLO(str(MODEL_PATH))

    results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMAGE_SIZE,
        conf=CONF,
        iou=0.7,
        max_det=300,
        workers=0,  # Important for Windows
        plots=True,
        project=str(OUTPUT),
        name="conf_050_mask_050",
        exist_ok=True,
    )

    summary = {
        "model": "YOLO26n-Seg",
        "confidence_threshold": CONF,
        "mask_threshold": MASK_THRESHOLD,
        "image_size": IMAGE_SIZE,
        "official_yolo_metrics": {
            "box_precision": float(results.box.mp),
            "box_recall": float(results.box.mr),
            "box_map50": float(results.box.map50),
            "box_map50_95": float(results.box.map),
            "mask_precision": float(results.seg.mp),
            "mask_recall": float(results.seg.mr),
            "mask_map50": float(results.seg.map50),
            "mask_map50_95": float(results.seg.map),
        },
    }

    with open(OUTPUT / "yolo_official_metrics.json", "w") as f:
        json.dump(summary, f, indent=4)

    print(json.dumps(summary, indent=4))
    print("YOLO evaluation finished.")


if __name__ == "__main__":
    main()