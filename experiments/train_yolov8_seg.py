
import sys
import json
import torch

from pathlib import Path
from datetime import datetime
from ultralytics import YOLO


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "stenosis_yolo"
    / "data.yaml"
)

RESULTS_ROOT = (
    PROJECT_ROOT
    / "results"
    / "yolov8_seg"
)

RUN_NAME = "training"


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

MODEL_NAME = "yolov8n-seg.pt"

EPOCHS = 500
IMAGE_SIZE = 512
BATCH_SIZE = 2
PATIENCE = 50

DEVICE = 0
WORKERS = 0

SEED = 42


# ============================================================
# ENVIRONMENT CHECK
# ============================================================

def check_environment():

    print("=" * 60)
    print("YOLOv8-SEG ENVIRONMENT CHECK")
    print("=" * 60)

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available. Please check your PyTorch installation."
        )

    print("GPU:", torch.cuda.get_device_name(0))

    total_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / (1024 ** 3)
    )

    print(f"GPU memory: {total_memory:.2f} GB")

    print("=" * 60)


# ============================================================
# CHECK DATASET
# ============================================================

def check_dataset():

    print("\nChecking dataset...")

    if not DATA_YAML.exists():

        raise FileNotFoundError(
            f"Dataset YAML not found: {DATA_YAML}"
        )

    print("Dataset YAML:", DATA_YAML)

    print("\nDataset configuration:")

    print(DATA_YAML.read_text(encoding="utf-8"))


# ============================================================
# SAVE TRAINING CONFIGURATION
# ============================================================

def save_config():

    RESULTS_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {

        "experiment": "YOLOv8-Seg Baseline",

        "model": MODEL_NAME,

        "dataset": str(DATA_YAML),

        "epochs": EPOCHS,

        "image_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "patience": PATIENCE,

        "device": DEVICE,

        "workers": WORKERS,

        "seed": SEED,

        "training_date": datetime.now().isoformat(),

        "gpu": torch.cuda.get_device_name(0),

        "pytorch_version": torch.__version__

    }

    config_path = (
        RESULTS_ROOT / "training_config.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    print("\nConfiguration saved:", config_path)


# ============================================================
# TRAIN YOLOv8-SEG
# ============================================================

def train_model():

    print("\n" + "=" * 60)
    print("STARTING YOLOv8-SEG TRAINING")
    print("=" * 60)

    print("Model:", MODEL_NAME)
    print("Dataset:", DATA_YAML)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", EPOCHS)
    print("Early stopping patience:", PATIENCE)

    # Load pretrained YOLOv8 segmentation model
    model = YOLO(MODEL_NAME)

    # Start training
    results = model.train(

        # Dataset
        data=str(DATA_YAML),

        # Model training
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        # Hardware
        device=DEVICE,
        workers=WORKERS,

        # Optimization
        patience=PATIENCE,

        # Reproducibility
        seed=SEED,
        deterministic=True,

        # Training options
        pretrained=True,
        amp=True,
        cache=False,

        # Augmentation / training schedule
        close_mosaic=10,

        # Saving
        save=True,
        save_period=10,
        plots=True,

        # Output directory
        project=str(RESULTS_ROOT),
        name=RUN_NAME,
        exist_ok=True,

        # Do not resume an older training run
        resume=False,

        # Logging
        verbose=True

    )

    print("\n" + "=" * 60)
    print("YOLOv8-SEG TRAINING FINISHED")
    print("=" * 60)

    print("Results directory:")
    print(RESULTS_ROOT / RUN_NAME)

    print("\nBest model:")
    print(
        RESULTS_ROOT
        / RUN_NAME
        / "weights"
        / "best.pt"
    )

    print("\nLast model:")
    print(
        RESULTS_ROOT
        / RUN_NAME
        / "weights"
        / "last.pt"
    )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    check_environment()

    check_dataset()

    save_config()

    train_model()


if __name__ == "__main__":

    main()
