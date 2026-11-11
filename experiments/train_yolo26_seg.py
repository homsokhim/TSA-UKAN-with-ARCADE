
import json
import torch
import ultralytics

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
    / "yolo26_seg"
)

RUN_NAME = "training"


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

MODEL_NAME = "yolo26n-seg.pt"

EPOCHS = 500
IMAGE_SIZE = 512
BATCH_SIZE = 2
PATIENCE = 50

DEVICE = 0
WORKERS = 0

SEED = 42

SAVE_PERIOD = 10


# ============================================================
# ENVIRONMENT CHECK
# ============================================================

def check_environment():

    print("=" * 65)
    print("YOLO26-SEG ENVIRONMENT CHECK")
    print("=" * 65)

    print("PyTorch:", torch.__version__)
    print("Ultralytics:", ultralytics.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available. Check your PyTorch installation."
        )

    print("GPU:", torch.cuda.get_device_name(0))

    total_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / (1024 ** 3)
    )

    print(f"GPU memory: {total_memory:.2f} GB")

    print("=" * 65)


# ============================================================
# DATASET CHECK
# ============================================================

def check_dataset():

    print("\nChecking YOLO dataset...")

    if not DATA_YAML.exists():

        raise FileNotFoundError(
            f"Dataset YAML not found: {DATA_YAML}"
        )

    print("Dataset YAML:", DATA_YAML)

    print("\nDataset configuration:")

    print(
        DATA_YAML.read_text(
            encoding="utf-8"
        )
    )


# ============================================================
# SAVE CONFIGURATION
# ============================================================

def save_config():

    RESULTS_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {

        "experiment": "YOLO26-Seg Baseline",

        "model": MODEL_NAME,

        "dataset": str(DATA_YAML),

        "epochs": EPOCHS,

        "image_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "patience": PATIENCE,

        "device": DEVICE,

        "workers": WORKERS,

        "seed": SEED,

        "save_period": SAVE_PERIOD,

        "training_date": datetime.now().isoformat(),

        "gpu": torch.cuda.get_device_name(0),

        "pytorch_version": torch.__version__,

        "ultralytics_version": ultralytics.__version__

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
# TRAIN YOLO26-SEG
# ============================================================

def train_model():

    print("\n" + "=" * 65)
    print("STARTING YOLO26-SEG TRAINING")
    print("=" * 65)

    print("Model:", MODEL_NAME)
    print("Dataset:", DATA_YAML)
    print("Maximum epochs:", EPOCHS)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Patience:", PATIENCE)
    print("Device:", DEVICE)

    # Load pretrained YOLO26 Nano Segmentation model
    # The weights will download automatically if necessary.
    model = YOLO(MODEL_NAME)

    print("\nModel loaded successfully.")

    # Training
    results = model.train(

        data=str(DATA_YAML),

        epochs=EPOCHS,

        imgsz=IMAGE_SIZE,

        batch=BATCH_SIZE,

        device=DEVICE,

        workers=WORKERS,

        patience=PATIENCE,

        seed=SEED,

        deterministic=True,

        pretrained=True,

        amp=True,

        cache=False,

        close_mosaic=10,

        save=True,

        save_period=SAVE_PERIOD,

        plots=True,

        project=str(RESULTS_ROOT),

        name=RUN_NAME,

        exist_ok=True,

        resume=False,

        verbose=True

    )

    print("\n" + "=" * 65)
    print("YOLO26-SEG TRAINING FINISHED")
    print("=" * 65)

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
