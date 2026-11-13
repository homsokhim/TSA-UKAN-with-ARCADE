
import sys
import json
import csv
import torch
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

UKAN_SOURCE = (
    PROJECT_ROOT
    / "third_party"
    / "U-KAN"
    / "Seg_UKAN"
)

sys.path.insert(0, str(UKAN_SOURCE))

from archs import UKAN
from data.ukan_arcade_dataset import ARCADEUKANDataset


# ============================================================
# 2. CONFIGURATION
# ============================================================

IMAGE_SIZE = 512
INPUT_CHANNELS = 1
NUM_CLASSES = 1

EMBED_DIMS = [128, 160, 256]
NO_KAN = False
DEEP_SUPERVISION = False

BATCH_SIZE = 1
NUM_WORKERS = 0

THRESHOLD = 0.50

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "ukan_strip_attention"
    / "checkpoints"
    / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "ukan_strip_attention"
    / "test_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. BUILD MODEL
# ============================================================

def build_model():

    model = UKAN(
        num_classes=NUM_CLASSES,
        input_channels=INPUT_CHANNELS,
        deep_supervision=DEEP_SUPERVISION,
        img_size=IMAGE_SIZE,
        in_chans=INPUT_CHANNELS,
        embed_dims=EMBED_DIMS,
        no_kan=NO_KAN,
        use_strip_attention=True
    )

    return model.to(DEVICE)


# ============================================================
# 4. LOAD BEST CHECKPOINT
# ============================================================

def load_checkpoint(model):

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nCheckpoint loaded successfully.")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print(
        "Best validation Dice:",
        checkpoint["best_val_dice"]
    )

    return model


# ============================================================
# 5. CALCULATE METRICS
# ============================================================

def calculate_metrics(tp, fp, fn):

    smooth = 1e-7

    dice = (
        2 * tp + smooth
    ) / (
        2 * tp + fp + fn + smooth
    )

    iou = (
        tp + smooth
    ) / (
        tp + fp + fn + smooth
    )

    precision = (
        tp + smooth
    ) / (
        tp + fp + smooth
    )

    recall = (
        tp + smooth
    ) / (
        tp + fn + smooth
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall)
    }


# ============================================================
# 6. TEST EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(model, test_loader):

    model.eval()

    image_results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    for index, (images, masks) in enumerate(test_loader):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        probabilities = torch.sigmoid(outputs)

        predictions = probabilities >= THRESHOLD
        targets = masks >= 0.5

        predictions = predictions.bool()
        targets = targets.bool()

        tp = int((predictions & targets).sum().item())
        fp = int((predictions & ~targets).sum().item())
        fn = int((~predictions & targets).sum().item())
        tn = int((~predictions & ~targets).sum().item())

        metrics = calculate_metrics(tp, fp, fn)

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

        # Image-level failure categories
        has_tp = tp > 0
        has_fp = fp > 0
        has_fn = fn > 0

        if has_fp and has_fn and has_tp:
            category = "FP_and_FN_with_overlap"

        elif has_fn and not has_tp and not has_fp:
            category = "No_prediction_FN_only"

        elif has_fp and has_fn and not has_tp:
            category = "FP_and_FN_no_overlap"

        elif has_fp and not has_fn:
            category = "FP_only"

        elif has_fn and not has_fp:
            category = "FN_only"

        else:
            category = "Neither_FP_nor_FN"

        image_results.append({
            "image_index": index,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "dice": metrics["dice"],
            "iou": metrics["iou"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "failure_category": category
        })

        if (index + 1) % 50 == 0:
            print(
                f"Evaluated {index + 1}/"
                f"{len(test_loader.dataset)} images"
            )

    return image_results, total_tp, total_fp, total_fn, total_tn


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("U-KAN + STRIP ATTENTION TEST EVALUATION")
    print("=" * 65)

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Load test dataset
    test_dataset = ARCADEUKANDataset(
        split="test",
        image_size=IMAGE_SIZE
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    print("\nTest images:", len(test_dataset))
    print("Threshold:", THRESHOLD)

    # Build and load model
    model = build_model()
    model = load_checkpoint(model)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", f"{total_parameters:,}")

    # Evaluate
    results, total_tp, total_fp, total_fn, total_tn = (
        evaluate(model, test_loader)
    )

    # --------------------------------------------------------
    # Macro metrics: average across images
    # --------------------------------------------------------

    macro_metrics = {
        key: float(np.mean([item[key] for item in results]))
        for key in ["dice", "iou", "precision", "recall"]
    }

    # --------------------------------------------------------
    # Global metrics: calculate using all pixels together
    # --------------------------------------------------------

    global_metrics = calculate_metrics(
        total_tp,
        total_fp,
        total_fn
    )

    # --------------------------------------------------------
    # Failure analysis
    # --------------------------------------------------------

    fp_share = (
        total_fp / (total_fp + total_fn + 1e-7)
    )

    fn_share = (
        total_fn / (total_fp + total_fn + 1e-7)
    )

    failure_categories = {}

    for item in results:

        category = item["failure_category"]

        failure_categories[category] = (
            failure_categories.get(category, 0) + 1
        )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("TEST EVALUATION RESULTS")
    print("=" * 65)

    print("\nMACRO METRICS (IMAGE-LEVEL AVERAGE)")

    for key, value in macro_metrics.items():
        print(f"{key.capitalize()}: {value:.6f}")

    print("\nGLOBAL METRICS (ALL PIXELS)")

    for key, value in global_metrics.items():
        print(f"{key.capitalize()}: {value:.6f}")

    print("\nPIXEL COUNTS")

    print("TP:", f"{total_tp:,}")
    print("FP:", f"{total_fp:,}")
    print("FN:", f"{total_fn:,}")
    print("TN:", f"{total_tn:,}")

    print("\nERROR DISTRIBUTION")

    print(f"FP share: {fp_share * 100:.2f}%")
    print(f"FN share: {fn_share * 100:.2f}%")

    print("\nIMAGE-LEVEL FAILURE ANALYSIS")

    for category, count in failure_categories.items():

        percentage = count / len(results) * 100

        print(
            f"{category}: {count} "
            f"({percentage:.2f}%)"
        )

    # --------------------------------------------------------
    # SAVE PER-IMAGE CSV
    # --------------------------------------------------------

    csv_path = OUTPUT_DIR / "per_image_results.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------------
    # SAVE SUMMARY JSON
    # --------------------------------------------------------

    summary = {
        "model": "U-KAN + Strip Attention",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": int(
            torch.load(
                CHECKPOINT_PATH,
                map_location="cpu",
                weights_only=False
            )["epoch"]
        ),
        "dataset": "ARCADE Stenosis",
        "test_images": len(test_dataset),
        "image_size": IMAGE_SIZE,
        "threshold": THRESHOLD,
        "macro_metrics": macro_metrics,
        "global_metrics": global_metrics,
        "pixel_counts": {
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "TN": total_tn
        },
        "error_distribution": {
            "FP_share": fp_share,
            "FN_share": fn_share
        },
        "failure_categories": failure_categories
    }

    json_path = OUTPUT_DIR / "test_summary.json"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("TEST EVALUATION COMPLETED")
    print("=" * 65)

    print("Per-image CSV:", csv_path)
    print("Summary JSON:", json_path)


if __name__ == "__main__":
    main()
