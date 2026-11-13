
import sys
import json
import csv
import time
import cv2
import numpy as np
import torch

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

if str(UKAN_SOURCE) not in sys.path:
    sys.path.insert(0, str(UKAN_SOURCE))

from archs import UKAN
from data.ukan_arcade_dataset import ARCADEUKANDataset


CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "ukan"
    / "checkpoints"
    / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "ukan"
    / "evaluation"
)

PREDICTION_DIR = OUTPUT_DIR / "predicted_masks"
COMPARISON_DIR = OUTPUT_DIR / "comparisons"

IMAGE_SIZE = 512
INPUT_CHANNELS = 1
NUM_CLASSES = 1
EMBED_DIMS = [128, 160, 256]

NO_KAN = False
DEEP_SUPERVISION = False

THRESHOLD = 0.50
BATCH_SIZE = 1
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPSILON = 1e-7


# ============================================================
# 2. CREATE OUTPUT DIRECTORIES
# ============================================================

def create_directories():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. BUILD THE SAME MODEL USED DURING TRAINING
# ============================================================

def build_model():

    model = UKAN(
        num_classes=NUM_CLASSES,
        input_channels=INPUT_CHANNELS,
        deep_supervision=DEEP_SUPERVISION,
        img_size=IMAGE_SIZE,
        in_chans=INPUT_CHANNELS,
        embed_dims=EMBED_DIMS,
        no_kan=NO_KAN
    )

    # Same grayscale adaptation as train_ukan.py
    old_conv = model.encoder1.conv[0]

    model.encoder1.conv[0] = torch.nn.Conv2d(
        in_channels=INPUT_CHANNELS,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=(old_conv.bias is not None),
        padding_mode=old_conv.padding_mode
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

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE
        )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "model_state_dict not found in checkpoint."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    print("\nCheckpoint loaded successfully.")
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print(
        "Best validation Dice:",
        checkpoint.get("best_val_dice")
    )

    return model


# ============================================================
# 5. METRIC CALCULATION
# ============================================================

def calculate_metrics(tp, fp, fn):

    dice = (
        (2 * tp + EPSILON)
        / (2 * tp + fp + fn + EPSILON)
    )

    iou = (
        (tp + EPSILON)
        / (tp + fp + fn + EPSILON)
    )

    precision = (
        (tp + EPSILON)
        / (tp + fp + EPSILON)
    )

    recall = (
        (tp + EPSILON)
        / (tp + fn + EPSILON)
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall)
    }


# ============================================================
# 6. CREATE VISUAL COMPARISONS
# ============================================================

def save_visualizations(
    image,
    ground_truth,
    prediction,
    filename
):

    # Convert grayscale image to BGR
    background = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2BGR
    )

    # Ground truth overlay: green
    gt_overlay = background.copy()

    gt_overlay[ground_truth > 0] = (
        0, 255, 0
    )

    gt_overlay = cv2.addWeighted(
        background,
        0.65,
        gt_overlay,
        0.35,
        0
    )

    # Prediction overlay: red
    pred_overlay = background.copy()

    pred_overlay[prediction > 0] = (
        0, 0, 255
    )

    pred_overlay = cv2.addWeighted(
        background,
        0.65,
        pred_overlay,
        0.35,
        0
    )

    # Combined comparison:
    # Green = correct positive prediction
    # Red = false positive
    # Blue = false negative

    comparison = background.copy()

    true_positive = (
        (ground_truth > 0)
        & (prediction > 0)
    )

    false_positive = (
        (ground_truth == 0)
        & (prediction > 0)
    )

    false_negative = (
        (ground_truth > 0)
        & (prediction == 0)
    )

    comparison[true_positive] = (
        0, 255, 0
    )

    comparison[false_positive] = (
        0, 0, 255
    )

    comparison[false_negative] = (
        255, 0, 0
    )

    # Save predicted mask
    cv2.imwrite(
        str(PREDICTION_DIR / filename),
        prediction
    )

    # Label comparison panels
    original = background.copy()

    cv2.putText(
        original, "Original",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2
    )

    cv2.putText(
        gt_overlay, "Ground Truth",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2
    )

    cv2.putText(
        pred_overlay, "Prediction",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2
    )

    cv2.putText(
        comparison, "TP: Green | FP: Red | FN: Blue",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (255, 255, 255), 2
    )

    panel = np.hstack([
        original,
        gt_overlay,
        pred_overlay,
        comparison
    ])

    cv2.imwrite(
        str(COMPARISON_DIR / filename),
        panel
    )


# ============================================================
# 7. EVALUATE TEST DATASET
# ============================================================

@torch.no_grad()
def evaluate(model, test_loader):

    model.eval()

    per_image_results = []

    global_tp = 0
    global_fp = 0
    global_fn = 0
    global_tn = 0

    total_images = len(test_loader.dataset)

    start_time = time.time()

    print("\nStarting Vanilla U-KAN test evaluation...")
    print("Test images:", total_images)
    print("Threshold:", THRESHOLD)

    for index, (images, masks) in enumerate(test_loader):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        # Handle deep-supervision output defensively
        if isinstance(outputs, (tuple, list)):
            outputs = outputs[0]

        probabilities = torch.sigmoid(outputs)

        predictions = (
            probabilities >= THRESHOLD
        )

        targets = masks >= 0.5

        predictions = predictions.bool()
        targets = targets.bool()

        tp = int(
            (predictions & targets).sum().item()
        )

        fp = int(
            (predictions & ~targets).sum().item()
        )

        fn = int(
            (~predictions & targets).sum().item()
        )

        tn = int(
            (~predictions & ~targets).sum().item()
        )

        metrics = calculate_metrics(
            tp, fp, fn
        )

        global_tp += tp
        global_fp += fp
        global_fn += fn
        global_tn += tn

        # Recover original filename from dataset
        image_path, mask_path = (
            test_loader.dataset.samples[index]
        )

        filename = image_path.stem + ".png"

        image_np = (
            images[0, 0]
            .cpu()
            .numpy() * 255
        ).clip(0, 255).astype(np.uint8)

        gt_np = (
            targets[0, 0]
            .cpu()
            .numpy().astype(np.uint8) * 255
        )

        pred_np = (
            predictions[0, 0]
            .cpu()
            .numpy().astype(np.uint8) * 255
        )

        save_visualizations(
            image_np,
            gt_np,
            pred_np,
            filename
        )

        per_image_results.append({
            "image": image_path.name,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "dice": metrics["dice"],
            "iou": metrics["iou"],
            "precision": metrics["precision"],
            "recall": metrics["recall"]
        })

        if (index + 1) % 25 == 0:
            print(
                f"Processed {index + 1}/{total_images}"
            )

    elapsed_time = time.time() - start_time

    # ========================================================
    # MACRO AVERAGE
    # ========================================================

    macro_metrics = {}

    for metric in [
        "dice",
        "iou",
        "precision",
        "recall"
    ]:

        macro_metrics[metric] = float(
            np.mean([
                row[metric]
                for row in per_image_results
            ])
        )

    # ========================================================
    # GLOBAL PIXEL METRICS
    # ========================================================

    global_metrics = calculate_metrics(
        global_tp,
        global_fp,
        global_fn
    )

    total_pixels = (
        global_tp + global_fp
        + global_fn + global_tn
    )

    specificity = (
        (global_tn + EPSILON)
        / (global_tn + global_fp + EPSILON)
    )

    accuracy = (
        (global_tp + global_tn + EPSILON)
        / (total_pixels + EPSILON)
    )

    # ========================================================
    # SAVE PER-IMAGE CSV
    # ========================================================

    csv_path = OUTPUT_DIR / "per_image_metrics.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(per_image_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(per_image_results)

    # ========================================================
    # SAVE SUMMARY JSON
    # ========================================================

    summary = {
        "model": "Vanilla U-KAN",
        "dataset": "ARCADE Stenosis",
        "split": "test",
        "test_images": total_images,
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": 58,
        "threshold": THRESHOLD,
        "image_size": IMAGE_SIZE,

        "macro_metrics": macro_metrics,

        "global_metrics": global_metrics,

        "global_counts": {
            "TP": global_tp,
            "FP": global_fp,
            "FN": global_fn,
            "TN": global_tn
        },

        "specificity": float(specificity),
        "accuracy": float(accuracy),

        "evaluation_time_seconds": elapsed_time,
        "evaluation_time_minutes": elapsed_time / 60
    }

    json_path = OUTPUT_DIR / "evaluation_summary.json"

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

    return summary


# ============================================================
# 8. MAIN
# ============================================================

def main():

    create_directories()

    print("=" * 65)
    print("VANILLA U-KAN TEST EVALUATION")
    print("=" * 65)

    print("Python:", sys.executable)
    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Load test dataset only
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

    print("Test dataset:", len(test_dataset))

    # Build model
    model = build_model()

    # Load epoch 58 best checkpoint
    model = load_checkpoint(model)

    # Evaluate
    summary = evaluate(
        model,
        test_loader
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n" + "=" * 65)
    print("VANILLA U-KAN TEST RESULTS")
    print("=" * 65)

    print("\nMACRO METRICS")

    for name, value in summary["macro_metrics"].items():
        print(f"{name.capitalize()}: {value:.6f}")

    print("\nGLOBAL PIXEL METRICS")

    for name, value in summary["global_metrics"].items():
        print(f"{name.capitalize()}: {value:.6f}")

    print("\nGLOBAL COUNTS")

    for name, value in summary["global_counts"].items():
        print(f"{name}: {value:,}")

    print("\nSpecificity:", f"{summary['specificity']:.6f}")
    print("Accuracy:", f"{summary['accuracy']:.6f}")

    print(
        "\nEvaluation time:",
        f"{summary['evaluation_time_minutes']:.2f} minutes"
    )

    print("\nSaved results:", OUTPUT_DIR)
    print("=" * 65)
    print("EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
