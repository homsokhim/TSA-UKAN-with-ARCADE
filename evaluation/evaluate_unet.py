
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.arcade_dataset import create_dataloaders
from model.unet import UNet


# ============================================================
# 1. CONFIGURATION
# ============================================================

BATCH_SIZE = 2
THRESHOLD = 0.5
BASE_CHANNELS = 32

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "stenosis_binary_segmentation"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "unet"
    / "checkpoints"
    / "best_model.pth"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "unet"
    / "test_evaluation"
)

PREDICTION_DIR = RESULTS_DIR / "predicted_masks"
OVERLAY_DIR = RESULTS_DIR / "overlays"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD MODEL
# ============================================================

def load_model(device):

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    # Load the best validation checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model_config = checkpoint.get(
        "model_config",
        {
            "in_channels": 1,
            "out_channels": 1,
            "base_channels": BASE_CHANNELS
        }
    )

    model = UNet(
        in_channels=model_config["in_channels"],
        out_channels=model_config["out_channels"],
        base_channels=model_config["base_channels"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    print("\nModel loaded successfully!")
    print(f"Best training epoch: {checkpoint['epoch']}")
    print(f"Best validation Dice: {checkpoint['best_val_dice']:.4f}")

    return model


# ============================================================
# 3. CALCULATE METRICS
# ============================================================

def calculate_metrics(prediction, target):

    """
    Calculate binary segmentation metrics for one image.

    prediction: binary prediction (0 or 1)
    target: binary ground truth (0 or 1)
    """

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    tp = int(np.logical_and(prediction, target).sum())

    fp = int(np.logical_and(prediction, ~target).sum())

    fn = int(np.logical_and(~prediction, target).sum())

    tn = int(np.logical_and(~prediction, ~target).sum())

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

    specificity = (
        tn + smooth
    ) / (
        tn + fp + smooth
    )

    accuracy = (
        tp + tn
    ) / (
        tp + tn + fp + fn + smooth
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Dice": float(dice),
        "IoU": float(iou),
        "Precision": float(precision),
        "Recall": float(recall),
        "Specificity": float(specificity),
        "Accuracy": float(accuracy)
    }


# ============================================================
# 4. SAVE PREDICTED MASK
# ============================================================

def save_prediction_mask(prediction, filename):

    """
    Save predicted binary mask.

    Background = 0 (black)
    Stenosis = 255 (white)
    """

    mask = (prediction * 255).astype(np.uint8)

    image = Image.fromarray(mask)

    image.save(PREDICTION_DIR / filename)


# ============================================================
# 5. SAVE GROUND TRUTH AND PREDICTION OVERLAY
# ============================================================

def save_overlay(image_tensor, prediction, target, filename):

    """
    Color visualization:

    Green = Ground truth only
    Red = Prediction only
    Yellow = Correct overlap
    """

    # Convert normalized grayscale tensor to 0-255
    original = (
        image_tensor.squeeze().cpu().numpy() * 255
    ).clip(0, 255).astype(np.uint8)

    # Convert grayscale image to RGB
    overlay = np.stack(
        [original, original, original],
        axis=-1
    )

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    # Ground truth only: Green
    gt_only = np.logical_and(target, ~prediction)
    overlay[gt_only] = [0, 255, 0]

    # Prediction only: Red
    pred_only = np.logical_and(prediction, ~target)
    overlay[pred_only] = [255, 0, 0]

    # Correct overlap: Yellow
    overlap = np.logical_and(prediction, target)
    overlay[overlap] = [255, 255, 0]

    Image.fromarray(overlay).save(
        OVERLAY_DIR / filename
    )


# ============================================================
# 6. MAIN EVALUATION
# ============================================================

def main():

    print("=" * 60)
    print("U-NET FINAL TEST EVALUATION")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Probability threshold: {THRESHOLD}")

    # --------------------------------------------------------
    # Load test DataLoader
    # --------------------------------------------------------

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_ROOT}"
        )

    _, _, test_loader = create_dataloaders(
        dataset_root=str(DATASET_ROOT),
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    print(f"\nTest images: {len(test_loader.dataset)}")
    print(f"Test batches: {len(test_loader)}")

    # --------------------------------------------------------
    # Load best U-Net checkpoint
    # --------------------------------------------------------

    model = load_model(device)

    # --------------------------------------------------------
    # Evaluation variables
    # --------------------------------------------------------

    all_results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    # --------------------------------------------------------
    # Evaluate test images
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        image_index = 0

        for batch_index, (images, masks) in enumerate(test_loader):

            images = images.to(device)
            masks = masks.to(device)

            # Model prediction
            logits = model(images)

            # Convert logits to probabilities
            probabilities = torch.sigmoid(logits)

            # Apply fixed threshold
            predictions = (
                probabilities >= THRESHOLD
            ).float()

            # Move results to CPU
            predictions_np = predictions.cpu().numpy()
            masks_np = masks.cpu().numpy()

            # Process each image separately
            for i in range(images.size(0)):

                prediction = predictions_np[i, 0]
                target = masks_np[i, 0]

                # Calculate metrics
                metrics = calculate_metrics(
                    prediction,
                    target
                )

                filename = f"{image_index:04d}.png"

                # Save predicted mask
                save_prediction_mask(
                    prediction,
                    filename
                )

                # Save overlay
                save_overlay(
                    images[i],
                    prediction,
                    target,
                    filename
                )

                # Save per-image results
                result = {
                    "image": filename,
                    **metrics
                }

                all_results.append(result)

                # Accumulate confusion matrix counts
                total_tp += metrics["TP"]
                total_fp += metrics["FP"]
                total_fn += metrics["FN"]
                total_tn += metrics["TN"]

                image_index += 1

            if (batch_index + 1) % 25 == 0:

                print(
                    f"Evaluated batches: "
                    f"{batch_index + 1}/{len(test_loader)}"
                )

    # ========================================================
    # 7. CALCULATE FINAL DATASET METRICS
    # ========================================================

    # Macro average:
    # Calculate each image's metric, then average images.

    metric_names = [
        "Dice",
        "IoU",
        "Precision",
        "Recall",
        "Specificity",
        "Accuracy"
    ]

    macro_metrics = {}

    for metric in metric_names:

        macro_metrics[metric] = float(
            np.mean([
                result[metric]
                for result in all_results
            ])
        )

    # Micro/global metrics:
    # Combine pixel counts from all test images.

    global_metrics = calculate_metrics(
        np.array([1] * total_tp + [0] * total_fp),
        np.array([1] * total_tp + [0] * total_fn)
    ) if False else None

    smooth = 1e-7

    global_dice = (
        2 * total_tp + smooth
    ) / (
        2 * total_tp + total_fp + total_fn + smooth
    )

    global_iou = (
        total_tp + smooth
    ) / (
        total_tp + total_fp + total_fn + smooth
    )

    global_precision = (
        total_tp + smooth
    ) / (
        total_tp + total_fp + smooth
    )

    global_recall = (
        total_tp + smooth
    ) / (
        total_tp + total_fn + smooth
    )

    global_specificity = (
        total_tn + smooth
    ) / (
        total_tn + total_fp + smooth
    )

    global_accuracy = (
        total_tp + total_tn
    ) / (
        total_tp + total_tn + total_fp + total_fn + smooth
    )

    global_metrics = {
        "Dice": float(global_dice),
        "IoU": float(global_iou),
        "Precision": float(global_precision),
        "Recall": float(global_recall),
        "Specificity": float(global_specificity),
        "Accuracy": float(global_accuracy)
    }

    # ========================================================
    # 8. SAVE PER-IMAGE CSV
    # ========================================================

    csv_path = RESULTS_DIR / "per_image_metrics.csv"

    with open(csv_path, "w", newline="") as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)

    # ========================================================
    # 9. SAVE SUMMARY JSON
    # ========================================================

    summary = {
        "model": "U-Net",
        "checkpoint": str(CHECKPOINT_PATH),
        "threshold": THRESHOLD,
        "test_images": len(all_results),

        "macro_average": macro_metrics,

        "global_pixel_metrics": global_metrics,

        "confusion_matrix": {
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "TN": total_tn
        }
    }

    json_path = RESULTS_DIR / "evaluation_summary.json"

    with open(json_path, "w") as json_file:

        json.dump(summary, json_file, indent=4)

    # ========================================================
    # 10. DISPLAY FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 60)
    print("U-NET TEST EVALUATION RESULTS")
    print("=" * 60)

    print(f"Total test images: {len(all_results)}")

    print("\nMACRO AVERAGE (average across images):")

    for name, value in macro_metrics.items():
        print(f"{name:15s}: {value:.4f}")

    print("\nGLOBAL PIXEL METRICS:")

    for name, value in global_metrics.items():
        print(f"{name:15s}: {value:.4f}")

    print("\nCONFUSION MATRIX COUNTS:")

    print(f"True Positive:  {total_tp:,}")
    print(f"False Positive: {total_fp:,}")
    print(f"False Negative: {total_fn:,}")
    print(f"True Negative:  {total_tn:,}")

    print("\nSaved files:")

    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print(f"Predictions: {PREDICTION_DIR}")
    print(f"Overlays: {OVERLAY_DIR}")

    print("\nTEST EVALUATION COMPLETED!")
    print("=" * 60)


# ============================================================
# 11. RUN
# ============================================================

if __name__ == "__main__":
    main()
