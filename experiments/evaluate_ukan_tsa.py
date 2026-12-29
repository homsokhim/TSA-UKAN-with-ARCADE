
import sys
import json
import csv
from pathlib import Path
from collections import Counter

import torch
import numpy as np
from torch.utils.data import DataLoader

# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

# This script must be inside the experiments folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

UKAN_SOURCE = PROJECT_ROOT / "third_party" / "U-KAN" / "Seg_UKAN"

if str(UKAN_SOURCE) not in sys.path:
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

# Frozen threshold selected using validation data.
THRESHOLD = 0.50

BATCH_SIZE = 1
NUM_WORKERS = 0
EXPECTED_TEST_IMAGES = 300

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Correct k=3 checkpoint path.
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "ukan_tsa_k3"
    / "checkpoints"
    / "best_model.pth"
)

# Separate output folder for final test results.
OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "ukan_tsa_k3"
    / "test_evaluation_threshold_050"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 4. BUILD MODEL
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
        use_strip_attention=False,
        use_tsa=True
    )

    return model.to(DEVICE)


# ============================================================
# 5. LOAD BEST CHECKPOINT
# ============================================================

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT_PATH}"
        )

    model = build_model()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    # Verify the checkpoint configuration.
    if checkpoint.get("use_tsa") is not True:
        raise RuntimeError(
            "Checkpoint metadata does not confirm TSA=True."
        )

    if checkpoint.get("use_strip_attention") is not False:
        raise RuntimeError(
            "Checkpoint metadata does not confirm "
            "Strip Attention=False."
        )

    # Load model weights.
    # Load model weights.
    state_dict = checkpoint["model_state_dict"]

    # Rename TSA KAN gate keys to match the current architecture.
    state_dict = {
        key.replace("tsa.kan_gate.", "tsa.gate."): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    print("\nCheckpoint loaded successfully.")
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Best epoch:", checkpoint["epoch"])
    print(
        "Best validation Dice:",
        checkpoint["best_val_dice"]
    )
    print("TSA:", checkpoint["use_tsa"])
    print(
        "Strip Attention:",
        checkpoint["use_strip_attention"]
    )
    print("Test threshold:", THRESHOLD)

    return model, checkpoint


# ============================================================
# 6. LOAD TEST DATASET
# ============================================================

def create_test_loader():

    test_dataset = ARCADEUKANDataset(
        split="test",
        image_size=IMAGE_SIZE
    )

    if len(test_dataset) != EXPECTED_TEST_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_IMAGES} test images, "
            f"but found {len(test_dataset)}."
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=False
    )

    print("\nTest dataset loaded.")
    print("Test images:", len(test_dataset))
    print("Batch size:", BATCH_SIZE)
    print("Image size:", IMAGE_SIZE)

    return test_loader


# ============================================================
# 7. CALCULATE METRICS
# ============================================================

def calculate_metrics(tp, fp, fn, tn):

    eps = 1e-7

    dice = (2 * tp + eps) / (
        2 * tp + fp + fn + eps
    )

    iou = (tp + eps) / (
        tp + fp + fn + eps
    )

    precision = (tp + eps) / (
        tp + fp + eps
    )

    recall = (tp + eps) / (
        tp + fn + eps
    )

    specificity = (tn + eps) / (
        tn + fp + eps
    )

    accuracy = (tp + tn + eps) / (
        tp + tn + fp + fn + eps
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "accuracy": float(accuracy)
    }


# ============================================================
# 8. IMAGE-LEVEL FAILURE CLASSIFICATION
# ============================================================

def classify_failure(tp, fp, fn):

    # No false positives and no false negatives.
    if fp == 0 and fn == 0:
        return "Perfect"

    # No correct overlap, but both FP and FN exist.
    elif tp == 0 and fp > 0 and fn > 0:
        return "FP_and_FN_no_overlap"

    # Both FP and FN exist, with some correct overlap.
    elif tp > 0 and fp > 0 and fn > 0:
        return "FP_and_FN_with_overlap"

    # No prediction at all, while ground truth exists.
    elif tp == 0 and fp == 0 and fn > 0:
        return "No_prediction_FN_only"

    # Only false negatives.
    elif fn > 0 and fp == 0:
        return "FN_only"

    # Only false positives.
    elif fp > 0 and fn == 0:
        return "FP_only"

    return "Other"


# ============================================================
# 9. TEST EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(model, test_loader):

    per_image_results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    print("\nStarting final test evaluation...")
    print("Threshold:", THRESHOLD)

    for image_index, (images, masks) in enumerate(test_loader):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        # Forward pass.
        logits = model(images)

        # Convert logits to probabilities.
        probabilities = torch.sigmoid(logits)

        # Apply the frozen threshold.
        predictions = probabilities >= THRESHOLD
        targets = masks >= 0.5

        predictions = predictions.bool()
        targets = targets.bool()

        # Pixel-level confusion matrix.
        tp = int((predictions & targets).sum().item())
        fp = int((predictions & ~targets).sum().item())
        fn = int((~predictions & targets).sum().item())
        tn = int((~predictions & ~targets).sum().item())

        # Calculate metrics for this image.
        metrics = calculate_metrics(
            tp, fp, fn, tn
        )

        # Image-level failure classification.
        failure_type = classify_failure(
            tp, fp, fn
        )

        # Accumulate global pixel counts.
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

        per_image_results.append({
            "image_index": image_index,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            **metrics,
            "failure_type": failure_type
        })

        # Progress.
        if (image_index + 1) % 25 == 0:

            print(
                f"Evaluated {image_index + 1}/"
                f"{len(test_loader)} images"
            )

    # --------------------------------------------------------
    # Macro metrics: average across individual images.
    # --------------------------------------------------------

    metric_names = [
        "dice",
        "iou",
        "precision",
        "recall",
        "specificity",
        "accuracy"
    ]

    macro_metrics = {
        name: float(
            np.mean([
                result[name]
                for result in per_image_results
            ])
        )
        for name in metric_names
    }

    # --------------------------------------------------------
    # Global metrics: calculate from all pixel counts.
    # --------------------------------------------------------

    global_metrics = calculate_metrics(
        total_tp,
        total_fp,
        total_fn,
        total_tn
    )

    # --------------------------------------------------------
    # Failure analysis.
    # --------------------------------------------------------

    failure_counts = Counter(
        result["failure_type"]
        for result in per_image_results
    )

    number_of_images = len(per_image_results)

    failure_analysis = {}

    for category, count in failure_counts.items():

        failure_analysis[category] = {
            "count": int(count),
            "percentage": float(
                count / number_of_images * 100
            )
        }

    # Pixel-level FP/FN contribution.
    total_errors = total_fp + total_fn

    fp_error_percentage = (
        total_fp / total_errors * 100
        if total_errors > 0 else 0.0
    )

    fn_error_percentage = (
        total_fn / total_errors * 100
        if total_errors > 0 else 0.0
    )

    pixel_error_analysis = {
        "FP_percentage_of_errors": float(
            fp_error_percentage
        ),
        "FN_percentage_of_errors": float(
            fn_error_percentage
        ),
        "total_FP": int(total_fp),
        "total_FN": int(total_fn)
    }

    return {
        "macro": macro_metrics,
        "global": global_metrics,

        "counts": {
            "TP": int(total_tp),
            "FP": int(total_fp),
            "FN": int(total_fn),
            "TN": int(total_tn)
        },

        "failure_analysis": failure_analysis,
        "pixel_error_analysis": pixel_error_analysis,
        "per_image": per_image_results
    }


# ============================================================
# 10. SAVE RESULTS
# ============================================================

def save_results(results, checkpoint):

    # --------------------------------------------------------
    # Save per-image CSV.
    # --------------------------------------------------------

    csv_path = OUTPUT_DIR / "per_image_metrics.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                results["per_image"][0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(results["per_image"])

    # --------------------------------------------------------
    # Save summary JSON.
    # --------------------------------------------------------

    summary = {
        "model": "U-KAN + Tubular-Strip Attention",
        "experiment": "UKAN_TSA_K3_ARCADE",
        "tsa_kernel_size": 3,
        "dataset": "ARCADE Stenosis",
        "split": "test",
        "number_of_images": len(results["per_image"]),

        "checkpoint": str(CHECKPOINT_PATH),
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_dice": float(
            checkpoint["best_val_dice"]
        ),

        "threshold": THRESHOLD,
        "image_size": IMAGE_SIZE,

        "macro_metrics": results["macro"],
        "global_metrics": results["global"],

        "pixel_counts": results["counts"],

        "failure_analysis": results["failure_analysis"],

        "pixel_error_analysis": results[
            "pixel_error_analysis"
        ]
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

    return csv_path, json_path


# ============================================================
# 11. PRINT FINAL RESULTS
# ============================================================

def print_results(results):

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    print("\nMACRO METRICS")

    for key, value in results["macro"].items():

        print(
            f"{key.capitalize():15s}: {value:.6f}"
        )

    print("\nGLOBAL METRICS")

    for key, value in results["global"].items():

        print(
            f"{key.capitalize():15s}: {value:.6f}"
        )

    print("\nPIXEL COUNTS")

    for key, value in results["counts"].items():

        print(
            f"{key}: {value:,}"
        )

    print("\nPIXEL-LEVEL ERROR ANALYSIS")

    for key, value in results["pixel_error_analysis"].items():

        if "percentage" in key:
            print(f"{key}: {value:.2f}%")
        else:
            print(f"{key}: {value:,}")

    print("\nIMAGE-LEVEL FAILURE ANALYSIS")

    for category, values in results["failure_analysis"].items():

        print(
            f"{category:35s}: "
            f"{values['count']:3d} images "
            f"({values['percentage']:.2f}%)"
        )


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("U-KAN + TSA K3 FINAL TEST EVALUATION")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Threshold:", THRESHOLD)

    set_seed(SEED)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # Load best checkpoint.
    model, checkpoint = load_model()

    # Load untouched test split.
    test_loader = create_test_loader()

    # Evaluate.
    results = evaluate(
        model,
        test_loader
    )

    # Print metrics.
    print_results(results)

    # Save files.
    csv_path, json_path = save_results(
        results,
        checkpoint
    )

    print("\n" + "=" * 65)
    print("SAVED RESULTS")
    print("=" * 65)

    print("Per-image CSV:")
    print(csv_path)

    print("\nSummary JSON:")
    print(json_path)

    print("\nFinal test evaluation completed successfully.")


if __name__ == "__main__":
    main()
