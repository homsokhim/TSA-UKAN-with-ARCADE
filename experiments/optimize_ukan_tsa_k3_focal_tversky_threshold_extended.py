
import sys
import json
import csv
import torch
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader

# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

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

BATCH_SIZE = 1
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "ukan_tsa_k3_focal_tversky"
    / "checkpoints"
    / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "ukan_tsa_k3_focal_tversky"
    / "threshold_optimization"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Expanded coarse search:
# - Log-spaced thresholds below 0.001 to check whether the previous
#   lower-bound optimum continues improving.
# - Original linear search from 0.001 to 0.90 is retained.
LOWER_THRESHOLD_MIN = 1e-6
LOWER_THRESHOLD_MAX = 1e-3
LOWER_THRESHOLD_POINTS = 41

LOW_THRESHOLD_GRID = np.geomspace(
    LOWER_THRESHOLD_MIN,
    LOWER_THRESHOLD_MAX,
    LOWER_THRESHOLD_POINTS
)

STANDARD_THRESHOLD_GRID = np.arange(0.001, 0.901, 0.01)

COARSE_THRESHOLDS = np.unique(
    np.round(
        np.concatenate([LOW_THRESHOLD_GRID, STANDARD_THRESHOLD_GRID]),
        8
    )
)

# Fine search settings for the ordinary threshold range.
FINE_STEP = 0.001
FINE_RANGE = 0.02

# If the best coarse threshold is in the very-low range, refine it
# multiplicatively (log scale) instead of stopping at 0.001.
LOW_THRESHOLD_FINE_POINTS = 81
LOW_THRESHOLD_FINE_MIN = 1e-7
LOW_THRESHOLD_FINE_MAX = 0.01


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
        use_strip_attention=False,
        use_tsa=True
    )

    return model.to(DEVICE)


# ============================================================
# 4. LOAD BEST CHECKPOINT
# ============================================================

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = build_model()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if checkpoint.get("experiment_name") != "UKAN_TSA_K3_FOCAL_TVERSKY":
        raise RuntimeError(
            "Wrong checkpoint. Expected Experiment 5B "
            "'UKAN_TSA_K3_FOCAL_TVERSKY', got "
            f"{checkpoint.get('experiment_name')!r}."
        )

    if int(checkpoint.get("epoch", -1)) != 27:
        raise RuntimeError(
            f"Expected best checkpoint epoch 27, got {checkpoint.get('epoch')}."
        )

    if checkpoint.get("tsa_kernel_size") != 3:
        raise RuntimeError(
            f"Expected TSA kernel size 3, got {checkpoint.get('tsa_kernel_size')}."
        )

    if checkpoint.get("use_tsa") is not True:
        raise RuntimeError("Checkpoint is not a TSA model.")

    if checkpoint.get("use_strip_attention") is not False:
        raise RuntimeError(
            "Unexpected Strip Attention configuration."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    print("Checkpoint loaded successfully.")
    print("Best epoch:", checkpoint["epoch"])
    print("Best validation Dice:", checkpoint["best_val_dice"])

    return model, checkpoint


# ============================================================
# 5. LOAD VALIDATION DATA
# ============================================================

def create_validation_loader():

    dataset = ARCADEUKANDataset(
        split="val",
        image_size=IMAGE_SIZE
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=False
    )

    print("Validation images:", len(dataset))

    return loader


# ============================================================
# 6. COLLECT MODEL PROBABILITIES
# ============================================================

@torch.no_grad()
def collect_predictions(model, loader):

    all_probabilities = []
    all_masks = []

    print("\nGenerating validation predictions...")

    for index, (images, masks) in enumerate(loader):

        images = images.to(DEVICE)

        logits = model(images)

        probabilities = torch.sigmoid(logits)

        # Store predictions and masks on CPU.
        all_probabilities.append(
            probabilities.squeeze(0).squeeze(0).cpu().numpy()
        )

        all_masks.append(
            (masks.squeeze(0).squeeze(0).cpu().numpy() >= 0.5)
        )

        if (index + 1) % 25 == 0:
            print(
                f"Processed {index + 1}/{len(loader)} images"
            )

    probabilities = np.stack(
        all_probabilities
    ).astype(np.float32)

    masks = np.stack(
        all_masks
    ).astype(bool)

    print("Prediction array shape:", probabilities.shape)
    print("Ground-truth array shape:", masks.shape)

    return probabilities, masks


# ============================================================
# 7. CALCULATE METRICS FOR ONE THRESHOLD
# ============================================================

def evaluate_threshold(probabilities, masks, threshold):

    predictions = probabilities >= threshold

    tp = np.sum(
        predictions & masks,
        axis=(1, 2),
        dtype=np.int64
    )

    fp = np.sum(
        predictions & ~masks,
        axis=(1, 2),
        dtype=np.int64
    )

    fn = np.sum(
        ~predictions & masks,
        axis=(1, 2),
        dtype=np.int64
    )

    tn = np.sum(
        ~predictions & ~masks,
        axis=(1, 2),
        dtype=np.int64
    )

    eps = 1e-7

    # Per-image metrics
    dice = (
        2 * tp + eps
    ) / (
        2 * tp + fp + fn + eps
    )

    iou = (
        tp + eps
    ) / (
        tp + fp + fn + eps
    )

    precision = (
        tp + eps
    ) / (
        tp + fp + eps
    )

    recall = (
        tp + eps
    ) / (
        tp + fn + eps
    )

    specificity = (
        tn + eps
    ) / (
        tn + fp + eps
    )

    accuracy = (
        tp + tn + eps
    ) / (
        tp + tn + fp + fn + eps
    )

    # Macro metrics
    macro = {
        "dice": float(np.mean(dice)),
        "iou": float(np.mean(iou)),
        "precision": float(np.mean(precision)),
        "recall": float(np.mean(recall)),
        "specificity": float(np.mean(specificity)),
        "accuracy": float(np.mean(accuracy))
    }

    # Global pixel counts
    total_tp = int(np.sum(tp))
    total_fp = int(np.sum(fp))
    total_fn = int(np.sum(fn))
    total_tn = int(np.sum(tn))

    # Global metrics
    global_dice = (
        2 * total_tp + eps
    ) / (
        2 * total_tp + total_fp + total_fn + eps
    )

    global_iou = (
        total_tp + eps
    ) / (
        total_tp + total_fp + total_fn + eps
    )

    global_precision = (
        total_tp + eps
    ) / (
        total_tp + total_fp + eps
    )

    global_recall = (
        total_tp + eps
    ) / (
        total_tp + total_fn + eps
    )

    global_specificity = (
        total_tn + eps
    ) / (
        total_tn + total_fp + eps
    )

    global_accuracy = (
        total_tp + total_tn + eps
    ) / (
        total_tp + total_tn + total_fp + total_fn + eps
    )

    global_metrics = {
        "dice": float(global_dice),
        "iou": float(global_iou),
        "precision": float(global_precision),
        "recall": float(global_recall),
        "specificity": float(global_specificity),
        "accuracy": float(global_accuracy)
    }

    return {
        "threshold": float(threshold),
        "macro": macro,
        "global": global_metrics,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "TN": total_tn
    }


# ============================================================
# 8. RUN THRESHOLD SEARCH
# ============================================================

def run_threshold_search(probabilities, masks):

    results = []

    # --------------------------------------------------------
    # Coarse search
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("COARSE THRESHOLD SEARCH")
    print("=" * 60)

    for threshold in COARSE_THRESHOLDS:

        result = evaluate_threshold(
            probabilities,
            masks,
            threshold
        )

        results.append(result)

        print(
            f"Threshold: {threshold:.3f} | "
            f"Macro Dice: {result['macro']['dice']:.6f} | "
            f"Precision: {result['macro']['precision']:.6f} | "
            f"Recall: {result['macro']['recall']:.6f}"
        )

    best_coarse = max(
        results,
        key=lambda item: item["macro"]["dice"]
    )

    print("\nBest coarse threshold:",
          best_coarse["threshold"])

    # --------------------------------------------------------
    # Fine search
    # --------------------------------------------------------

    print("\\n" + "=" * 60)
    print("FINE THRESHOLD SEARCH")
    print("=" * 60)

    if best_coarse["threshold"] <= 0.00100001:
        # Search multiplicatively around the low-threshold optimum.
        # This covers thresholds below 0.001 and avoids a hard lower
        # boundary at the old minimum.
        fine_start = max(
            LOW_THRESHOLD_FINE_MIN,
            best_coarse["threshold"] / 10.0
        )
        fine_end = min(
            LOW_THRESHOLD_FINE_MAX,
            best_coarse["threshold"] * 10.0
        )
        fine_thresholds = np.geomspace(
            fine_start,
            fine_end,
            LOW_THRESHOLD_FINE_POINTS
        )
        print(
            "Low-threshold refinement:",
            f"{fine_start:.8g} to {fine_end:.8g} (log-spaced)"
        )
    else:
        fine_start = max(
            LOWER_THRESHOLD_MIN,
            best_coarse["threshold"] - FINE_RANGE
        )
        fine_end = min(
            0.99,
            best_coarse["threshold"] + FINE_RANGE
        )
        fine_thresholds = np.arange(
            fine_start,
            fine_end + FINE_STEP / 2,
            FINE_STEP
        )
        print(
            "Standard refinement:",
            f"{fine_start:.6f} to {fine_end:.6f} "
            f"(step {FINE_STEP})"
        )

    fine_thresholds = np.unique(np.round(fine_thresholds, 8))

    existing_thresholds = {
        round(float(item["threshold"]), 8) for item in results
    }

    for threshold in fine_thresholds:
        threshold = float(threshold)

        if round(threshold, 8) in existing_thresholds:
            continue

        result = evaluate_threshold(
            probabilities,
            masks,
            threshold
        )

        results.append(result)

        print(
            f"Threshold: {threshold:.8f} | "
            f"Macro Dice: {result['macro']['dice']:.6f} | "
            f"Precision: {result['macro']['precision']:.6f} | "
            f"Recall: {result['macro']['recall']:.6f}"
        )

    # Select highest macro Dice.
    # If tied, prefer threshold closest to 0.50.
    best_result = sorted(
        results,
        key=lambda item: (
            -item["macro"]["dice"],
            abs(item["threshold"] - 0.50)
        )
    )[0]

    return results, best_result


# ============================================================
# 9. SAVE RESULTS
# ============================================================

def save_results(results, best_result, checkpoint, num_images):

    # Sort by threshold
    results = sorted(
        results,
        key=lambda item: item["threshold"]
    )

    csv_path = OUTPUT_DIR / "threshold_results.csv"

    fieldnames = [
        "threshold",
        "macro_dice",
        "macro_iou",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
        "macro_accuracy",
        "global_dice",
        "global_iou",
        "global_precision",
        "global_recall",
        "global_specificity",
        "global_accuracy",
        "TP",
        "FP",
        "FN",
        "TN"
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            row = {
                "threshold": result["threshold"],
                "TP": result["TP"],
                "FP": result["FP"],
                "FN": result["FN"],
                "TN": result["TN"]
            }

            for metric, value in result["macro"].items():
                row[f"macro_{metric}"] = value

            for metric, value in result["global"].items():
                row[f"global_{metric}"] = value

            writer.writerow(row)

    summary = {
        "model": "U-KAN + Tubular-Strip Attention",
        "dataset": "ARCADE Stenosis",
        "split": "validation",
        "number_of_images": num_images,
        "checkpoint": str(CHECKPOINT_PATH),
        "best_epoch": checkpoint["epoch"],
        "selection_metric": "Validation macro Dice",
        "selected_threshold": best_result["threshold"],
        "selected_macro_metrics": best_result["macro"],
        "selected_global_metrics": best_result["global"],
        "pixel_counts": {
            "TP": best_result["TP"],
            "FP": best_result["FP"],
            "FN": best_result["FN"],
            "TN": best_result["TN"]
        },
        "threshold_search": {
            "coarse_threshold_count": int(len(COARSE_THRESHOLDS)),
            "coarse_minimum": float(np.min(COARSE_THRESHOLDS)),
            "coarse_maximum": float(np.max(COARSE_THRESHOLDS)),
            "low_threshold_grid": {
                "minimum": LOWER_THRESHOLD_MIN,
                "maximum": LOWER_THRESHOLD_MAX,
                "points": LOWER_THRESHOLD_POINTS,
                "spacing": "logarithmic"
            },
            "standard_threshold_grid": {
                "minimum": 0.001,
                "maximum": 0.90,
                "step": 0.01
            },
            "fine_search_method": (
                "logarithmic around low-threshold optimum"
                if best_result["threshold"] <= 0.00100001
                else "linear around coarse optimum"
            ),
            "low_threshold_fine_minimum": LOW_THRESHOLD_FINE_MIN,
            "low_threshold_fine_maximum": LOW_THRESHOLD_FINE_MAX,
            "low_threshold_fine_points": LOW_THRESHOLD_FINE_POINTS,
            "standard_fine_step": FINE_STEP,
            "standard_fine_range": FINE_RANGE
        }
    }

    json_path = OUTPUT_DIR / "best_threshold.json"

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
# 10. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("U-KAN + TSA VALIDATION THRESHOLD OPTIMIZATION")
    print("=" * 65)

    print("Device:", DEVICE)

    model, checkpoint = load_model()

    loader = create_validation_loader()

    probabilities, masks = collect_predictions(
        model,
        loader
    )

    results, best_result = run_threshold_search(
        probabilities,
        masks
    )

    csv_path, json_path = save_results(
        results,
        best_result,
        checkpoint,
        len(loader.dataset)
    )

    print("\n" + "=" * 65)
    print("BEST VALIDATION THRESHOLD")
    print("=" * 65)

    print("Selected threshold:",
          f"{best_result['threshold']:.3f}")

    print("Macro Dice:",
          f"{best_result['macro']['dice']:.6f}")

    print("Macro IoU:",
          f"{best_result['macro']['iou']:.6f}")

    print("Macro Precision:",
          f"{best_result['macro']['precision']:.6f}")

    print("Macro Recall:",
          f"{best_result['macro']['recall']:.6f}")

    print("\nSaved files:")
    print(csv_path)
    print(json_path)

    print("\nThreshold optimization completed.")


if __name__ == "__main__":
    main()
