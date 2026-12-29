"""
Experiment 5B final test evaluation
Model: U-KAN + TSA (k=3)
Loss: Standard Focal-Tversky
Dataset: ARCADE Stenosis

IMPORTANT:
- Test split only; no threshold search is performed here.
- The validation threshold previously reported was 0.001, at the
  lower boundary of the earlier search. This is provisional.
- Re-run validation threshold optimization with a lower search bound
  before using the test set. Then update FROZEN_THRESHOLD below.
"""

import sys
import json
import csv
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader

try:
    from scipy.ndimage import binary_erosion, distance_transform_edt
except ImportError as exc:
    raise ImportError(
        "SciPy is required for HD95. Install it with: pip install scipy"
    ) from exc


# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

UKAN_SOURCE = PROJECT_ROOT / "third_party" / "U-KAN" / "Seg_UKAN"
if not UKAN_SOURCE.exists():
    raise FileNotFoundError(f"U-KAN source directory not found: {UKAN_SOURCE}")
if str(UKAN_SOURCE) not in sys.path:
    sys.path.insert(0, str(UKAN_SOURCE))

from archs import UKAN
from data.ukan_arcade_dataset import ARCADEUKANDataset


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

IMAGE_SIZE = 512
INPUT_CHANNELS = 1
NUM_CLASSES = 1
EMBED_DIMS = [128, 160, 256]
NO_KAN = False
DEEP_SUPERVISION = False

BATCH_SIZE = 1
NUM_WORKERS = 0

# PROVISIONAL: previous validation search selected its lower boundary.
# Re-run validation threshold optimization with a lower bound first,
# then replace this value with the newly selected validation threshold.
FROZEN_THRESHOLD = 0.50

EXPECTED_BEST_EPOCH = 27

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EXPERIMENT_ROOT = PROJECT_ROOT / "results" / "ukan_tsa_k3_focal_tversky"
CHECKPOINT_PATH = EXPERIMENT_ROOT / "checkpoints" / "best_model.pth"
OUTPUT_DIR = EXPERIMENT_ROOT / "test_evaluation_threshold_050"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. MODEL AND CHECKPOINT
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
        use_tsa=True,
    )
    return model.to(DEVICE)


def load_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    expected_experiment = "UKAN_TSA_K3_FOCAL_TVERSKY"
    actual_experiment = checkpoint.get("experiment_name")
    if actual_experiment != expected_experiment:
        raise RuntimeError(
            "Wrong checkpoint. Expected experiment_name "
            f"{expected_experiment!r}, got {actual_experiment!r}"
        )

    expected_metadata = {
        "tsa_kernel_size": 3,
        "use_tsa": True,
        "use_strip_attention": False,
    }
    for key, expected in expected_metadata.items():
        actual = checkpoint.get(key)
        if actual != expected:
            raise RuntimeError(
                f"Checkpoint metadata mismatch for {key}: "
                f"expected {expected!r}, got {actual!r}"
            )

    checkpoint_epoch = int(checkpoint.get("epoch", -1))
    if checkpoint_epoch != EXPECTED_BEST_EPOCH:
        raise RuntimeError(
            f"Expected best checkpoint epoch {EXPECTED_BEST_EPOCH}, "
            f"but checkpoint reports epoch {checkpoint_epoch}."
        )

    model = build_model()

    state_dict = checkpoint["model_state_dict"]
    state_dict = {
        key.replace("tsa.kan_gate.", "tsa.gate."): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("Checkpoint loaded:", CHECKPOINT_PATH)
    print("Experiment:", actual_experiment)
    print("Loss:", checkpoint.get("loss_name", "Not recorded in checkpoint"))
    print("Best epoch:", checkpoint_epoch)
    print("Best validation Dice:", checkpoint.get("best_val_dice"))
    print("Frozen threshold:", FROZEN_THRESHOLD)

    return model, checkpoint


# ============================================================
# 4. TEST DATA
# ============================================================

def create_test_loader():
    dataset = ARCADEUKANDataset(
        split="test",
        image_size=IMAGE_SIZE,
    )
    if len(dataset) == 0:
        raise RuntimeError("Test dataset is empty.")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=False,
    )
    print("Test images:", len(dataset))
    return loader


# ============================================================
# 5. METRICS
# ============================================================

def safe_ratio(numerator, denominator):
    if denominator == 0:
        return float("nan")
    return float(numerator / denominator)


def calculate_hd95(prediction, target):
    """Symmetric HD95 between 2D mask boundaries, measured in pixels."""
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)

    if not prediction.any() or not target.any():
        return float("nan")

    structure = np.ones((3, 3), dtype=bool)
    pred_boundary = prediction & ~binary_erosion(
        prediction, structure=structure, border_value=0
    )
    target_boundary = target & ~binary_erosion(
        target, structure=structure, border_value=0
    )

    if not pred_boundary.any() or not target_boundary.any():
        return float("nan")

    dist_to_target = distance_transform_edt(~target_boundary)
    dist_to_pred = distance_transform_edt(~pred_boundary)

    distances = np.concatenate([
        dist_to_target[pred_boundary],
        dist_to_pred[target_boundary],
    ])
    return float(np.percentile(distances, 95))


def calculate_boundary_dice(prediction, target):
    structure = np.ones((3, 3), dtype=bool)
    pred_boundary = prediction & ~binary_erosion(
        prediction, structure=structure, border_value=0
    )
    target_boundary = target & ~binary_erosion(
        target, structure=structure, border_value=0
    )

    denominator = int(pred_boundary.sum() + target_boundary.sum())
    if denominator == 0:
        return 1.0

    intersection = int(np.logical_and(pred_boundary, target_boundary).sum())
    return float(2.0 * intersection / denominator)


def calculate_image_metrics(prediction, target):
    tp = int(np.logical_and(prediction, target).sum())
    fp = int(np.logical_and(prediction, ~target).sum())
    fn = int(np.logical_and(~prediction, target).sum())
    tn = int(np.logical_and(~prediction, ~target).sum())

    return {
        "dice": safe_ratio(2 * tp, 2 * tp + fp + fn),
        "iou": safe_ratio(tp, tp + fp + fn),
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "specificity": safe_ratio(tn, tn + fp),
        "accuracy": safe_ratio(tp + tn, tp + tn + fp + fn),
        "hd95_pixels": calculate_hd95(prediction, target),
        "boundary_dice": calculate_boundary_dice(prediction, target),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "prediction_empty": not bool(prediction.any()),
        "target_empty": not bool(target.any()),
    }


# ============================================================
# 6. TEST EVALUATION — NO THRESHOLD OPTIMIZATION
# ============================================================

@torch.no_grad()
def evaluate_test(model, loader):
    per_image_results = []
    totals = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}

    print("\nEvaluating TEST split with frozen threshold...")
    for batch_index, (images, masks) in enumerate(loader):
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        logits = model(images)
        if isinstance(logits, (tuple, list)):
            raise RuntimeError("Expected one output tensor, received multiple outputs.")
        if logits.shape != masks.shape:
            raise RuntimeError(
                f"Output/mask shape mismatch: {tuple(logits.shape)} "
                f"vs {tuple(masks.shape)}"
            )

        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= FROZEN_THRESHOLD).cpu().numpy().astype(bool)
        targets = (masks >= 0.5).cpu().numpy().astype(bool)

        for item_index in range(images.shape[0]):
            pred = predictions[item_index, 0]
            target = targets[item_index, 0]
            metrics = calculate_image_metrics(pred, target)
            metrics["image_index"] = batch_index * BATCH_SIZE + item_index + 1
            per_image_results.append(metrics)

            for key in totals:
                totals[key] += metrics[key]

        if (batch_index + 1) % 25 == 0 or (batch_index + 1) == len(loader):
            print(f"Processed {batch_index + 1}/{len(loader)} test batches")

    return per_image_results, totals


# ============================================================
# 7. SUMMARY
# ============================================================

def finite_mean(values):
    valid = [float(v) for v in values if np.isfinite(v)]
    return float(np.mean(valid)) if valid else float("nan")


def summarize_results(per_image, totals):
    names = [
        "dice", "iou", "precision", "recall", "specificity",
        "accuracy", "hd95_pixels", "boundary_dice",
    ]
    macro = {
        name: finite_mean([row[name] for row in per_image])
        for name in names
    }

    tp, fp, fn, tn = totals["TP"], totals["FP"], totals["FN"], totals["TN"]
    global_metrics = {
        "dice": safe_ratio(2 * tp, 2 * tp + fp + fn),
        "iou": safe_ratio(tp, tp + fp + fn),
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "specificity": safe_ratio(tn, tn + fp),
        "accuracy": safe_ratio(tp + tn, tp + tn + fp + fn),
    }

    both_fp_fn = sum(r["FP"] > 0 and r["FN"] > 0 for r in per_image)
    fp_only = sum(r["FP"] > 0 and r["FN"] == 0 for r in per_image)
    fn_only = sum(r["FN"] > 0 and r["FP"] == 0 for r in per_image)
    neither = sum(r["FP"] == 0 and r["FN"] == 0 for r in per_image)

    return {
        "macro_metrics": macro,
        "global_metrics": global_metrics,
        "pixel_counts": totals,
        "pixel_error_shares": {
            "FP_share_of_FP_plus_FN": safe_ratio(fp, fp + fn),
            "FN_share_of_FP_plus_FN": safe_ratio(fn, fp + fn),
        },
        "image_failure_categories": {
            "both_FP_and_FN": both_fp_fn,
            "FP_only": fp_only,
            "FN_only": fn_only,
            "neither_FP_nor_FN": neither,
        },
        "hd95_valid_image_count": sum(
            np.isfinite(r["hd95_pixels"]) for r in per_image
        ),
        "prediction_empty_image_count": sum(
            r["prediction_empty"] for r in per_image
        ),
        "ground_truth_empty_image_count": sum(
            r["target_empty"] for r in per_image
        ),
    }


# ============================================================
# 8. JSON-SAFE CONVERSION AND SAVING
# ============================================================

def make_json_serializable(value):
    if isinstance(value, dict):
        return {str(k): make_json_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def save_results(per_image, summary, checkpoint):
    csv_path = OUTPUT_DIR / "test_per_image_metrics.csv"
    json_path = OUTPUT_DIR / "test_summary.json"

    fields = [
        "image_index", "dice", "iou", "precision", "recall",
        "specificity", "accuracy", "hd95_pixels", "boundary_dice",
        "TP", "FP", "FN", "TN", "prediction_empty", "target_empty",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_image)

    result = {
        "experiment": "UKAN_TSA_K3_FOCAL_TVERSKY",
        "model": "U-KAN + TSA (k=3)",
        "loss": checkpoint.get("loss_name", "Standard Focal-Tversky Loss"),
        "dataset": "ARCADE Stenosis",
        "split": "test",
        "number_of_images": len(per_image),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_validation_dice": float(checkpoint["best_val_dice"]),
        "frozen_threshold": FROZEN_THRESHOLD,
        "threshold_selection": (
            "Selected on validation set; no threshold tuning on test. "
            "Previous validation search selected 0.001 at its lower bound; "
            "replace FROZEN_THRESHOLD after extending validation search."
        ),
        "test_metrics": summary,
        "hd95_definition": (
            "Symmetric 95th percentile Hausdorff distance between 8-connected "
            "2D binary mask boundaries, in pixels. Empty-mask cases are "
            "excluded from the macro HD95 mean and counted separately."
        ),
        "boundary_dice_definition": (
            "Binary 3x3 morphological boundary Dice, averaged per image."
        ),
        "test_data_used_for_threshold_selection": False,
    }

    result = make_json_serializable(result)
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, allow_nan=True)

    return csv_path, json_path


# ============================================================
# 9. MAIN
# ============================================================

def main():
    print("=" * 72)
    print("EXPERIMENT 5B: FINAL TEST EVALUATION")
    print("U-KAN + TSA (k=3) + Standard Focal-Tversky")
    print("=" * 72)
    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Frozen threshold:", FROZEN_THRESHOLD)
    if FROZEN_THRESHOLD <= 0.001:
        print(
            "\nWARNING: threshold is still at the previous search's lower "
            "boundary (0.001). Extend validation threshold optimization "
            "before treating this as the final experiment result.\n"
        )

    model, checkpoint = load_model()
    loader = create_test_loader()
    per_image, totals = evaluate_test(model, loader)
    summary = summarize_results(per_image, totals)
    csv_path, json_path = save_results(per_image, summary, checkpoint)

    print("\n" + "=" * 72)
    print("EXPERIMENT 5B TEST RESULTS")
    print("=" * 72)
    print("Images:", len(per_image))
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Frozen threshold:", FROZEN_THRESHOLD)

    print("\nMACRO METRICS")
    for key, value in summary["macro_metrics"].items():
        print(f"{key}: {value:.6f}" if np.isfinite(value) else f"{key}: NaN")

    print("\nGLOBAL METRICS")
    for key, value in summary["global_metrics"].items():
        print(f"{key}: {value:.6f}" if np.isfinite(value) else f"{key}: NaN")

    print("\nPIXEL COUNTS")
    for key, value in totals.items():
        print(f"{key}: {value:,}")

    print("\nIMAGE FAILURE CATEGORIES")
    for key, value in summary["image_failure_categories"].items():
        print(f"{key}: {value}")

    print("\nHD95 valid images:", summary["hd95_valid_image_count"])
    print("Empty prediction images:", summary["prediction_empty_image_count"])
    print("Empty ground-truth images:", summary["ground_truth_empty_image_count"])
    print("\nSaved:")
    print(csv_path)
    print(json_path)
    print("=" * 72)


if __name__ == "__main__":
    main()
