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
        "SciPy is required for HD95. Install it in this environment with: "
        "pip install scipy"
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
from kan import KANLinear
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
THRESHOLD = 0.50
EXPECTED_BEST_EPOCH = 14

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EXPERIMENT_ROOT = (
    PROJECT_ROOT / "results" / "experiment_F_full_tsa_baft" / "F_Full_TSA_BA_FT" / "seed_123" / "mu_2"
)
CHECKPOINT_PATH = (
    EXPERIMENT_ROOT / "checkpoints" / "best_model.pth"
)
OUTPUT_DIR = EXPERIMENT_ROOT / "test_evaluation_threshold_050"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPS = 1e-7


# ============================================================
# 3. BUILD AND LOAD MODEL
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

    model = build_model()
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    # Verify the known checkpoint epoch. The uploaded training summary
    # identifies this run as Experiment F, Seed 123, mu=2.0, best epoch 14.
    # Metadata field names/values can differ between training-script versions,
    # so print available metadata rather than assuming an older naming scheme.
    print("Checkpoint metadata keys:", sorted(checkpoint.keys()))
    for key in ("experiment_name", "loss_name", "seed", "edge_coefficient_mu",
                "tsa_kernel_size", "use_tsa", "use_strip_attention"):
        if key in checkpoint:
            print(f"Checkpoint {key}: {checkpoint[key]}")

    if int(checkpoint.get("epoch", -1)) != EXPECTED_BEST_EPOCH:
        raise RuntimeError(
            f"Expected best checkpoint epoch {EXPECTED_BEST_EPOCH}, "
            f"but checkpoint epoch is {checkpoint.get('epoch')}."
        )

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    print("Checkpoint loaded:", CHECKPOINT_PATH)
    print("Experiment:", checkpoint.get("experiment", "F_Full_TSA_BA_FT"))
    print("Loss:", checkpoint.get("loss", "Boundary-Aware Focal-Tversky (BA-FT)"))
    print("Seed:", checkpoint.get("seed", "not stored"))
    print("Edge coefficient mu:", checkpoint.get("edge_coefficient_mu", "not stored"))
    print("Best epoch:", checkpoint["epoch"])
    print("Best validation Dice at training threshold 0.50:",
          checkpoint.get("best_val_dice", "not stored"))
    print("Frozen evaluation threshold:", THRESHOLD)

    return model, checkpoint


# ============================================================
# 4. TEST DATA
# ============================================================

def create_test_loader():
    dataset = ARCADEUKANDataset(
        split="test",
        image_size=IMAGE_SIZE,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=False,
    )

    if len(dataset) == 0:
        raise RuntimeError("Test dataset is empty.")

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
    """
    Symmetric HD95 in pixels, using 8-connected 2D object boundaries.
    Returns NaN if either mask is empty; empty-mask cases are counted
    separately in the final summary.
    """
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

    distance_to_target = distance_transform_edt(~target_boundary)
    distance_to_prediction = distance_transform_edt(~pred_boundary)

    pred_to_target = distance_to_target[pred_boundary]
    target_to_pred = distance_to_prediction[target_boundary]

    all_distances = np.concatenate([pred_to_target, target_to_pred])
    return float(np.percentile(all_distances, 95))


def calculate_boundary_dice(prediction, target):
    """Binary morphological boundary Dice using a 3x3 neighborhood."""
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
    return float((2.0 * intersection) / denominator)


def calculate_image_metrics(prediction, target):
    tp = int(np.logical_and(prediction, target).sum())
    fp = int(np.logical_and(prediction, ~target).sum())
    fn = int(np.logical_and(~prediction, target).sum())
    tn = int(np.logical_and(~prediction, ~target).sum())

    dice = safe_ratio(2 * tp, 2 * tp + fp + fn)
    iou = safe_ratio(tp, tp + fp + fn)
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    specificity = safe_ratio(tn, tn + fp)
    accuracy = safe_ratio(tp + tn, tp + tn + fp + fn)

    hd95 = calculate_hd95(prediction, target)
    boundary_dice = calculate_boundary_dice(prediction, target)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "hd95_pixels": hd95,
        "boundary_dice": boundary_dice,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "prediction_empty": not bool(prediction.any()),
        "target_empty": not bool(target.any()),
    }


# ============================================================
# 6. TEST EVALUATION (NO THRESHOLD SEARCH)
# ============================================================

@torch.no_grad()
def evaluate_test(model, loader):
    per_image_results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    print("\nEvaluating TEST split with frozen threshold...")

    for index, (images, masks) in enumerate(loader):
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        logits = model(images)
        if isinstance(logits, (tuple, list)):
            raise RuntimeError("Expected one output tensor, got multiple outputs.")

        if logits.shape != masks.shape:
            raise RuntimeError(
                f"Output/mask shape mismatch: {tuple(logits.shape)} "
                f"vs {tuple(masks.shape)}"
            )

        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= THRESHOLD).cpu().numpy().astype(bool)
        targets = (masks >= 0.5).cpu().numpy().astype(bool)

        for batch_index in range(images.shape[0]):
            pred = predictions[batch_index, 0]
            target = targets[batch_index, 0]

            metrics = calculate_image_metrics(pred, target)
            image_number = index * BATCH_SIZE + batch_index + 1
            metrics["image_index"] = image_number

            per_image_results.append(metrics)

            total_tp += metrics["TP"]
            total_fp += metrics["FP"]
            total_fn += metrics["FN"]
            total_tn += metrics["TN"]

        if (index + 1) % 25 == 0 or (index + 1) == len(loader):
            print(f"Processed {index + 1}/{len(loader)} test batches")

    return per_image_results, {
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "TN": total_tn,
    }


# ============================================================
# 7. SUMMARIZE RESULTS
# ============================================================

def finite_mean(values):
    values = [float(v) for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def summarize_results(per_image, counts):
    metric_names = [
        "dice", "iou", "precision", "recall",
        "specificity", "accuracy", "hd95_pixels", "boundary_dice",
    ]

    macro = {
        name: finite_mean([row[name] for row in per_image])
        for name in metric_names
    }

    tp, fp, fn, tn = (
        counts["TP"], counts["FP"], counts["FN"], counts["TN"]
    )

    global_metrics = {
        "dice": safe_ratio(2 * tp, 2 * tp + fp + fn),
        "iou": safe_ratio(tp, tp + fp + fn),
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "specificity": safe_ratio(tn, tn + fp),
        "accuracy": safe_ratio(tp + tn, tp + tn + fp + fn),
    }

    fp_share = safe_ratio(fp, fp + fn)
    fn_share = safe_ratio(fn, fp + fn)

    both_fp_fn = sum(
        row["FP"] > 0 and row["FN"] > 0 for row in per_image
    )
    fp_only = sum(
        row["FP"] > 0 and row["FN"] == 0 for row in per_image
    )
    fn_only = sum(
        row["FN"] > 0 and row["FP"] == 0 for row in per_image
    )
    neither = sum(
        row["FP"] == 0 and row["FN"] == 0 for row in per_image
    )

    empty_prediction = sum(row["prediction_empty"] for row in per_image)
    empty_target = sum(row["target_empty"] for row in per_image)
    hd95_valid = sum(np.isfinite(row["hd95_pixels"]) for row in per_image)

    return {
        "macro_metrics": macro,
        "global_metrics": global_metrics,
        "pixel_counts": counts,
        "pixel_error_shares": {
            "FP_share_of_FP_plus_FN": fp_share,
            "FN_share_of_FP_plus_FN": fn_share,
        },
        "image_failure_categories": {
            "both_FP_and_FN": both_fp_fn,
            "FP_only": fp_only,
            "FN_only": fn_only,
            "neither_FP_nor_FN": neither,
        },
        "hd95_valid_image_count": hd95_valid,
        "prediction_empty_image_count": empty_prediction,
        "ground_truth_empty_image_count": empty_target,
    }


# ============================================================
# 8. SAVE RESULTS
# ============================================================

def save_results(per_image, summary, checkpoint):
    csv_path = OUTPUT_DIR / "test_per_image_metrics.csv"
    json_path = OUTPUT_DIR / "test_summary.json"

    fieldnames = [
        "image_index", "dice", "iou", "precision", "recall",
        "specificity", "accuracy", "hd95_pixels", "boundary_dice",
        "TP", "FP", "FN", "TN", "prediction_empty", "target_empty",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_image)

    result = {
        "experiment": "UKAN_TSA_K3_BOUNDARY_AWARE_FOCAL_TVERSKY",
        "model": "U-KAN + TSA (k=3)",
        "loss": "Boundary-Aware Focal-Tversky Loss",
        "dataset": "ARCADE Stenosis",
        "split": "test",
        "number_of_images": len(per_image),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_validation_dice_at_training_threshold_0_50":
            float(checkpoint["best_val_dice"]),
        "frozen_threshold": THRESHOLD,
        "threshold_selection": "A fixed threshold of 0.50 was used as the common operating point for model comparison; no threshold tuning was performed on the test set.",
        "test_metrics": summary,
        "hd95_definition": (
            "Symmetric 95th percentile Hausdorff distance between "
            "8-connected 2D binary mask boundaries, in pixels. "
            "Images with an empty prediction or target are excluded "
            "from the macro HD95 mean and counted separately."
        ),
        "boundary_dice_definition": (
            "Binary 3x3 morphological boundary Dice, averaged per image."
        ),
        "test_data_used_for_threshold_selection": False,
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=4,
            allow_nan=True,
            default=lambda obj: obj.item() if isinstance(obj, np.generic) else str(obj)
        )

    return csv_path, json_path


# ============================================================
# 9. MAIN
# ============================================================

def main():
    print("=" * 72)
    print("EXPERIMENT F: FINAL TEST EVALUATION")
    print("U-KAN + TSA (k=3) + Boundary-Aware Focal-Tversky")
    print("=" * 72)
    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Frozen threshold:", THRESHOLD)
    print("Test data will NOT be used to tune the threshold.")

    model, checkpoint = load_model()
    test_loader = create_test_loader()

    per_image, counts = evaluate_test(model, test_loader)
    summary = summarize_results(per_image, counts)

    csv_path, json_path = save_results(
        per_image, summary, checkpoint
    )

    print("\n" + "=" * 72)
    print("EXPERIMENT 6 TEST RESULTS")
    print("=" * 72)
    print("Images:", len(per_image))
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Frozen threshold:", THRESHOLD)

    print("\nMACRO METRICS")
    for name, value in summary["macro_metrics"].items():
        print(f"{name}: {value:.6f}" if np.isfinite(value) else f"{name}: NaN")

    print("\nGLOBAL METRICS")
    for name, value in summary["global_metrics"].items():
        print(f"{name}: {value:.6f}" if np.isfinite(value) else f"{name}: NaN")

    print("\nPIXEL COUNTS")
    for name, value in counts.items():
        print(f"{name}: {value:,}")

    print("\nPIXEL ERROR SHARES")
    for name, value in summary["pixel_error_shares"].items():
        print(f"{name}: {value:.4%}" if np.isfinite(value) else f"{name}: NaN")

    print("\nIMAGE FAILURE CATEGORIES")
    for name, value in summary["image_failure_categories"].items():
        print(f"{name}: {value}")

    print("\nHD95 valid images:", summary["hd95_valid_image_count"])
    print("Empty prediction images:", summary["prediction_empty_image_count"])
    print("Empty ground-truth images:", summary["ground_truth_empty_image_count"])

    print("\nSaved:")
    print(csv_path)
    print(json_path)
    print("=" * 72)


if __name__ == "__main__":
    main()
