"""
Experiment F qualitative evaluation for TSA-UKAN / ARCADE stenosis segmentation.

Run this file from your project root:
    python evaluate_F_qualitative.py

Expected project structure (folder names can be adjusted in EXPERIMENT_DIRS):
    archs.py
    kan.py
    model/
        strip_attention.py
        tubular_strip_attention_ablation.py
    datasets/processed/stenosis_binary_segmentation/
        test/images/
        test/binary_masks/
    results/
        ... experiment folders containing training_config.json and
            checkpoints/best_model.pth

This script evaluates Experiment F only. It does NOT train or modify model weights.
"""

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. EDIT THESE PATHS IF YOUR PROJECT FOLDER IS DIFFERENT
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
# If this script is stored in <project_root>/experiments/, use its parent
# as the project root. If stored directly in the project root, use this folder.
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "experiments" else SCRIPT_DIR

DATASET_ROOT = (
    PROJECT_ROOT / "datasets" / "processed" / "stenosis_binary_segmentation"
)

RESULTS_ROOT = PROJECT_ROOT / "results"

OUTPUT_DIR = RESULTS_ROOT / "experiment_F_qualitative_comparison"

# The script searches recursively inside each folder for:
#   training_config.json
#   checkpoints/best_model.pth
#
# Update these names only if your experiment folders use different names.
EXPERIMENT_DIRS = {
    "A": RESULTS_ROOT / "tsa_component_ablation" / "A_Vanilla_UKAN",
    "B": RESULTS_ROOT / "tsa_component_ablation" / "B_NoPinch_MLP",
    "C": RESULTS_ROOT / "tsa_component_ablation" / "C_Pinch_MLP",
    "D": RESULTS_ROOT / "tsa_component_ablation" / "D_NoPinch_KAN",
    "E": RESULTS_ROOT / "tsa_component_ablation" / "E_Full_TSA",
    # F is commonly stored in a separate experiment folder.
    "F": RESULTS_ROOT / "experiment_F_full_tsa_baft" / "F_Full_TSA_BA_FT",
}

SEED = 42
F_MU = 2                 # Use F seed 42, mu=2 for a fair comparison.
BATCH_SIZE = 1           # Keep at 1 to match the original evaluation setup.
NUM_WORKERS = 0
BOUNDARY_TOLERANCE = 2   # Pixels, for Boundary Dice.
THRESHOLD_OVERRIDE = None  # None = use threshold from each training_config.json.


# ============================================================
# 2. IMPORT THE MODEL
# ============================================================

# Your exact architecture path:
# third_party/U-KAN/Seg_UKAN/archs.py
UKAN_DIR = PROJECT_ROOT / "third_party" / "U-KAN" / "Seg_UKAN"

# Find the folder containing model/strip_attention.py
strip_files = list(PROJECT_ROOT.rglob("strip_attention.py"))

if not strip_files:
    raise FileNotFoundError(
        "Cannot find strip_attention.py anywhere inside the project."
    )

model_folder = strip_files[0].parent
model_parent = model_folder.parent

# Add import paths
sys.path.insert(0, str(model_parent))
sys.path.insert(0, str(UKAN_DIR))

print("U-KAN directory:", UKAN_DIR)
print("Model directory:", model_folder)

try:
    from archs import UKAN
except Exception as exc:
    raise ImportError(
        f"UKAN import failed: {type(exc).__name__}: {exc}"
    ) from exc

if not (UKAN_DIR / "archs.py").is_file():
    raise FileNotFoundError(
        "Cannot find archs.py at the path below:\\n"
        f"  {UKAN_DIR / 'archs.py'}\\n"
        "Check that PROJECT_ROOT is your main project folder."
    )

# Add this folder first so archs.py and its local imports are found together.
sys.path.insert(0, str(UKAN_DIR))

try:
    from archs import UKAN
except Exception as exc:
    raise ImportError(
        "The file archs.py was found, but importing UKAN failed.\\n"
        f"U-KAN folder: {UKAN_DIR}\\n"
        "Make sure the files required by archs.py (such as kan.py, utils.py, "
        "and model/) are also present in this Seg_UKAN folder.\\n"
        f"Original error: {type(exc).__name__}: {exc}"
    ) from exc


# ============================================================
# 3. TEST DATASET (same preprocessing as your uploaded loader)
# ============================================================

class ARCADETestDataset(Dataset):
    def __init__(self, dataset_root, image_size=512):
        self.dataset_root = Path(dataset_root)
        self.image_dir = self.dataset_root / "test" / "images"
        self.mask_dir = self.dataset_root / "test" / "binary_masks"
        self.image_size = int(image_size)

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Test image folder not found: {self.image_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Test mask folder not found: {self.mask_dir}")

        extensions = {".png", ".jpg", ".jpeg", ".bmp"}
        image_paths = sorted(
            p for p in self.image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )

        self.samples = []
        missing = []
        for image_path in image_paths:
            mask_path = self.mask_dir / (image_path.stem + ".png")
            if mask_path.exists():
                self.samples.append((image_path, mask_path))
            else:
                missing.append(image_path.name)

        if missing:
            raise FileNotFoundError(
                f"{len(missing)} test masks missing. Examples: {missing[:5]}"
            )
        if not self.samples:
            raise RuntimeError(f"No matched test images/masks in {self.image_dir}")

        print(f"Test images found: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise RuntimeError(f"Cannot read image: {image_path}")
        if mask is None:
            raise RuntimeError(f"Cannot read mask: {mask_path}")
        if image.shape != mask.shape:
            raise ValueError(
                f"Image/mask size mismatch for {image_path.name}: "
                f"{image.shape} vs {mask.shape}"
            )

        if image.shape != (self.image_size, self.image_size):
            image = cv2.resize(
                image, (self.image_size, self.image_size),
                interpolation=cv2.INTER_LINEAR
            )
            mask = cv2.resize(
                mask, (self.image_size, self.image_size),
                interpolation=cv2.INTER_NEAREST
            )

        image = image.astype(np.float32) / 255.0
        mask = (mask > 0).astype(np.uint8)

        image = torch.from_numpy(image[None, ...].copy()).float()
        mask = torch.from_numpy(mask[None, ...].copy()).float()

        return image, mask, image_path.name


# ============================================================
# 4. FIND CONFIG AND CHECKPOINT
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_experiment_files(exp_id, exp_dir):
    if not exp_dir.exists():
        raise FileNotFoundError(
            f"Experiment {exp_id} folder not found:\n{exp_dir}\n"
            "Edit EXPERIMENT_DIRS at the top of this script."
        )

    configs = list(exp_dir.rglob("training_config.json"))
    checkpoints = list(exp_dir.rglob("best_model.pth"))

    candidates = []
    for config_path in configs:
        try:
            cfg = load_json(config_path)
        except Exception:
            continue

        if str(cfg.get("experiment_id", "")).upper() != exp_id:
            continue
        if int(cfg.get("seed", -1)) != SEED:
            continue

        # For F, choose the requested mu folder/config when available.
        if exp_id == "F":
            mu_value = cfg.get("mu", cfg.get("baft_mu"))
            path_text = str(config_path).lower().replace(" ", "")
            if mu_value is not None and float(mu_value) != float(F_MU):
                continue
            if mu_value is None and f"mu_{F_MU}" not in path_text and f"mu{F_MU}" not in path_text:
                continue

        candidates.append((config_path, cfg))

    if len(candidates) == 0:
        raise FileNotFoundError(
            f"Could not find training_config.json for experiment {exp_id}, "
            f"seed={SEED}" + (f", mu={F_MU}" if exp_id == "F" else "") +
            f" under:\n{exp_dir}"
        )

    if len(candidates) > 1:
        # Prefer the most deeply nested config (usually seed_42/mu_2).
        candidates.sort(key=lambda item: len(item[0].parts), reverse=True)

    config_path, config = candidates[0]
    matching_checkpoints = [
        p for p in checkpoints
        if config_path.parent in p.parents
    ]

    if not matching_checkpoints:
        raise FileNotFoundError(
            f"Found config but no best_model.pth below {config_path.parent}"
        )

    matching_checkpoints.sort(key=lambda p: len(p.parts), reverse=True)
    checkpoint_path = matching_checkpoints[0]

    return config, config_path, checkpoint_path


# ============================================================
# 5. BUILD MODEL AND LOAD CHECKPOINT
# ============================================================

def build_model(config, device):
    embed_dims = config.get("embed_dims", [128, 160, 256])

    model = UKAN(
        num_classes=int(config.get("num_classes", 1)),
        input_channels=int(config.get("input_channels", 1)),
        deep_supervision=bool(config.get("deep_supervision", False)),
        img_size=int(config.get("image_size", 512)),
        in_chans=int(config.get("input_channels", 1)),
        embed_dims=embed_dims,
        no_kan=bool(config.get("no_kan", False)),
        use_strip_attention=bool(config.get("use_strip_attention", False)),
        use_tsa=bool(config.get("use_tsa", False)),
        tsa_use_pinch_gradient=bool(
            config.get("use_pinch_gradient", config.get("tsa_use_pinch_gradient", True))
        ),
        tsa_gate_type=str(config.get("gate_type", config.get("tsa_gate_type", "kan"))),
        drop_rate=float(config.get("drop_rate", 0.0)),
        drop_path_rate=float(config.get("drop_path_rate", 0.0)),
        depths=config.get("depths", [1, 1, 1]),
    )

    return model.to(device)


def load_checkpoint(model, checkpoint_path, device):
    # weights_only=False supports checkpoints saved with optimizer/training metadata.
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        state_dict = (
            checkpoint.get("model_state_dict")
            or checkpoint.get("state_dict")
            or checkpoint.get("model")
        )
        if state_dict is None:
            # It may itself be a raw state_dict.
            if all(isinstance(k, str) for k in checkpoint.keys()):
                state_dict = checkpoint
            else:
                raise KeyError(
                    f"Could not identify model weights in {checkpoint_path}. "
                    f"Checkpoint keys: {list(checkpoint.keys())[:20]}"
                )
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)}")

    # Handle DataParallel checkpoints if present.
    if state_dict and all(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


# ============================================================
# 6. METRICS
# ============================================================

def dice_iou_precision_recall(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)

    tp = np.logical_and(pred, target).sum(dtype=np.float64)
    fp = np.logical_and(pred, np.logical_not(target)).sum(dtype=np.float64)
    fn = np.logical_and(np.logical_not(pred), target).sum(dtype=np.float64)

    dice_den = (2.0 * tp + fp + fn)
    union = tp + fp + fn

    # If both masks are empty, overlap is perfect.
    dice = 1.0 if dice_den == 0 else (2.0 * tp / dice_den)
    iou = 1.0 if union == 0 else (tp / union)

    # Use zero_division=0 convention for precision/recall.
    precision = 0.0 if (tp + fp) == 0 else (tp / (tp + fp))
    recall = 0.0 if (tp + fn) == 0 else (tp / (tp + fn))

    return float(dice), float(iou), float(precision), float(recall)


def get_boundary(mask):
    mask = mask.astype(bool)
    eroded = ndimage.binary_erosion(mask)
    return np.logical_xor(mask, eroded)


def boundary_dice(pred, target, tolerance=2):
    pred_b = get_boundary(pred)
    target_b = get_boundary(target)

    n_pred = int(pred_b.sum())
    n_target = int(target_b.sum())

    if n_pred == 0 and n_target == 0:
        return 1.0
    if n_pred == 0 or n_target == 0:
        return 0.0

    structure = ndimage.generate_binary_structure(2, 1)
    if tolerance > 1:
        structure = ndimage.iterate_structure(structure, tolerance)

    pred_dilated = ndimage.binary_dilation(pred_b, structure=structure)
    target_dilated = ndimage.binary_dilation(target_b, structure=structure)

    matched_pred = np.logical_and(pred_b, target_dilated).sum()
    matched_target = np.logical_and(target_b, pred_dilated).sum()

    return float((matched_pred + matched_target) / (n_pred + n_target))


def hd95(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)

    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        # Explicit finite penalty for one-empty-mask cases.
        return float(math.sqrt(pred.shape[0] ** 2 + pred.shape[1] ** 2))

    pred_b = get_boundary(pred)
    target_b = get_boundary(target)

    dt_target = ndimage.distance_transform_edt(~target_b)
    dt_pred = ndimage.distance_transform_edt(~pred_b)

    distances = np.concatenate([
        dt_target[pred_b],
        dt_pred[target_b]
    ])
    return float(np.percentile(distances, 95))


# ============================================================
# 7. EVALUATE ONE EXPERIMENT
# ============================================================

def evaluate_one(exp_id, exp_dir, dataset, device):
    config, config_path, checkpoint_path = find_experiment_files(exp_id, exp_dir)

    threshold = (
        float(THRESHOLD_OVERRIDE)
        if THRESHOLD_OVERRIDE is not None
        else float(config.get("threshold", 0.5))
    )

    print("\n" + "=" * 70)
    print(f"Experiment {exp_id}")
    print(f"Config:     {config_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Threshold:  {threshold:.3f}")
    print("=" * 70)

    model = build_model(config, device)
    model = load_checkpoint(model, checkpoint_path, device)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    rows = []
    examples = []
    prediction_dir = OUTPUT_DIR / "predicted_masks"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for idx, (images, masks, names) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            logits = model(images)

            # UKAN returns one-channel segmentation logits.
            if isinstance(logits, (tuple, list)):
                logits = logits[-1]
            if logits.ndim != 4 or logits.shape[1] != 1:
                raise ValueError(
                    f"{exp_id}: expected logits [B,1,H,W], got {tuple(logits.shape)}"
                )

            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= threshold).cpu().numpy()[:, 0]
            targets = masks.numpy()[:, 0]

            for j in range(len(names)):
                pred = predictions[j].astype(bool)
                target = targets[j].astype(bool)

                dice, iou, precision, recall = dice_iou_precision_recall(
                    pred, target
                )
                b_dice = boundary_dice(
                    pred, target, tolerance=BOUNDARY_TOLERANCE
                )
                h95 = hd95(pred, target)

                # Save the binary prediction for later inspection.
                pred_u8 = (pred.astype(np.uint8) * 255)
                cv2.imwrite(str(prediction_dir / str(names[j])), pred_u8)

                # Keep arrays for a compact qualitative figure.
                examples.append({
                    "image_name": names[j],
                    "image": images[j, 0].detach().cpu().numpy(),
                    "target": target.astype(np.uint8),
                    "prediction": pred.astype(np.uint8),
                    "ground_truth_pixels": int(target.sum()),
                    "dice": dice,
                })

                rows.append({
                    "experiment": exp_id,
                    "image": names[j],
                    "threshold": threshold,
                    "dice": dice,
                    "iou": iou,
                    "precision": precision,
                    "recall": recall,
                    "boundary_dice": b_dice,
                    "hd95_pixels": h95,
                    "predicted_pixels": int(pred.sum()),
                    "ground_truth_pixels": int(target.sum()),
                })

            if idx % 25 == 0 or idx == len(loader):
                print(f"{exp_id}: processed {idx}/{len(loader)} batches")

    model_summary = {
        "experiment": exp_id,
        "experiment_name": config.get("experiment_name", exp_id),
        "seed": config.get("seed", SEED),
        "threshold": threshold,
        "num_test_images": len(rows),
        "dice": float(np.mean([r["dice"] for r in rows])),
        "iou": float(np.mean([r["iou"] for r in rows])),
        "precision": float(np.mean([r["precision"] for r in rows])),
        "recall": float(np.mean([r["recall"] for r in rows])),
        "boundary_dice": float(np.mean([r["boundary_dice"] for r in rows])),
        "hd95_pixels": float(np.mean([r["hd95_pixels"] for r in rows])),
        "checkpoint": str(checkpoint_path),
        "config": str(config_path),
    }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"{exp_id} | Dice={model_summary['dice']:.4f} "
        f"IoU={model_summary['iou']:.4f} "
        f"Precision={model_summary['precision']:.4f} "
        f"Recall={model_summary['recall']:.4f} "
        f"BoundaryDice={model_summary['boundary_dice']:.4f} "
        f"HD95={model_summary['hd95_pixels']:.2f}px"
    )

    return rows, model_summary, examples



# ============================================================
# 8. QUALITATIVE COMPARISON FIGURE
# ============================================================

def make_green_annotation_overlay(image, mask, color=(0.0, 1.0, 0.45), linewidth=1.8):
    """
    Draw the ground-truth lesion boundary in green on the original angiogram.
    The mask is the binary ground-truth mask used for evaluation.
    """
    image_rgb = np.repeat(image[..., None], 3, axis=2)
    boundary = get_boundary(mask.astype(bool))

    # Slightly thicken the contour so it remains visible in the final figure.
    structure = ndimage.generate_binary_structure(2, 1)
    boundary = ndimage.binary_dilation(boundary, structure=structure, iterations=1)

    overlay = image_rgb.copy()
    overlay[boundary] = np.asarray(color, dtype=np.float32)
    return overlay


def save_qualitative_figure(examples, output_dir):
    """
    Save a 3-row x 4-column qualitative comparison:
      1) Original angiography
      2) Ground-truth mask
      3) TSA-UKAN + BA-FT prediction
      4) TSA-UKAN + BA-FT prediction contour overlaid on the original angiography

    Three cases are selected near the 10th, 50th, and 90th percentiles
    of non-empty ground-truth lesion area. Selection is not based on
    prediction performance.
    """
    if not examples:
        print("No examples available; comparison figure was not created.")
        return

    nonempty = [x for x in examples if x["ground_truth_pixels"] > 0]
    if len(nonempty) < 3:
        raise RuntimeError(
            f"At least 3 non-empty test masks are required; found {len(nonempty)}."
        )

    nonempty.sort(key=lambda x: x["ground_truth_pixels"])
    quantiles = [0.10, 0.50, 0.90]

    # Select distinct examples even if quantiles map to the same index.
    chosen = []
    used_names = set()
    for q in quantiles:
        target_idx = int(round(q * (len(nonempty) - 1)))
        candidate_indices = sorted(
            range(len(nonempty)),
            key=lambda i: abs(i - target_idx)
        )
        for idx in candidate_indices:
            item = nonempty[idx]
            if item["image_name"] not in used_names:
                chosen.append(item)
                used_names.add(item["image_name"])
                break

    if len(chosen) != 3:
        raise RuntimeError("Could not select three distinct qualitative examples.")

    # Wide 3 x 4 layout with consistent panel sizes and clean publication styling.
    fig, axes = plt.subplots(
        nrows=3,
        ncols=4,
        figsize=(16, 10.2),
        constrained_layout=False
    )
    column_titles = [
        "Original angiography",
        "Ground truth",
        "TSA-UKAN + BA-FT",
        "Prediction overlay"
    ]

    for col_idx, title in enumerate(column_titles):
        axes[0, col_idx].set_title(
            title,
            fontsize=13,
            fontweight="semibold",
            pad=10
        )

    for row_idx, item in enumerate(chosen):
        image = item["image"]
        target = item["target"].astype(np.uint8)
        prediction = item["prediction"].astype(np.uint8)

        axes[row_idx, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 1].imshow(target, cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 2].imshow(prediction, cmap="gray", vmin=0, vmax=1)

        # Overlay the model's predicted lesion contour (not the ground truth).
        overlay = make_green_annotation_overlay(image, prediction)
        axes[row_idx, 3].imshow(overlay, vmin=0, vmax=1)

        for col_idx in range(4):
            axes[row_idx, col_idx].set_axis_off()
            axes[row_idx, col_idx].set_aspect("equal")

        # Keep case identification and Dice score outside the image panels.
        axes[row_idx, 0].text(
            -0.035, 0.5,
            f"Case {row_idx + 1}\\nDice={item['dice']:.3f}",
            transform=axes[row_idx, 0].transAxes,
            ha="right",
            va="center",
            fontsize=10,
            fontweight="medium",
            clip_on=False
        )

    fig.suptitle(
        "Qualitative Results on ARCADE Task 2 Test Set",
        fontsize=17,
        fontweight="semibold",
        y=0.975
    )

    # White background, tight spacing, and high-resolution export.
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(
        left=0.075,
        right=0.995,
        top=0.91,
        bottom=0.025,
        wspace=0.055,
        hspace=0.075
    )

    figure_path = output_dir / "TSA_UKAN_BAFT_qualitative_comparison_3x4.png"
    fig.savefig(
        figure_path,
        dpi=400,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)
    print(f"Qualitative figure: {figure_path}")


# ============================================================
# 8. MAIN
# ============================================================

def main():
    if not PROJECT_ROOT.exists():
        raise FileNotFoundError(f"Project root not found: {PROJECT_ROOT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Use 512x512 test preprocessing, matching the uploaded dataset loader.
    dataset = ARCADETestDataset(DATASET_ROOT, image_size=512)

    all_rows = []
    summaries = []

    for exp_id in ["F"]:
        try:
            exp_rows, summary, examples = evaluate_one(
                exp_id, EXPERIMENT_DIRS[exp_id], dataset, device
            )
            all_rows.extend(exp_rows)
            summaries.append(summary)
            save_qualitative_figure(examples, OUTPUT_DIR)
        except Exception as exc:
            print(f"\n[FAILED] Experiment {exp_id}: {exc}")
            print("The script will continue with the next experiment.")
            summaries.append({
                "experiment": exp_id,
                "status": "FAILED",
                "error": str(exc),
            })

    # Save per-image predictions' metrics.
    per_image_path = OUTPUT_DIR / "fresh_per_image_metrics_A_to_F.csv"
    if all_rows:
        with open(per_image_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    # Save experiment-level macro averages.
    summary_path = OUTPUT_DIR / "fresh_summary_A_to_F.csv"
    if summaries:
        fieldnames = sorted({key for row in summaries for key in row.keys()})
        with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summaries)

    print("\n" + "=" * 70)
    print("EVALUATION FINISHED")
    print(f"Per-image CSV: {per_image_path}")
    print(f"Summary CSV:   {summary_path}")
    print("=" * 70)
    print(
        "\nNote: HD95 is reported in pixels. Boundary Dice uses a "
        f"{BOUNDARY_TOLERANCE}-pixel tolerance. Precision uses zero_division=0."
    )


if __name__ == "__main__":
    main()
