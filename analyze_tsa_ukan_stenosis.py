"""
Post-training test analysis for TSA-UKAN + BA-FT on ARCADE stenosis masks.

Analyses:
1) Small / medium / large ground-truth stenosis components:
   - Size cutoffs are the 33rd and 67th percentiles of GT connected-component
     areas (in pixels), calculated over the complete TEST split.
   - Per-lesion Dice, IoU, precision, recall, and detection rate.
   - Per-lesion metrics are measured in a bounding box padded by ROI_PADDING.
2) Missed regions vs incorrect predictions:
   - Pixel-level TP / FP / FN / TN, precision, recall, FP and FN rates.
   - GT connected components with zero overlap and below detection threshold.
   - Predicted connected components with zero overlap with any GT component.

IMPORTANT:
- The test split is evaluated once. This script does NOT tune the threshold.
- Default threshold is 0.50, matching the Experiment F training script.
- A GT lesion is counted as detected when >=10% of its pixels overlap prediction.
  This is an operational analysis threshold, not a clinical definition.
- 8-connectivity is used for connected components.
- Per-lesion Dice/IoU/precision/recall use a padded local ROI. Because ROIs
  can overlap, these are macro lesion-level measurements, not independent
  whole-image segmentation scores.

Place this script in your project root (or a subfolder). The project root must
contain:
  third_party/U-KAN/Seg_UKAN/
  data/ukan_arcade_dataset.py
  datasets/processed/stenosis_binary_segmentation/test/

Default checkpoint:
  results/experiment_F_full_tsa_baft/F_Full_TSA_BA_FT/
  seed_123/mu_2/checkpoints/best_model.pth

Run:
  python analyze_tsa_ukan_stenosis.py

Optional:
  python analyze_tsa_ukan_stenosis.py --checkpoint "path/to/best_model.pth"
  python analyze_tsa_ukan_stenosis.py --threshold 0.50 --detection-coverage 0.10
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from scipy import ndimage
except ImportError as exc:
    raise ImportError(
        "SciPy is required for connected-component analysis. "
        "Install it with: pip install scipy"
    ) from exc


# ---------------------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------------------

def find_project_root(explicit_root=None):
    if explicit_root is not None:
        root = Path(explicit_root).expanduser().resolve()
        if not (root / "third_party" / "U-KAN" / "Seg_UKAN").is_dir():
            raise FileNotFoundError(
                f"U-KAN source not found under --project-root: {root}"
            )
        if not (root / "data" / "ukan_arcade_dataset.py").is_file():
            raise FileNotFoundError(
                f"Dataset loader not found under --project-root: {root}"
            )
        return root

    starts = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    visited = set()
    for start in starts:
        for candidate in [start, *start.parents]:
            if candidate in visited:
                continue
            visited.add(candidate)
            if (
                (candidate / "third_party" / "U-KAN" / "Seg_UKAN").is_dir()
                and (candidate / "data" / "ukan_arcade_dataset.py").is_file()
            ):
                return candidate

    raise FileNotFoundError(
        "Could not find the project root. Put this script in your project "
        "root, or pass --project-root. Expected folders: "
        "third_party/U-KAN/Seg_UKAN and data/ukan_arcade_dataset.py."
    )


# ---------------------------------------------------------------------
# 2. METRIC / COMPONENT HELPERS
# ---------------------------------------------------------------------

EPS = 1e-7
CONNECTIVITY_8 = np.ones((3, 3), dtype=np.uint8)


def safe_divide(a, b):
    return float(a / b) if b else float("nan")


def binary_metrics(pred, gt):
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, np.logical_not(gt)).sum())
    fn = int(np.logical_and(np.logical_not(pred), gt).sum())
    tn = int(np.logical_and(np.logical_not(pred), np.logical_not(gt)).sum())

    dice = safe_divide(2 * tp, 2 * tp + fp + fn)
    iou = safe_divide(tp, tp + fp + fn)
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)
    accuracy = safe_divide(tp + tn, tp + tn + fp + fn)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "fn_rate_of_gt": safe_divide(fn, tp + fn),
        "fp_rate_of_predicted_positive": safe_divide(fp, tp + fp),
    }


def connected_components(mask):
    """Return 8-connected component labels and component property records."""
    labels, count = ndimage.label(
        np.asarray(mask, dtype=bool),
        structure=CONNECTIVITY_8,
    )
    components = []
    for component_id in range(1, count + 1):
        ys, xs = np.where(labels == component_id)
        if len(xs) == 0:
            continue
        components.append({
            "component_id": int(component_id),
            "area": int(len(xs)),
            "y_min": int(ys.min()),
            "y_max": int(ys.max()),
            "x_min": int(xs.min()),
            "x_max": int(xs.max()),
        })
    return labels, components


def lesion_roi_metrics(pred, gt_component, component_info, padding):
    """Metrics for one GT lesion inside its padded local bounding box."""
    h, w = gt_component.shape
    y0 = max(0, component_info["y_min"] - padding)
    y1 = min(h, component_info["y_max"] + 1 + padding)
    x0 = max(0, component_info["x_min"] - padding)
    x1 = min(w, component_info["x_max"] + 1 + padding)

    pred_roi = pred[y0:y1, x0:x1]
    gt_roi = gt_component[y0:y1, x0:x1]
    return binary_metrics(pred_roi, gt_roi), (y0, y1, x0, x1)


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


# ---------------------------------------------------------------------
# 3. MODEL
# ---------------------------------------------------------------------

def build_model(project_root, image_size, embed_dims):
    ukan_source = project_root / "third_party" / "U-KAN" / "Seg_UKAN"
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    if str(ukan_source) not in sys.path:
        sys.path.insert(0, str(ukan_source))

    from archs import UKAN

    model = UKAN(
        num_classes=1,
        input_channels=1,
        deep_supervision=False,
        img_size=image_size,
        in_chans=1,
        embed_dims=embed_dims,
        no_kan=False,
        use_strip_attention=False,
        use_tsa=True,
        tsa_use_pinch_gradient=True,
        tsa_gate_type="kan",
    )
    return model


def load_checkpoint_model(project_root, checkpoint_path, device, image_size,
                          embed_dims, expected_seed, expected_mu):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    # Checkpoints are produced by the user's own training script.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    required = ["model_state_dict", "epoch", "best_val_dice", "seed",
                "edge_coefficient_mu", "image_size", "embed_dims"]
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise RuntimeError(
            "Checkpoint is missing expected Experiment F metadata: "
            + ", ".join(missing)
        )

    if int(checkpoint["seed"]) != expected_seed:
        raise RuntimeError(
            f"Checkpoint seed is {checkpoint['seed']}, but expected "
            f"{expected_seed}. Check --checkpoint / --seed."
        )

    actual_mu = float(checkpoint["edge_coefficient_mu"])
    if not np.isclose(actual_mu, expected_mu, atol=1e-8):
        raise RuntimeError(
            f"Checkpoint mu is {actual_mu}, but expected {expected_mu}. "
            "Check --checkpoint / --mu."
        )

    if int(checkpoint["image_size"]) != image_size:
        raise RuntimeError(
            f"Checkpoint image_size={checkpoint['image_size']}, "
            f"but script image_size={image_size}."
        )

    actual_dims = list(checkpoint["embed_dims"])
    if actual_dims != list(embed_dims):
        raise RuntimeError(
            f"Checkpoint embed_dims={actual_dims}, expected {embed_dims}."
        )

    model = build_model(project_root, image_size, embed_dims).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Checkpoint seed: {checkpoint['seed']}")
    print(f"BA-FT mu: {actual_mu:g}")
    print(f"Best epoch: {checkpoint['epoch']}")
    print(f"Best validation Dice: {float(checkpoint['best_val_dice']):.6f}")
    print(f"Threshold stored in checkpoint: {checkpoint.get('threshold')}")

    return model, checkpoint


# ---------------------------------------------------------------------
# 4. TEST INFERENCE
# ---------------------------------------------------------------------

@torch.inference_mode()
def run_test_inference(model, dataset, device, threshold, batch_size,
                       num_workers):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    results = []
    sample_index = 0

    for batch_index, (images, masks) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise RuntimeError(
                f"Expected model output [B,1,H,W], got {tuple(logits.shape)}"
            )

        probabilities = torch.sigmoid(logits)
        predictions = probabilities >= threshold
        targets = masks >= 0.5

        for item in range(images.shape[0]):
            image_path, mask_path = dataset.samples[sample_index]
            pred_np = predictions[item, 0].detach().cpu().numpy().astype(bool)
            gt_np = targets[item, 0].detach().cpu().numpy().astype(bool)
            image_np = (
                images[item, 0].detach().cpu().numpy() * 255.0
            ).clip(0, 255).astype(np.uint8)

            if pred_np.shape != gt_np.shape:
                raise RuntimeError(
                    f"Prediction/GT shape mismatch for {image_path.name}: "
                    f"{pred_np.shape} vs {gt_np.shape}"
                )

            results.append({
                "image_name": image_path.name,
                "mask_name": mask_path.name,
                "prediction": pred_np,
                "ground_truth": gt_np,
                "image": image_np,
            })
            sample_index += 1

        if batch_index % 25 == 0 or batch_index == len(loader):
            print(f"Inference: {sample_index}/{len(dataset)} test images")

    if sample_index != len(dataset):
        raise RuntimeError(
            f"Inference processed {sample_index} images, "
            f"but dataset has {len(dataset)}."
        )
    return results


# ---------------------------------------------------------------------
# 5. ANALYSIS A: LESION SIZE GROUPS
# ---------------------------------------------------------------------

def analyze_lesion_sizes(image_results, detection_coverage, roi_padding):
    lesion_records = []
    all_areas = []

    # First pass: identify every GT lesion and collect its area.
    for image_result in image_results:
        gt = image_result["ground_truth"]
        _, gt_components = connected_components(gt)
        all_areas.extend(comp["area"] for comp in gt_components)

    if not all_areas:
        raise RuntimeError("No ground-truth stenosis components found on test set.")

    q33, q67 = np.quantile(np.asarray(all_areas, dtype=np.float64), [1/3, 2/3])

    # Second pass with full-image component labels.
    for image_result in image_results:
        image_name = image_result["image_name"]
        gt = image_result["ground_truth"]
        pred = image_result["prediction"]
        gt_labels, gt_components = connected_components(gt)

        for comp in gt_components:
            lesion_mask = gt_labels == comp["component_id"]
            area = comp["area"]
            if area <= q33:
                size_group = "small"
            elif area <= q67:
                size_group = "medium"
            else:
                size_group = "large"

            intersection = int(np.logical_and(lesion_mask, pred).sum())
            coverage = safe_divide(intersection, area)
            detected = bool(np.isfinite(coverage) and coverage >= detection_coverage)

            lesion_metrics, roi = lesion_roi_metrics(
                pred, lesion_mask, comp, roi_padding
            )

            lesion_records.append({
                "image_name": image_name,
                "lesion_id_in_image": comp["component_id"],
                "size_group": size_group,
                "gt_area_pixels": area,
                "predicted_overlap_pixels": intersection,
                "gt_coverage_recall": coverage,
                "detected_at_coverage_threshold": int(detected),
                "completely_missed_zero_overlap": int(intersection == 0),
                "roi_y_min": roi[0],
                "roi_y_max_exclusive": roi[1],
                "roi_x_min": roi[2],
                "roi_x_max_exclusive": roi[3],
                "roi_dice": lesion_metrics["dice"],
                "roi_iou": lesion_metrics["iou"],
                "roi_precision": lesion_metrics["precision"],
                "roi_recall": lesion_metrics["recall"],
                "roi_fp_pixels": lesion_metrics["FP"],
                "roi_fn_pixels": lesion_metrics["FN"],
            })

    group_rows = []
    for group in ("small", "medium", "large"):
        rows = [r for r in lesion_records if r["size_group"] == group]
        if not rows:
            group_rows.append({
                "size_group": group,
                "number_of_lesions": 0,
                "mean_gt_area_pixels": None,
                "macro_roi_dice": None,
                "macro_roi_iou": None,
                "macro_roi_precision": None,
                "macro_roi_recall": None,
                "lesion_detection_rate": None,
                "zero_overlap_missed_lesions": 0,
            })
            continue

        def mean_metric(key):
            vals = np.asarray(
                [r[key] for r in rows if np.isfinite(r[key])],
                dtype=np.float64,
            )
            return float(vals.mean()) if len(vals) else float("nan")

        group_rows.append({
            "size_group": group,
            "number_of_lesions": len(rows),
            "mean_gt_area_pixels": float(np.mean([r["gt_area_pixels"] for r in rows])),
            "macro_roi_dice": mean_metric("roi_dice"),
            "macro_roi_iou": mean_metric("roi_iou"),
            "macro_roi_precision": mean_metric("roi_precision"),
            "macro_roi_recall": mean_metric("roi_recall"),
            "lesion_detection_rate": float(np.mean([
                r["detected_at_coverage_threshold"] for r in rows
            ])),
            "zero_overlap_missed_lesions": int(sum(
                r["completely_missed_zero_overlap"] for r in rows
            )),
        })

    size_definition = {
        "method": "Ground-truth connected-component area quantiles over all test images",
        "connectivity": "8-connected",
        "small": f"area <= {q33:.3f} pixels (33rd percentile)",
        "medium": f"{q33:.3f} < area <= {q67:.3f} pixels",
        "large": f"area > {q67:.3f} pixels (67th percentile)",
        "q33_area_pixels": float(q33),
        "q67_area_pixels": float(q67),
        "detection_criterion": (
            f"GT component detected when predicted mask overlaps at least "
            f"{detection_coverage:.1%} of its pixels."
        ),
        "roi_metric_definition": (
            f"Per-lesion Dice/IoU/precision/recall measured in the lesion "
            f"bounding box padded by {roi_padding} pixels. Macro average "
            "over lesions within each size group."
        ),
    }
    return lesion_records, group_rows, size_definition


# ---------------------------------------------------------------------
# 6. ANALYSIS B: FN / FP AND CONNECTED COMPONENTS
# ---------------------------------------------------------------------

def analyze_errors(image_results, detection_coverage):
    per_image_rows = []
    total_tp = total_fp = total_fn = total_tn = 0
    total_gt_lesions = total_zero_overlap = total_below_detection = 0
    total_pred_components = total_fp_components = 0
    image_error_records = []

    for image_result in image_results:
        image_name = image_result["image_name"]
        pred = image_result["prediction"]
        gt = image_result["ground_truth"]

        metrics = binary_metrics(pred, gt)
        total_tp += metrics["TP"]
        total_fp += metrics["FP"]
        total_fn += metrics["FN"]
        total_tn += metrics["TN"]

        gt_labels, gt_components = connected_components(gt)
        pred_labels, pred_components = connected_components(pred)

        zero_overlap = 0
        below_detection = 0
        for comp in gt_components:
            lesion_mask = gt_labels == comp["component_id"]
            overlap = int(np.logical_and(lesion_mask, pred).sum())
            coverage = safe_divide(overlap, comp["area"])
            if overlap == 0:
                zero_overlap += 1
            if not np.isfinite(coverage) or coverage < detection_coverage:
                below_detection += 1

        fp_component_count = 0
        for comp in pred_components:
            component_mask = pred_labels == comp["component_id"]
            if not np.logical_and(component_mask, gt).any():
                fp_component_count += 1

        total_gt_lesions += len(gt_components)
        total_zero_overlap += zero_overlap
        total_below_detection += below_detection
        total_pred_components += len(pred_components)
        total_fp_components += fp_component_count

        per_image_rows.append({
            "image_name": image_name,
            "gt_lesion_components": len(gt_components),
            "predicted_components": len(pred_components),
            "completely_missed_gt_lesions": zero_overlap,
            "gt_lesions_below_detection_threshold": below_detection,
            "false_positive_prediction_components": fp_component_count,
            **metrics,
        })
        image_error_records.append({
            "image_name": image_name,
            "fn_pixels": metrics["FN"],
            "fp_pixels": metrics["FP"],
            "completely_missed_gt_lesions": zero_overlap,
            "fp_components": fp_component_count,
        })

    aggregate = binary_metrics_from_counts(
        total_tp, total_fp, total_fn, total_tn
    )
    aggregate.update({
        "number_of_test_images": len(image_results),
        "total_gt_lesion_components": total_gt_lesions,
        "total_predicted_components": total_pred_components,
        "completely_missed_gt_lesions_zero_overlap": total_zero_overlap,
        "gt_lesions_below_detection_threshold": total_below_detection,
        "false_positive_prediction_components_zero_gt_overlap": total_fp_components,
        "gt_lesion_detection_threshold": detection_coverage,
        "connectivity": "8-connected",
    })

    return per_image_rows, aggregate, image_error_records


def binary_metrics_from_counts(tp, fp, fn, tn):
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "dice": safe_divide(2 * tp, 2 * tp + fp + fn),
        "iou": safe_divide(tp, tp + fp + fn),
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "specificity": safe_divide(tn, tn + fp),
        "accuracy": safe_divide(tp + tn, tp + tn + fp + fn),
        "fn_rate_of_gt": safe_divide(fn, tp + fn),
        "fp_rate_of_predicted_positive": safe_divide(fp, tp + fp),
    }


# ---------------------------------------------------------------------
# 7. QUALITATIVE ERROR OVERLAYS
# ---------------------------------------------------------------------

def save_error_overlays(image_results, image_error_records, output_dir, top_n=10):
    overlay_dir = output_dir / "error_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    by_fn = sorted(image_error_records, key=lambda x: x["fn_pixels"], reverse=True)
    by_fp = sorted(image_error_records, key=lambda x: x["fp_pixels"], reverse=True)

    selected_names = []
    for row in by_fn[:top_n] + by_fp[:top_n]:
        if row["image_name"] not in selected_names:
            selected_names.append(row["image_name"])

    result_by_name = {r["image_name"]: r for r in image_results}
    saved = []

    for name in selected_names:
        r = result_by_name[name]
        image = r["image"]
        pred = r["prediction"]
        gt = r["ground_truth"]

        # BGR overlay: GT-only/FN = blue, prediction-only/FP = red,
        # overlap = yellow, true background = grayscale.
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        fn_mask = gt & ~pred
        fp_mask = pred & ~gt
        tp_mask = gt & pred

        canvas[fn_mask] = (255, 0, 0)
        canvas[fp_mask] = (0, 0, 255)
        canvas[tp_mask] = (0, 255, 255)

        out_path = overlay_dir / f"{Path(name).stem}_errors.png"
        cv2.imwrite(str(out_path), canvas)
        saved.append(str(out_path))

    return saved


# ---------------------------------------------------------------------
# 8. MAIN
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Small/medium/large stenosis and FN/FP analysis."
    )
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--mu", type=float, default=2.0)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--embed-dims", type=int, nargs=3, default=[128, 160, 256])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--detection-coverage", type=float, default=0.10)
    parser.add_argument("--roi-padding", type=int, default=5)
    parser.add_argument("--top-overlays", type=int, default=10)
    args = parser.parse_args()

    if not 0.0 < args.threshold < 1.0:
        raise ValueError("--threshold must be between 0 and 1.")
    if not 0.0 <= args.detection_coverage <= 1.0:
        raise ValueError("--detection-coverage must be between 0 and 1.")
    if args.batch_size < 1 or args.num_workers < 0 or args.roi_padding < 0:
        raise ValueError("Invalid batch size, worker count, or ROI padding.")

    project_root = find_project_root(args.project_root)
    ukan_source = project_root / "third_party" / "U-KAN" / "Seg_UKAN"
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    if str(ukan_source) not in sys.path:
        sys.path.insert(0, str(ukan_source))

    from data.ukan_arcade_dataset import ARCADEUKANDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 76)
    print("TSA-UKAN + BA-FT: FINAL TEST ERROR ANALYSIS")
    print("=" * 76)
    print("Project root:", project_root)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Seed:", args.seed, "| mu:", args.mu, "| threshold:", args.threshold)

    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    else:
        checkpoint_path = (
            project_root / "results" / "experiment_F_full_tsa_baft"
            / "F_Full_TSA_BA_FT" / f"seed_{args.seed}"
            / f"mu_{args.mu:g}" / "checkpoints" / "best_model.pth"
        )

    model, checkpoint = load_checkpoint_model(
        project_root=project_root,
        checkpoint_path=checkpoint_path,
        device=device,
        image_size=args.image_size,
        embed_dims=list(args.embed_dims),
        expected_seed=args.seed,
        expected_mu=args.mu,
    )

    dataset = ARCADEUKANDataset(
        split="test",
        image_size=args.image_size,
    )
    if len(dataset) == 0:
        raise RuntimeError("Test dataset is empty.")

    print("Test images:", len(dataset))
    print("Threshold is frozen; no test-set threshold tuning will be performed.")

    image_results = run_test_inference(
        model=model,
        dataset=dataset,
        device=device,
        threshold=args.threshold,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Keep outputs beside this checkpoint, under test_analysis.
    output_dir = checkpoint_path.parent.parent / "test_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    lesion_rows, size_group_rows, size_definition = analyze_lesion_sizes(
        image_results=image_results,
        detection_coverage=args.detection_coverage,
        roi_padding=args.roi_padding,
    )

    per_image_rows, error_summary, image_error_records = analyze_errors(
        image_results=image_results,
        detection_coverage=args.detection_coverage,
    )

    overlay_paths = save_error_overlays(
        image_results=image_results,
        image_error_records=image_error_records,
        output_dir=output_dir,
        top_n=args.top_overlays,
    )

    write_csv(output_dir / "lesion_size_per_lesion.csv", lesion_rows)
    write_csv(output_dir / "lesion_size_group_summary.csv", size_group_rows)
    write_csv(output_dir / "fn_fp_per_image.csv", per_image_rows)

    summary = {
        "experiment": "F_Full_TSA_BA_FT",
        "model": "U-KAN + Full TSA (Pinch-Gradient + KAN gate)",
        "loss": "Boundary-Aware Focal-Tversky",
        "seed": int(checkpoint["seed"]),
        "mu": float(checkpoint["edge_coefficient_mu"]),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_validation_dice": float(checkpoint["best_val_dice"]),
        "test_threshold": float(args.threshold),
        "threshold_tuned_on_test": False,
        "number_of_test_images": len(image_results),
        "lesion_size_definition": size_definition,
        "lesion_size_group_results": size_group_rows,
        "false_negative_vs_false_positive_analysis": error_summary,
        "error_overlay_files": overlay_paths,
        "interpretation_notes": [
            "Small/medium/large are image-based GT component-area groups, not clinical stenosis severity categories.",
            "Lesion size cutoffs are derived from the test-set GT area distribution for descriptive stratification; they are not used to train or select the model.",
            "A lesion is operationally detected when at least the configured fraction of its GT pixels overlap the prediction.",
            "Completely missed lesions have zero predicted overlap with their GT component.",
            "False-positive predicted components have zero overlap with any GT foreground pixel.",
            "Pixel-level FP/FN counts and lesion-level component counts are different quantities.",
            "Per-lesion ROI metrics are macro-averaged and should not be confused with whole-image macro Dice.",
        ],
    }

    summary_path = output_dir / "test_error_analysis_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, indent=2, allow_nan=False)

    print("\n" + "=" * 76)
    print("LESION SIZE GROUP RESULTS")
    print("=" * 76)
    for row in size_group_rows:
        print(
            f"{row['size_group']:>6} | n={row['number_of_lesions']:>5} | "
            f"Dice={row['macro_roi_dice']} | "
            f"Recall={row['macro_roi_recall']} | "
            f"Detection={row['lesion_detection_rate']}"
        )

    print("\n" + "=" * 76)
    print("MISSED VS INCORRECT PREDICTIONS")
    print("=" * 76)
    for key, value in error_summary.items():
        print(f"{key}: {value}")

    print("\nSaved outputs to:", output_dir)
    print("Summary:", summary_path)
    print("Done. Test set was evaluated once and threshold was not tuned.")


if __name__ == "__main__":
    main()
