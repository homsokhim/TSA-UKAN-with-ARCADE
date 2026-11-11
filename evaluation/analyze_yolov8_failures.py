
import json
import numpy as np
import pandas as pd

from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    PROJECT_ROOT
    / "results"
    / "yolov8_seg"
    / "test_evaluation"
    / "per_image_metrics.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "yolov8_seg"
    / "failure_analysis"
)


# ============================================================
# SETTINGS
# ============================================================

# Relative size groups based on GT pixel area.
# Tertiles divide annotated images into three similarly sized groups.
SIZE_GROUPS = 3


# ============================================================
# CHECK INPUT
# ============================================================

def check_input():

    if not INPUT_CSV.exists():

        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_CSV}"
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(INPUT_CSV)

    required_columns = [
        "image",
        "gt_pixels",
        "predicted_pixels",
        "TP",
        "FP",
        "FN",
        "TN",
        "dice",
        "iou"
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    if df["image"].duplicated().any():

        raise ValueError(
            "Duplicate image names found in CSV."
        )

    print("Input CSV:", INPUT_CSV)
    print("Total images:", len(df))

    return df


# ============================================================
# CLASSIFY EACH IMAGE
# ============================================================

def classify_failure(row):

    tp = int(row["TP"])
    fp = int(row["FP"])
    fn = int(row["FN"])

    gt_pixels = int(row["gt_pixels"])
    predicted_pixels = int(row["predicted_pixels"])

    # Both masks are empty
    if gt_pixels == 0 and predicted_pixels == 0:

        return "Both masks empty"

    # Ground truth exists, but model predicts nothing
    if gt_pixels > 0 and predicted_pixels == 0:

        return "No prediction (FN)"

    # Prediction exists, but ground truth is empty
    if gt_pixels == 0 and predicted_pixels > 0:

        return "Prediction on empty GT (FP)"

    # Both masks contain pixels, but do not overlap
    if tp == 0 and fp > 0 and fn > 0:

        return "Both FP and FN (no overlap)"

    # Some overlap, but also false predictions and missed pixels
    if tp > 0 and fp > 0 and fn > 0:

        return "Overlap with FP and FN"

    # Overlap and extra predictions only
    if tp > 0 and fp > 0 and fn == 0:

        return "FP only"

    # Overlap and missed pixels only
    if tp > 0 and fp == 0 and fn > 0:

        return "FN only"

    # Perfect match
    if tp > 0 and fp == 0 and fn == 0:

        return "Perfect match"

    return "Other"


# ============================================================
# FAILURE COUNT SUMMARY
# ============================================================

def analyze_failure_categories(df):

    df["failure_category"] = df.apply(
        classify_failure,
        axis=1
    )

    summary = (
        df["failure_category"]
        .value_counts()
        .rename_axis("failure_category")
        .reset_index(name="number_of_images")
    )

    summary["percentage"] = (
        summary["number_of_images"]
        / len(df)
        * 100
    )

    summary = summary.sort_values(
        "number_of_images",
        ascending=False
    )

    print("\n" + "=" * 65)
    print("FAILURE CATEGORY SUMMARY")
    print("=" * 65)

    print(summary.to_string(index=False))

    summary.to_csv(
        OUTPUT_ROOT / "failure_category_summary.csv",
        index=False
    )

    return df, summary


# ============================================================
# FP AND FN IMAGE COUNTS
# ============================================================

def analyze_fp_fn(df):

    total_images = len(df)

    fp_images = int(
        (df["FP"] > 0).sum()
    )

    fn_images = int(
        (df["FN"] > 0).sum()
    )

    both_images = int(
        (
            (df["FP"] > 0)
            & (df["FN"] > 0)
        ).sum()
    )

    no_fp_images = int(
        (df["FP"] == 0).sum()
    )

    no_fn_images = int(
        (df["FN"] == 0).sum()
    )

    results = {

        "total_images": total_images,

        "images_with_FP": fp_images,

        "images_with_FN": fn_images,

        "images_with_both_FP_and_FN": both_images,

        "images_without_FP": no_fp_images,

        "images_without_FN": no_fn_images,

        "percentage_with_FP": (
            fp_images / total_images * 100
        ),

        "percentage_with_FN": (
            fn_images / total_images * 100
        )

    }

    print("\n" + "=" * 65)
    print("FP AND FN ANALYSIS")
    print("=" * 65)

    for key, value in results.items():

        if isinstance(value, float):

            print(f"{key}: {value:.2f}%")

        else:

            print(f"{key}: {value}")

    return results


# ============================================================
# PIXEL-LEVEL FAILURE COUNTS
# ============================================================

def analyze_pixel_counts(df):

    total_tp = int(df["TP"].sum())
    total_fp = int(df["FP"].sum())
    total_fn = int(df["FN"].sum())
    total_tn = int(df["TN"].sum())

    total_positive_errors = total_fp + total_fn

    if total_positive_errors > 0:

        fp_error_percentage = (
            total_fp / total_positive_errors * 100
        )

        fn_error_percentage = (
            total_fn / total_positive_errors * 100
        )

    else:

        fp_error_percentage = 0.0
        fn_error_percentage = 0.0

    results = {

        "TP": total_tp,

        "FP": total_fp,

        "FN": total_fn,

        "TN": total_tn,

        "FP_percentage_of_positive_errors": (
            fp_error_percentage
        ),

        "FN_percentage_of_positive_errors": (
            fn_error_percentage
        )

    }

    print("\n" + "=" * 65)
    print("PIXEL-LEVEL ERROR ANALYSIS")
    print("=" * 65)

    for key, value in results.items():

        if isinstance(value, float):

            print(f"{key}: {value:.2f}%")

        else:

            print(f"{key}: {value:,}")

    return results


# ============================================================
# SMALL, MEDIUM, LARGE REGION ANALYSIS
# ============================================================

def analyze_region_sizes(df):

    # Use only images with ground-truth positive pixels.
    positive_df = df[df["gt_pixels"] > 0].copy()

    if len(positive_df) < SIZE_GROUPS:

        raise ValueError(
            "Not enough annotated images for size analysis."
        )

    # Create three groups using ground-truth area tertiles.
    positive_df["region_size"] = pd.qcut(
        positive_df["gt_pixels"].rank(
            method="first"
        ),
        q=SIZE_GROUPS,
        labels=[
            "Small",
            "Medium",
            "Large"
        ]
    )

    size_summary = (
        positive_df
        .groupby("region_size", observed=False)
        .agg(

            number_of_images=("image", "count"),

            mean_gt_pixels=("gt_pixels", "mean"),

            mean_predicted_pixels=("predicted_pixels", "mean"),

            mean_dice=("dice", "mean"),

            mean_iou=("iou", "mean"),

            mean_precision=("precision", "mean"),

            mean_recall=("recall", "mean")

        )
        .reset_index()
    )

    print("\n" + "=" * 65)
    print("REGION SIZE ANALYSIS")
    print("=" * 65)

    print(size_summary.to_string(index=False))

    size_summary.to_csv(
        OUTPUT_ROOT / "region_size_analysis.csv",
        index=False
    )

    return size_summary


# ============================================================
# SAVE WORST AND BEST IMAGES
# ============================================================

def save_extreme_images(df):

    # Sort by Dice
    sorted_df = df.sort_values(
        "dice",
        ascending=True
    )

    # Lowest Dice = worst overlap
    worst = sorted_df.head(20)

    # Highest Dice = best overlap
    best = sorted_df.tail(20).sort_values(
        "dice",
        ascending=False
    )

    worst.to_csv(
        OUTPUT_ROOT / "worst_20_images.csv",
        index=False
    )

    best.to_csv(
        OUTPUT_ROOT / "best_20_images.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("WORST 10 IMAGES")
    print("=" * 65)

    print(
        worst.head(10)[
            ["image", "dice", "iou", "TP", "FP", "FN"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("BEST 10 IMAGES")
    print("=" * 65)

    print(
        best.head(10)[
            ["image", "dice", "iou", "TP", "FP", "FN"]
        ].to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("YOLOv8-SEG QUANTITATIVE FAILURE ANALYSIS")
    print("=" * 65)

    df = check_input()

    # Classify images
    df, category_summary = analyze_failure_categories(df)

    # Image-level FP and FN
    fp_fn_results = analyze_fp_fn(df)

    # Pixel-level errors
    pixel_results = analyze_pixel_counts(df)

    # Small, medium, large regions
    size_summary = analyze_region_sizes(df)

    # Best and worst images
    save_extreme_images(df)

    # Save classified per-image CSV
    df.to_csv(
        OUTPUT_ROOT / "all_images_failure_analysis.csv",
        index=False
    )

    # Save complete summary
    final_summary = {

        "model": "YOLOv8n-Seg",

        "dataset": "ARCADE Stenosis",

        "number_of_test_images": len(df),

        "failure_categories": (
            category_summary.to_dict(
                orient="records"
            )
        ),

        "fp_fn_analysis": fp_fn_results,

        "pixel_level_analysis": pixel_results,

        "region_size_analysis": (
            size_summary.to_dict(
                orient="records"
            )
        )

    }

    summary_path = (
        OUTPUT_ROOT / "failure_analysis_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_summary,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("FAILURE ANALYSIS COMPLETED")
    print("=" * 65)

    print("Output directory:", OUTPUT_ROOT)

    print("Summary:", summary_path)


if __name__ == "__main__":

    main()
