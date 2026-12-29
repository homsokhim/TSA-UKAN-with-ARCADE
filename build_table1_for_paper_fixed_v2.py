"""
Build Table 1 from EXISTING test-evaluation summaries.
No model inference, GPU use, or retraining is performed.

Save this script directly in the project root (same level as results/), then run:
    python build_table1_for_paper_fixed.py

Edit INPUTS below if your filenames/folder names differ.
Requires: pandas, openpyxl
    pip install pandas openpyxl
"""

from pathlib import Path
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS = PROJECT_ROOT / "results"
OUTPUT_DIR = RESULTS / "paper_table1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Update only these paths if your actual file names differ.
INPUTS = {
    "U-Net": {
        "type": "json",
        "path": RESULTS / "unet" / "test_evaluation" / "evaluation_summary.json",
        "metric_path": ("macro_average",),
        "threshold_path": ("threshold",),
    },
    "YOLO26n-Seg": {
        "type": "json",
        "path": RESULTS / "yolo26_seg" / "yolo26_conf050_mask050_pixel_metrics_summary.json",
        "metric_path": ("macro_average_per_image",),
        "threshold_text": "confidence=0.50; mask=0.50",
    },
    "Vanilla U-KAN": {
        "type": "json",
        "path": RESULTS / "ukan" / "evaluation" / "evaluation_summary.json",
        "metric_path": ("macro_metrics",),
        "threshold_path": ("threshold",),
    },
    "U-KAN + Strip Attention": {
        "type": "json",
        "path": RESULTS / "ukan_strip_attention" / "test_evaluation" / "test_summary.json",
        "metric_path": ("macro_metrics",),
        "threshold_path": ("threshold",),
    },
    "TSA + BCE-Dice": {
        "type": "json",
        "path": RESULTS / "ukan_tsa_k3" / "test_evaluation_threshold_050" / "test_summary.json",
        "metric_path": ("macro_metrics",),
        "threshold_path": ("threshold",),
    },
    "TSA + Focal-Tversky": {
        "type": "json",
        # The uploaded summary identifies its checkpoint under this folder.
        "path": RESULTS / "ukan_tsa_k3_focal_tversky" / "test_evaluation_threshold_050" / "test_summary.json",
        "metric_path": ("test_metrics", "macro_metrics"),
        "threshold_path": ("frozen_threshold",),
    },
    "TSA + BA-FT (Proposed)": {
        "type": "per_image_csv",
        "path": RESULTS / "experiment_F_full_tsa_baft" / "F_Full_TSA_BA_FT"
                / "seed_123" / "mu_2" / "test_evaluation_threshold_050" / "test_per_image_metrics.csv",
        "threshold_text": "0.50",
        # Per-image precision is undefined when no foreground is predicted.
        # This script uses zero_division=0 (undefined precision -> 0) so
        # all 300 images contribute to the macro average.
        "precision_zero_division": 0,
    },
}

METRICS = ["dice", "iou", "precision", "recall"]
DISPLAY = {
    "dice": "Dice",
    "iou": "IoU",
    "precision": "Precision",
    "recall": "Recall",
}


def nested_get(obj, keys):
    value = obj
    for key in keys:
        if key not in value:
            raise KeyError(f"Missing key path: {'.'.join(keys)}")
        value = value[key]
    return value


def read_json_row(model_name, cfg):
    path = Path(cfg["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"{model_name}: summary not found:\n{path}\n"
            "Correct its path in INPUTS at the top of this script."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    metric_obj = nested_get(data, cfg["metric_path"])

    aliases = {
        "dice": ["dice", "macro_dice", "Dice"],
        "iou": ["iou", "macro_iou", "IoU"],
        "precision": ["precision", "macro_precision", "Precision"],
        "recall": ["recall", "macro_recall", "Recall"],
    }
    row = {"Model": model_name}
    for metric in METRICS:
        found = next((key for key in aliases[metric] if key in metric_obj), None)
        if found is None:
            raise KeyError(f"{model_name}: cannot find {metric} in {metric_obj.keys()}")
        row[DISPLAY[metric]] = float(metric_obj[found])

    if "threshold_text" in cfg:
        threshold = cfg["threshold_text"]
    elif "threshold_path" in cfg:
        threshold = str(nested_get(data, cfg["threshold_path"]))
    else:
        threshold = "not recorded"

    # Validate the actual recorded threshold, not just the display label.
    if "threshold_path" in cfg:
        actual_threshold = float(nested_get(data, cfg["threshold_path"]))
        if abs(actual_threshold - 0.50) > 1e-9:
            raise ValueError(f"{model_name}: expected threshold 0.50, found {actual_threshold}")
    elif model_name == "YOLO26n-Seg":
        conf = float(data["confidence_threshold"])
        mask = float(data["mask_threshold_applied_to_returned_masks"])
        if abs(conf - 0.50) > 1e-9 or abs(mask - 0.50) > 1e-9:
            raise ValueError(f"{model_name}: expected confidence/mask thresholds 0.50/0.50, found {conf}/{mask}")
    row["Threshold"] = threshold
    # Some JSON files use "test_images" for a folder path, not a count.
    # Prefer explicit numeric count fields.
    test_count = None
    for count_key in ("number_of_test_images", "test_image_count", "number_of_images"):
        value = data.get(count_key)
        if isinstance(value, (int, float)):
            test_count = int(value)
            break

    if test_count is None:
        value = data.get("test_images")
        test_count = int(value) if isinstance(value, (int, float)) else 0

    row["Test images"] = test_count
    row["Source"] = str(path.relative_to(PROJECT_ROOT))
    row["Notes"] = ""
    if model_name == "TSA + Focal-Tversky":
        row["Notes"] = (
            "Fixed threshold 0.50 used for the test evaluation; verify "
            "the saved summary records this same threshold."
        )
    return row


def read_baft_csv_row(model_name, cfg):
    path = Path(cfg["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"{model_name}: per-image CSV not found:\n{path}\n"
            "Correct its path in INPUTS at the top of this script."
        )
    df = pd.read_csv(path)
    required = ["dice", "iou", "precision", "recall"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    row = {"Model": model_name}
    row["Dice"] = float(df["dice"].mean())
    row["IoU"] = float(df["iou"].mean())
    # Match zero_division=0 macro convention and include all test images.
    row["Precision"] = float(
        df["precision"].fillna(cfg.get("precision_zero_division", 0)).mean()
    )
    row["Recall"] = float(df["recall"].mean())
    row["Threshold"] = cfg.get("threshold_text", "not recorded")
    row["Test images"] = int(len(df))
    row["Source"] = str(path.relative_to(PROJECT_ROOT))
    undefined_precision = int(df["precision"].isna().sum())
    row["Notes"] = (
        f"Per-image macro average; {undefined_precision} undefined precision "
        "values set to 0 (zero_division=0). Current evaluation CSV uses "
        "image_index rather than image_name."
    )
    return row


def latex_table(df):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Quantitative comparison on the 300-image ARCADE stenosis test set.}",
        r"\label{tab:overall_comparison}",
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"Model & Dice & IoU & Precision & Recall \\",
        r"\hline",
    ]
    for _, row in df.iterrows():
        name = str(row["Model"]).replace("&", r"\&")
        lines.append(
            f"{name} & {row['Dice']:.4f} & {row['IoU']:.4f} & "
            f"{row['Precision']:.4f} & {row['Recall']:.4f} " + r"\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    rows = []
    for model_name, cfg in INPUTS.items():
        if cfg["type"] == "json":
            rows.append(read_json_row(model_name, cfg))
        elif cfg["type"] == "per_image_csv":
            rows.append(read_baft_csv_row(model_name, cfg))
        else:
            raise ValueError(f"Unknown input type for {model_name}: {cfg['type']}")

    df = pd.DataFrame(rows)
    if not (df["Test images"] == 300).all():
        raise ValueError(
            "Not every result reports 300 test images. Check that all models "
            "were evaluated on the same test split before using this table."
        )

    # Main paper table.
    table = df[["Model", "Dice", "IoU", "Precision", "Recall"]].copy()
    csv_path = OUTPUT_DIR / "table1_test_results.csv"
    xlsx_path = OUTPUT_DIR / "table1_test_results.xlsx"
    tex_path = OUTPUT_DIR / "table1_latex.txt"
    audit_path = OUTPUT_DIR / "table1_evaluation_audit.csv"

    table.to_csv(csv_path, index=False, float_format="%.6f")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        table.to_excel(writer, index=False, sheet_name="Table 1")
        df[["Model", "Threshold", "Test images", "Source", "Notes"]].to_excel(
            writer, index=False, sheet_name="Evaluation audit"
        )
        ws = writer.book["Table 1"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            width = min(max(len(str(cell.value or "")) for cell in col) + 2, 34)
            ws.column_dimensions[col[0].column_letter].width = width

    tex_path.write_text(latex_table(table), encoding="utf-8")
    df[["Model", "Threshold", "Test images", "Source", "Notes"]].to_csv(
        audit_path, index=False
    )

    print("\nTABLE 1 (macro-average metrics)")
    print(table.to_string(index=False, formatters={
        "Dice": "{:.4f}".format,
        "IoU": "{:.4f}".format,
        "Precision": "{:.4f}".format,
        "Recall": "{:.4f}".format,
    }))
    print("\nSaved:")
    print(csv_path)
    print(xlsx_path)
    print(tex_path)
    print(audit_path)
    print(
        "\nImportant: this script aggregates the saved test summaries and "
        "per-image BA-FT CSV. It does not rerun inference. Check the audit "
        "sheet, especially threshold selection, before submitting the table."
    )


if __name__ == "__main__":
    main()
