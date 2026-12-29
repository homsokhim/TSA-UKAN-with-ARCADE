#!/usr/bin/env python3
"""
Create publication-style A-F comparison tables from fresh_test_evaluation summary.

Input:
  results/fresh_test_evaluation_A_to_F/fresh_summary_A_to_F.csv

Outputs:
  results/fresh_test_evaluation_A_to_F/table_A_to_F.csv
  results/fresh_test_evaluation_A_to_F/table_A_to_F.md
  results/fresh_test_evaluation_A_to_F/table_A_to_F.tex

This script only formats existing evaluation results. It does not run inference,
retrain models, or recalculate metrics from predictions.
"""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "experiments" else SCRIPT_DIR

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "results"
    / "fresh_test_evaluation_A_to_F"
    / "fresh_summary_A_to_F.csv"
)

MODEL_ORDER = ["A", "B", "C", "D", "E", "F"]
MODEL_LABELS = {
    "A": "A - Vanilla U-KAN",
    "B": "B - No Pinch + MLP",
    "C": "C - Pinch + MLP",
    "D": "D - No Pinch + KAN",
    "E": "E - Full TSA",
    "F": "F - Full TSA + BA-FT",
}

METRIC_MAP = {
    "Dice": "dice",
    "IoU": "iou",
    "Precision": "precision",
    "Recall": "recall",
    "Boundary Dice": "boundary_dice",
    "HD95 (px)": "hd95_pixels",
}


def fmt(value, digits=4):
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def main():
    parser = argparse.ArgumentParser(
        description="Generate CSV, Markdown, and LaTeX comparison tables for A-F."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else input_path.parent
    )

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Cannot find summary CSV:\n{input_path}\n"
            "Use --input to provide its full path."
        )

    source = pd.read_csv(input_path)
    required = {"experiment", "status", *METRIC_MAP.values()}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(
            "The input CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    source["experiment"] = source["experiment"].astype(str).str.strip()
    rows = []

    for model_id in MODEL_ORDER:
        matches = source[source["experiment"] == model_id]
        if matches.empty:
            row = {
                "Model": MODEL_LABELS[model_id],
                "Status": "NOT FOUND",
                "N": np.nan,
                "Seed": np.nan,
                "Threshold": np.nan,
            }
            row.update({name: np.nan for name in METRIC_MAP})
            rows.append(row)
            continue

        record = matches.iloc[0]
        status = str(record.get("status", "")).strip()
        failed = status.upper() == "FAILED"

        row = {
            "Model": MODEL_LABELS[model_id],
            "Status": "FAILED" if failed else "OK",
            "N": record.get("num_test_images", np.nan),
            "Seed": record.get("seed", np.nan),
            "Threshold": record.get("threshold", np.nan),
        }

        for display_name, source_name in METRIC_MAP.items():
            row[display_name] = np.nan if failed else record.get(source_name, np.nan)

        rows.append(row)

    table = pd.DataFrame(rows)

    # Save machine-readable table.
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "table_A_to_F.csv"
    table.to_csv(csv_path, index=False, float_format="%.6f")

    # Paper-ready Markdown table. Bold the best available value for each metric.
    valid = table[table["Status"] == "OK"].copy()
    best = {}
    for metric in METRIC_MAP:
        values = pd.to_numeric(valid[metric], errors="coerce").dropna()
        if not values.empty:
            best[metric] = values.min() if metric == "HD95 (px)" else values.max()

    headers = ["Model", "N", "Seed", "Threshold", *METRIC_MAP.keys(), "Status"]
    md_lines = [
        "# A-F Test-Set Comparison",
        "",
        f"Source: `{input_path.name}`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in table.iterrows():
        values = [
            str(row["Model"]),
            "—" if pd.isna(row["N"]) else str(int(row["N"])),
            "—" if pd.isna(row["Seed"]) else str(int(row["Seed"])),
            fmt(row["Threshold"], 2),
        ]
        for metric in METRIC_MAP:
            value = row[metric]
            shown = fmt(value)
            if row["Status"] == "OK" and metric in best and not pd.isna(value):
                if np.isclose(float(value), float(best[metric])):
                    shown = f"**{shown}**"
            values.append(shown)
        values.append(str(row["Status"]))
        md_lines.append("| " + " | ".join(values) + " |")

    md_lines += [
        "",
        "Notes:",
        "- Dice, IoU, Precision, Recall, and Boundary Dice: higher is better.",
        "- HD95: lower is better; measured in pixels.",
        "- Bold indicates the best value among models with available results.",
        "- `—` means the result is unavailable; failed experiments must not be interpreted as zero.",
        "",
    ]

    successful_count = int((table["Status"] == "OK").sum())
    md_lines.append(
        f"Completed experiments: {successful_count}/6. "
        "Complete missing experiments before presenting this as a full A-F ablation."
    )

    md_path = output_dir / "table_A_to_F.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # LaTeX table for paper drafting.
    latex_headers = [
        "Model", "N", "Dice", "IoU", "Precision", "Recall",
        "Boundary Dice", "HD95 (px)"
    ]
    latex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Test-set comparison of experiments A--F.}",
        r"\label{tab:ablation_a_to_f}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\hline",
        " & ".join(latex_headers) + r" \\",
        r"\hline",
    ]

    for _, row in table.iterrows():
        model = str(row["Model"]).replace("&", r"\&")
        n = "—" if pd.isna(row["N"]) else str(int(row["N"]))
        metric_cells = []
        for metric in METRIC_MAP:
            value = row[metric]
            if pd.isna(value):
                metric_cells.append("--")
            else:
                number = f"{float(value):.4f}"
                if metric in best and np.isclose(float(value), float(best[metric])):
                    number = r"\textbf{" + number + "}"
                metric_cells.append(number)
        latex.append(" & ".join([model, n, *metric_cells]) + r" \\")
    latex += [
        r"\hline",
        r"\end{tabular}",
        r"\end{table*}",
        "",
        r"% Higher is better for Dice, IoU, Precision, Recall, and Boundary Dice.",
        r"% Lower is better for HD95. Missing values are shown as --.",
    ]

    tex_path = output_dir / "table_A_to_F.tex"
    tex_path.write_text("\n".join(latex), encoding="utf-8")

    print("\nTABLE GENERATED")
    print(table.to_string(index=False))
    print("\nSaved files:")
    print(csv_path)
    print(md_path)
    print(tex_path)
    print(
        f"\nCompleted: {successful_count}/6 experiments. "
        "B and D are currently unavailable if their status is FAILED."
    )


if __name__ == "__main__":
    main()
