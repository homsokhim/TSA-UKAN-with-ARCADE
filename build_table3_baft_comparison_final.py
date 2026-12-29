#!/usr/bin/env python3
"""
Build Table 3 (Standard Focal-Tversky (E) vs BA-FT (F))
directly from the experiment summary CSV.

Default input:
results/final_test_evaluation_A_to_F/test_results_summary_A_to_F.csv

No metric values are hard-coded. All values are read from the CSV.
"""

from pathlib import Path
import argparse
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "results"
    / "final_test_evaluation_A_to_F"
    / "test_results_summary_A_to_F.csv"
)

EXPERIMENTS = [
    ("E_Full_TSA", "Standard Focal-Tversky (E)"),
    ("F_Full_TSA_BA_FT", "BA-FT (F)"),
]

METRICS = [
    ("Macro_Dice", "Dice", 4, True),              # higher is better
    ("Macro_IoU", "IoU", 4, True),
    ("Macro_Precision", "Precision", 4, True),
    ("Macro_Recall", "Recall", 4, True),
    ("Macro_Boundary_Dice", "Boundary Dice", 4, True),
    ("Macro_HD95_px", "HD95 (pixels)", 2, False), # lower is better
]


def main():
    parser = argparse.ArgumentParser(
        description="Generate Table 3 from the real E/F experiment results."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to test_results_summary_A_to_F.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "paper_table3",
        help="Folder where the table files will be saved.",
    )
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Source CSV not found:\n{input_path}\n\n"
            "Check that the file exists at the expected path, or use --input."
        )

    data = pd.read_csv(input_path)

    required_columns = {
        "Model", "Num_Images", "Threshold",
        *[item[0] for item in METRICS],
    }
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(
            "Source CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    selected = {}
    for model_id, display_name in EXPERIMENTS:
        matches = data.loc[data["Model"].astype(str) == model_id]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one row for '{model_id}', found {len(matches)}."
            )

        row = matches.iloc[0]
        if int(row["Num_Images"]) != 300:
            raise ValueError(
                f"{model_id}: expected 300 test images, found {row['Num_Images']}."
            )
        if abs(float(row["Threshold"]) - 0.50) > 1e-9:
            raise ValueError(
                f"{model_id}: expected recorded threshold 0.50, "
                f"found {row['Threshold']}."
            )
        selected[display_name] = row

    # Metrics are rows; experiments are columns.
    rows = []
    best_by_metric = {}
    for source_col, metric_name, decimals, higher_is_better in METRICS:
        vals = {
            label: float(row[source_col])
            for label, row in selected.items()
        }
        best_value = (
            max(vals.values()) if higher_is_better else min(vals.values())
        )
        best_labels = {
            label for label, value in vals.items()
            if abs(value - best_value) < 1e-12
        }
        best_by_metric[metric_name] = best_labels

        row_out = {"Metric": metric_name}
        for label, value in vals.items():
            row_out[label] = round(value, decimals)
        rows.append(row_out)

    table = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "table3_baft_comparison.csv"
    xlsx_path = output_dir / "table3_baft_comparison.xlsx"
    latex_path = output_dir / "table3_baft_comparison_latex.txt"

    table.to_csv(csv_path, index=False)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        table.to_excel(writer, index=False, sheet_name="Table 3")
        ws = writer.sheets["Table 3"]
        ws.freeze_panes = "B2"
        ws.column_dimensions["A"].width = 22
        ws.column_dimensions["B"].width = 30
        ws.column_dimensions["C"].width = 20
        for r_idx, (_, row) in enumerate(table.iterrows(), start=2):
            metric = row["Metric"]
            decimals = 2 if metric == "HD95 (pixels)" else 4
            for c_idx, label in enumerate(selected.keys(), start=2):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.number_format = "0." + ("0" * decimals)
                if label in best_by_metric[metric]:
                    cell.font = cell.font.copy(bold=True)

    latex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Comparison of Standard Focal-Tversky and BA-FT on the ARCADE test set.}",
        r"\label{tab:baft_comparison}",
        r"\begin{tabular}{lcc}",
        r"\hline",
        r"Metric & Standard Focal-Tversky (E) & BA-FT (F) \\",
        r"\hline",
    ]

    for _, row in table.iterrows():
        metric = row["Metric"]
        decimals = 2 if metric == "HD95 (pixels)" else 4
        cells = [metric]
        for label in selected.keys():
            value = float(row[label])
            formatted = f"{value:.{decimals}f}"
            if label in best_by_metric[metric]:
                formatted = r"\textbf{" + formatted + "}"
            cells.append(formatted)
        latex_lines.append(" & ".join(cells) + r" \\")
    latex_lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ])
    latex_path.write_text("\n".join(latex_lines) + "\n", encoding="utf-8")

    print("\nGenerated Table 3 from source values:")
    print(table.to_string(index=False))
    print(f"\nSource CSV: {input_path}")
    print(f"Output folder: {output_dir}")
    print(f" - {csv_path.name}")
    print(f" - {xlsx_path.name}")
    print(f" - {latex_path.name}")
    print("\nBold indicates the best value in each metric column.")
    print(
        "\nIMPORTANT: The CSV identifies Experiment E as 'E_Full_TSA'. "
        "Confirm from its training configuration that its loss is "
        "Standard Focal-Tversky before retaining that exact paper label."
    )


if __name__ == "__main__":
    main()
