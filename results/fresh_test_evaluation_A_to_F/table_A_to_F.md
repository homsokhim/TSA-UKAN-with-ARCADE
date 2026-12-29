# A-F Test-Set Comparison

Source: `fresh_summary_A_to_F.csv`

| Model | N | Seed | Threshold | Dice | IoU | Precision | Recall | Boundary Dice | HD95 (px) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A - Vanilla U-KAN | 300 | 42 | 0.50 | 0.3619 | 0.2541 | **0.4714** | 0.3722 | 0.2530 | 141.1498 | OK |
| B - No Pinch + MLP | — | — | — | — | — | — | — | — | — | FAILED |
| C - Pinch + MLP | 300 | 42 | 0.50 | 0.3555 | 0.2447 | 0.4653 | 0.3628 | 0.2385 | **122.5898** | OK |
| D - No Pinch + KAN | — | — | — | — | — | — | — | — | — | FAILED |
| E - Full TSA | 300 | 42 | 0.50 | **0.4180** | **0.2978** | 0.4583 | **0.4977** | 0.2941 | 127.3679 | OK |
| F - Full TSA + BA-FT | 300 | 42 | 0.50 | 0.4109 | 0.2920 | 0.4509 | 0.4715 | **0.3172** | 142.1717 | OK |

Notes:
- Dice, IoU, Precision, Recall, and Boundary Dice: higher is better.
- HD95: lower is better; measured in pixels.
- Bold indicates the best value among models with available results.
- `—` means the result is unavailable; failed experiments must not be interpreted as zero.

Completed experiments: 4/6. Complete missing experiments before presenting this as a full A-F ablation.