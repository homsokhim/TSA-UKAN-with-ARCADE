
import sys
from pathlib import Path

import torch

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import from your actual folder: model (singular)
from model.strip_attention import StripAttention


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    channels = 64

    model = StripAttention(
        channels=channels
    ).to(device)

    x = torch.randn(
        1, channels, 32, 32,
        device=device,
        requires_grad=True
    )

    print("Input shape:", tuple(x.shape))

    output = model(x)

    print("Output shape:", tuple(output.shape))

    assert output.shape == x.shape

    print(
        "Initial horizontal lambda:",
        model.lambda_horizontal.item()
    )

    print(
        "Initial vertical lambda:",
        model.lambda_vertical.item()
    )

    loss = output.mean()
    loss.backward()

    print("Backward pass: PASSED")
    print("Input gradient exists:", x.grad is not None)

    print("\nSTRIP ATTENTION TEST PASSED")


if __name__ == "__main__":
    main()
