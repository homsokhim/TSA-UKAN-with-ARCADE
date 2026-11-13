
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

UKAN_SOURCE = (
    PROJECT_ROOT
    / "third_party"
    / "U-KAN"
    / "Seg_UKAN"
)

sys.path.insert(0, str(UKAN_SOURCE))

from archs import UKAN


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    model = UKAN(
        num_classes=1,
        input_channels=1,
        img_size=512,
        in_chans=1,
        embed_dims=[128, 160, 256],
        no_kan=False,
        use_strip_attention=True
    )

    # Same grayscale adaptation as training
    old_conv = model.encoder1.conv[0]

    model.encoder1.conv[0] = nn.Conv2d(
        in_channels=1,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=(old_conv.bias is not None),
        padding_mode=old_conv.padding_mode
    )

    model = model.to(device)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    attention_params = sum(
        p.numel()
        for p in model.strip_attention.parameters()
    )

    print("Total parameters:", f"{total_params:,}")
    print("Trainable parameters:", f"{trainable_params:,}")
    print("Attention parameters:", f"{attention_params:,}")

    model.train()

    x = torch.randn(
        1, 1, 512, 512,
        device=device
    )

    target = torch.rand(
        1, 1, 512, 512,
        device=device
    )

    # Forward
    output = model(x)

    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(output.shape))

    assert output.shape == target.shape

    # Backward
    loss = nn.BCEWithLogitsLoss()(output, target)

    loss.backward()

    print("Test loss:", loss.item())
    print("Backward pass: PASSED")

    print(
        "Horizontal lambda:",
        model.strip_attention.lambda_horizontal.item()
    )

    print(
        "Vertical lambda:",
        model.strip_attention.lambda_vertical.item()
    )

    print("\nFULL U-KAN + STRIP ATTENTION TEST PASSED")


if __name__ == "__main__":
    main()
