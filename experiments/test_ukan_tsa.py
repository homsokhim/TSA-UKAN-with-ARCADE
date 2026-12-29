
import torch
import sys
import os

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

# Original U-KAN directory containing archs.py
UKAN_DIR = os.path.join(
    PROJECT_ROOT,
    "third_party",
    "U-KAN",
    "Seg_UKAN"
)

# Add paths before importing UKAN
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, UKAN_DIR)

from archs import UKAN
from train_ukan_tsa import create_optimizer
from kan import KANLinear

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model = UKAN(
        input_channels=1,
        num_classes=1,
        embed_dims=[128, 160, 256],
        no_kan=False,
        use_strip_attention=False,
        use_tsa=True
    ).to(device)

    model.train()

    # =====================================
    # Optimizer verification
    # =====================================

    optimizer = create_optimizer(model)

    # Get TSA KAN parameters
    tsa_kan_ids = {
        id(p)
        for module in model.tsa.modules()
        if isinstance(module, KANLinear)
        for p in module.parameters()
        if p.requires_grad
    }

    # Get parameters in each optimizer group
    other_group_ids = {
        id(p) for p in optimizer.param_groups[0]["params"]
    }

    kan_group_ids = {
        id(p) for p in optimizer.param_groups[1]["params"]
    }

    # Verify TSA KAN parameters are in the KAN group
    assert tsa_kan_ids.issubset(kan_group_ids), \
        "TSA KAN parameters are not all in the KAN optimizer group!"

    assert tsa_kan_ids.isdisjoint(other_group_ids), \
        "TSA KAN parameters incorrectly placed in ordinary group!"

    # Verify learning rates
    assert optimizer.param_groups[0]["lr"] == 1e-4
    assert optimizer.param_groups[1]["lr"] == 1e-2

    print("\nOptimizer verification PASSED!")
    print("Ordinary learning rate:", optimizer.param_groups[0]["lr"])
    print("KAN learning rate:", optimizer.param_groups[1]["lr"])
    print("TSA KAN parameter tensors:", len(tsa_kan_ids))
    print(
        "TSA KAN parameter count:",
        sum(p.numel() for m in model.tsa.modules()
            if isinstance(m, KANLinear)
            for p in m.parameters()
            if p.requires_grad)
    )

    # Test input
    x = torch.randn(
        1, 1, 512, 512,
        device=device
    )

    # Forward
    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    assert output.shape == x.shape, (
        "Input and output shapes do not match!"
    )

    # Test backward
    target = torch.randint(
        0, 2,
        output.shape,
        device=device
    ).float()

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        output,
        target
    )

    loss.backward()

    print("Test loss:", loss.item())
    print("Backward pass: PASSED")

    tsa = model.tsa

    print(
        "TSA parameters:",
        sum(p.numel() for p in tsa.parameters())
    )

    print(
        "Total model parameters:",
        sum(p.numel() for p in model.parameters())
    )

    if torch.cuda.is_available():
        print(
            "Peak GPU memory:",
            round(
                torch.cuda.max_memory_allocated() / 1024**3,
                3
            ),
            "GB"
        )

    print("\nTSA compatibility test PASSED!")


if __name__ == "__main__":
    main()
