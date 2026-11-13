
import sys
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

UKAN_SOURCE = (
    PROJECT_ROOT
    / "third_party"
    / "U-KAN"
    / "Seg_UKAN"
)

if not UKAN_SOURCE.exists():
    raise FileNotFoundError(
        f"U-KAN source not found: {UKAN_SOURCE}"
    )

sys.path.insert(0, str(UKAN_SOURCE))


# ============================================================
# 2. SETTINGS
# ============================================================

BATCH_SIZE = 2
INPUT_CHANNELS = 1
NUM_CLASSES = 1
IMAGE_SIZE = 512

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. ENVIRONMENT CHECK
# ============================================================

def check_environment():

    print("=" * 65)
    print("VANILLA U-KAN COMPATIBILITY TEST")
    print("=" * 65)

    print("Python:", sys.version)
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print("CUDA version:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    print("=" * 65)


# ============================================================
# 4. IMPORT OFFICIAL U-KAN
# ============================================================

def load_model():

    print("\nImporting official U-KAN architecture...")

    from archs import UKAN

    print("Official UKAN imported successfully.")

    print("\nCreating model...")

    model = UKAN(
        num_classes=NUM_CLASSES,
        input_channels=INPUT_CHANNELS,
        img_size=IMAGE_SIZE,
        in_chans=INPUT_CHANNELS,
        deep_supervision=False
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # Original archs.py hardcodes 3 input channels in encoder1.
    # Replace only its first convolution with a 1-channel
    # convolution for grayscale ARCADE images.
    # --------------------------------------------------------

    old_conv = model.encoder1.conv[0]

    model.encoder1.conv[0] = nn.Conv2d(
        in_channels=INPUT_CHANNELS,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=(old_conv.bias is not None),
        padding_mode=old_conv.padding_mode
    )

    print("First convolution adapted to 1-channel input.")

    return model


# ============================================================
# 5. MODEL PARAMETER COUNT
# ============================================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# 6. FORWARD TEST
# ============================================================

def test_forward(model):

    print("\nTesting forward pass...")

    model.eval()

    x = torch.randn(
        BATCH_SIZE,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    with torch.no_grad():

        output = model(x)

    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(output.shape))

    expected_shape = (
        BATCH_SIZE,
        NUM_CLASSES,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    assert tuple(output.shape) == expected_shape, (
        f"Expected {expected_shape}, "
        f"but received {tuple(output.shape)}"
    )

    print("FORWARD PASS: PASSED")

    return output


# ============================================================
# 7. BACKWARD TEST
# ============================================================

def test_backward(model):

    print("\nTesting backward pass...")

    model.train()

    x = torch.randn(
        BATCH_SIZE,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    target = torch.randint(
        0,
        2,
        (
            BATCH_SIZE,
            NUM_CLASSES,
            IMAGE_SIZE,
            IMAGE_SIZE
        ),
        device=DEVICE
    ).float()

    model.zero_grad(set_to_none=True)

    logits = model(x)

    loss = F.binary_cross_entropy_with_logits(
        logits,
        target
    )

    print("Test loss:", loss.item())

    loss.backward()

    gradients_found = any(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert gradients_found, "No gradients were generated."

    print("Backward pass: PASSED")
    print("Gradient check: PASSED")


# ============================================================
# 8. MAIN
# ============================================================

def main():

    try:

        check_environment()

        model = load_model()

        print("\nTrainable parameters:",
              f"{count_parameters(model):,}")

        model = model.to(DEVICE)

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        test_forward(model)

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        test_backward(model)

        if DEVICE.type == "cuda":

            torch.cuda.synchronize()

            peak_memory = (
                torch.cuda.max_memory_allocated()
                / (1024 ** 3)
            )

            print(
                f"\nPeak GPU memory: {peak_memory:.3f} GB"
            )

        print("\n" + "=" * 65)
        print("U-KAN COMPATIBILITY TEST PASSED")
        print("=" * 65)

    except Exception as error:

        print("\n" + "=" * 65)
        print("U-KAN COMPATIBILITY TEST FAILED")
        print("=" * 65)

        print(type(error).__name__, ":", error)

        raise

    finally:

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        gc.collect()


if __name__ == "__main__":
    main()
