
from pathlib import Path

import torch

from model.unet import UNet
from data.arcade_dataset import create_dataloaders


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "stenosis_binary_segmentation"
)


# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# Load one batch
train_loader, val_loader, test_loader = create_dataloaders(
    dataset_root=DATASET_ROOT,
    batch_size=2,
    num_workers=0
)

images, masks = next(iter(train_loader))

images = images.to(device)
masks = masks.to(device)


# Create U-Net
model = UNet(
    in_channels=1,
    out_channels=1,
    base_channels=32
).to(device)


# Count parameters
total_parameters = sum(
    p.numel() for p in model.parameters()
)


# Test forward pass
model.eval()

with torch.no_grad():
    logits = model(images)


# Results
print("\n========== U-NET TEST ==========")

print("Input shape:", images.shape)
print("Ground truth shape:", masks.shape)
print("Output shape:", logits.shape)

print("Total parameters:", f"{total_parameters:,}")

print(
    "Output finite:",
    torch.isfinite(logits).all().item()
)

print("Device:", device)


# Assertions
assert logits.shape == masks.shape
assert torch.isfinite(logits).all()

print("\nU-NET ARCHITECTURE TEST PASSED!")
