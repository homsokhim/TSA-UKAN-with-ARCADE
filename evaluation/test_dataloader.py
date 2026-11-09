
from pathlib import Path

import torch

from data.arcade_dataset import create_dataloaders


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "stenosis_binary_segmentation"
)

BATCH_SIZE = 2

train_loader, val_loader, test_loader = create_dataloaders(
    dataset_root=DATASET_ROOT,
    batch_size=BATCH_SIZE,
    num_workers=0
)


# Get one batch from training data
images, masks = next(iter(train_loader))

print("\n========== DATALOADER TEST ==========")

print("CUDA available:", torch.cuda.is_available())

print("\nImage information:")
print("Shape:", images.shape)
print("Data type:", images.dtype)
print("Minimum:", images.min().item())
print("Maximum:", images.max().item())

print("\nMask information:")
print("Shape:", masks.shape)
print("Data type:", masks.dtype)
print("Unique values:", torch.unique(masks))

print("\nDataset sizes:")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))

# Check expected shapes
assert images.shape == (BATCH_SIZE, 1, 512, 512)
assert masks.shape == (BATCH_SIZE, 1, 512, 512)

# Check normalized ranges
assert images.min() >= 0.0
assert images.max() <= 1.0

# Check binary mask values
assert set(torch.unique(masks).tolist()).issubset({0.0, 1.0})

print("\nALL DATALOADER CHECKS PASSED!")
