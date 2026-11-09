
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.arcade_dataset import create_dataloaders
from model.unet import UNet


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

EPOCHS = 500
BATCH_SIZE = 2
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 50

BASE_CHANNELS = 32

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Processed ARCADE stenosis dataset
DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "stenosis_binary_segmentation"
)

# Results directories
RESULTS_DIR = PROJECT_ROOT / "results" / "unet"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. DICE LOSS
# ============================================================

def dice_loss(logits, targets, smooth=1e-6):
    """
    Calculate Dice Loss.

    logits:
        Raw model predictions before sigmoid.

    targets:
        Ground-truth binary masks.
    """

    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.contiguous().view(
        probabilities.size(0), -1
    )

    targets = targets.contiguous().view(
        targets.size(0), -1
    )

    intersection = (probabilities * targets).sum(dim=1)

    denominator = (
        probabilities.sum(dim=1)
        + targets.sum(dim=1)
    )

    dice = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    return 1.0 - dice.mean()


# ============================================================
# 4. COMBINED LOSS: BCE + DICE
# ============================================================

bce_criterion = nn.BCEWithLogitsLoss()


def combined_loss(logits, targets):

    bce = bce_criterion(logits, targets)

    d_loss = dice_loss(logits, targets)

    total_loss = bce + d_loss

    return total_loss, bce.detach(), d_loss.detach()


# ============================================================
# 5. DICE METRIC
# ============================================================

def calculate_dice(logits, targets, threshold=0.5, smooth=1e-6):
    """
    Calculate threshold-based Dice score.

    The threshold is applied to sigmoid probabilities.
    """

    probabilities = torch.sigmoid(logits)

    predictions = (probabilities >= threshold).float()

    predictions = predictions.contiguous().view(
        predictions.size(0), -1
    )

    targets = targets.contiguous().view(
        targets.size(0), -1
    )

    intersection = (predictions * targets).sum(dim=1)

    denominator = (
        predictions.sum(dim=1)
        + targets.sum(dim=1)
    )

    dice = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    # Average Dice across images in this batch
    return dice.mean().item()


# ============================================================
# 6. TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, train_loader, optimizer, device):

    model.train()

    total_loss = 0.0
    total_bce = 0.0
    total_dice_loss = 0.0

    total_samples = 0

    for batch_index, (images, masks) in enumerate(train_loader):

        images = images.to(device)
        masks = masks.to(device)

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation
        logits = model(images)

        # Calculate combined loss
        loss, bce, d_loss = combined_loss(logits, masks)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_bce += bce.item() * batch_size
        total_dice_loss += d_loss.item() * batch_size

        total_samples += batch_size

        # Display progress every 50 batches
        if (batch_index + 1) % 50 == 0:

            print(
                f"    Batch [{batch_index + 1}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    average_loss = total_loss / total_samples
    average_bce = total_bce / total_samples
    average_dice_loss = total_dice_loss / total_samples

    return average_loss, average_bce, average_dice_loss


# ============================================================
# 7. VALIDATION FUNCTION
# ============================================================

def validate(model, val_loader, device):

    model.eval()

    total_loss = 0.0
    total_dice = 0.0

    total_samples = 0

    # Disable gradient calculation during validation
    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(device)
            masks = masks.to(device)

            # Forward propagation only
            logits = model(images)

            loss, _, _ = combined_loss(logits, masks)

            batch_size = images.size(0)

            batch_dice = calculate_dice(logits, masks)

            total_loss += loss.item() * batch_size
            total_dice += batch_dice * batch_size

            total_samples += batch_size

    average_loss = total_loss / total_samples
    average_dice = total_dice / total_samples

    return average_loss, average_dice


# ============================================================
# 8. SAVE TRAINING HISTORY
# ============================================================

def save_training_history(history):

    # Save CSV
    csv_path = RESULTS_DIR / "training_history.csv"

    with open(csv_path, "w", newline="") as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    # Save JSON
    json_path = RESULTS_DIR / "training_history.json"

    with open(json_path, "w") as json_file:

        json.dump(history, json_file, indent=4)


# ============================================================
# 9. MAIN TRAINING PROCESS
# ============================================================

def main():

    set_seed(SEED)

    # Select GPU or CPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("U-NET BASELINE TRAINING")
    print("=" * 60)

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Maximum epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Early stopping patience: {EARLY_STOPPING_PATIENCE}")

    print("=" * 60)

    # --------------------------------------------------------
    # Check dataset directory
    # --------------------------------------------------------

    if not DATASET_ROOT.exists():

        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_ROOT}"
        )

    # --------------------------------------------------------
    # Load DataLoaders
    # --------------------------------------------------------

    train_loader, val_loader, test_loader = create_dataloaders(
        dataset_root=str(DATASET_ROOT),
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    print("\nDataset information:")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Testing batches: {len(test_loader)}")

    # IMPORTANT:
    # test_loader is not used during training.
    # It is reserved for final evaluation.

    # --------------------------------------------------------
    # Create U-Net
    # --------------------------------------------------------

    model = UNet(
        in_channels=1,
        out_channels=1,
        base_channels=BASE_CHANNELS
    ).to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"\nModel parameters: {total_parameters:,}")

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # --------------------------------------------------------
    # Training history and early stopping
    # --------------------------------------------------------

    history = []

    best_val_dice = -1.0

    epochs_without_improvement = 0

    best_epoch = 0

    # --------------------------------------------------------
    # Epoch loop
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        print("\n" + "=" * 60)
        print(f"EPOCH {epoch + 1}/{EPOCHS}")
        print("=" * 60)

        # -------------------------
        # Training
        # -------------------------

        train_loss, train_bce, train_dice_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device
        )

        # -------------------------
        # Validation
        # -------------------------

        val_loss, val_dice = validate(
            model,
            val_loader,
            device
        )

        # -------------------------
        # Display results
        # -------------------------

        print("\nEpoch results:")

        print(f"Training Loss:       {train_loss:.4f}")
        print(f"Training BCE Loss:   {train_bce:.4f}")
        print(f"Training Dice Loss:  {train_dice_loss:.4f}")

        print(f"Validation Loss:     {val_loss:.4f}")
        print(f"Validation Dice:     {val_dice:.4f}")

        # -------------------------
        # Save epoch history
        # -------------------------

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_bce_loss": train_bce,
            "train_dice_loss": train_dice_loss,
            "val_loss": val_loss,
            "val_dice": val_dice
        }

        history.append(epoch_result)

        # -------------------------
        # Check best validation Dice
        # -------------------------

        if val_dice > best_val_dice:

            best_val_dice = val_dice
            best_epoch = epoch + 1

            epochs_without_improvement = 0

            best_checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_dice": best_val_dice,
                "model_config": {
                    "in_channels": 1,
                    "out_channels": 1,
                    "base_channels": BASE_CHANNELS
                },
                "seed": SEED
            }

            torch.save(
                best_checkpoint,
                CHECKPOINT_DIR / "best_model.pth"
            )

            print("\nBest model checkpoint saved!")

        else:

            epochs_without_improvement += 1

        # -------------------------
        # Save latest checkpoint
        # -------------------------

        last_checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_dice": best_val_dice,
            "model_config": {
                "in_channels": 1,
                "out_channels": 1,
                "base_channels": BASE_CHANNELS
            },
            "seed": SEED
        }

        torch.save(
            last_checkpoint,
            CHECKPOINT_DIR / "last_model.pth"
        )

        # -------------------------
        # Save history after every epoch
        # -------------------------

        save_training_history(history)

        # -------------------------
        # Early stopping
        # -------------------------

        print(
            f"Epochs without improvement: "
            f"{epochs_without_improvement}/{EARLY_STOPPING_PATIENCE}"
        )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered!")
            print(
                f"No validation Dice improvement for "
                f"{EARLY_STOPPING_PATIENCE} consecutive epochs."
            )

            break

    # ========================================================
    # 10. TRAINING COMPLETED
    # ========================================================

    print("\n" + "=" * 60)
    print("U-NET TRAINING COMPLETED")
    print("=" * 60)

    print(f"Best epoch: {best_epoch}")
    print(f"Best Validation Dice: {best_val_dice:.4f}")

    print("\nSaved files:")

    print(f"Best model: {CHECKPOINT_DIR / 'best_model.pth'}")
    print(f"Last model: {CHECKPOINT_DIR / 'last_model.pth'}")

    print(f"Training CSV: {RESULTS_DIR / 'training_history.csv'}")
    print(f"Training JSON: {RESULTS_DIR / 'training_history.json'}")

    print("\nThe test dataset was not used during training.")
    print("It is reserved for final evaluation.")


# ============================================================
# 11. RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    main()
