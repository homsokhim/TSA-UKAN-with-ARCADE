
import sys
import json
import csv
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python import path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

UKAN_SOURCE = (
    PROJECT_ROOT
    / "third_party"
    / "U-KAN"
    / "Seg_UKAN"
)

if not UKAN_SOURCE.exists():
    raise FileNotFoundError(
        f"Official U-KAN source not found: {UKAN_SOURCE}"
    )

# Import original U-KAN architecture and loss
sys.path.insert(0, str(UKAN_SOURCE))

from archs import UKAN
from losses import BCEDiceLoss

# Import our ARCADE dataset loader
from data.ukan_arcade_dataset import ARCADEUKANDataset


# ============================================================
# 2. EXPERIMENT SETTINGS
# ============================================================

EXPERIMENT_NAME = "Vanilla_UKAN_ARCADE"

SEED = 42

# Dataset
IMAGE_SIZE = 512
INPUT_CHANNELS = 1
NUM_CLASSES = 1

# Official U-KAN training configuration defaults
# Original train.py uses [128, 160, 256]
EMBED_DIMS = [128, 160, 256]

NO_KAN = False
DEEP_SUPERVISION = False

# Training
EPOCHS = 500
BATCH_SIZE = 1
NUM_WORKERS = 0

# Original U-KAN optimizer settings
LEARNING_RATE = 1e-4
KAN_LEARNING_RATE = 1e-2

WEIGHT_DECAY = 1e-4
KAN_WEIGHT_DECAY = 1e-4

# Scheduler
MIN_LR = 1e-5

# Early stopping
EARLY_STOPPING_PATIENCE = 50

# Evaluation
THRESHOLD = 0.50

# GPU
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Results
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "ukan"
)

CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"

HISTORY_CSV = OUTPUT_ROOT / "training_history.csv"
HISTORY_JSON = OUTPUT_ROOT / "training_history.json"

CONFIG_JSON = OUTPUT_ROOT / "training_config.json"


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 4. CREATE DIRECTORIES
# ============================================================

def create_directories():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 5. ENVIRONMENT CHECK
# ============================================================

def check_environment():

    print("=" * 70)
    print("VANILLA U-KAN TRAINING")
    print("=" * 70)

    print("Python environment:", sys.executable)
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Training requires GPU."
        )

    print("CUDA version:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    print("Device:", DEVICE)

    print("=" * 70)


# ============================================================
# 6. LOAD DATASET
# ============================================================

def create_dataloaders():

    print("\nLoading ARCADE dataset...")

    train_dataset = ARCADEUKANDataset(
        split="train",
        image_size=IMAGE_SIZE
    )

    val_dataset = ARCADEUKANDataset(
        split="val",
        image_size=IMAGE_SIZE
    )

    # Test dataset is deliberately not used during training.
    # It will only be used for final test evaluation.

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False
    )

    print("\nDataset summary:")
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))

    return train_loader, val_loader


# ============================================================
# 7. BUILD OFFICIAL U-KAN MODEL
# ============================================================

def build_model():

    print("\nBuilding original U-KAN architecture...")

    model = UKAN(
        num_classes=NUM_CLASSES,
        input_channels=INPUT_CHANNELS,
        deep_supervision=DEEP_SUPERVISION,
        img_size=IMAGE_SIZE,
        in_chans=INPUT_CHANNELS,
        embed_dims=EMBED_DIMS,
        no_kan=NO_KAN
    )

    # The original architecture hardcodes 3 channels
    # in the first encoder convolution.
    # Adapt it for grayscale ARCADE images.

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

    model = model.to(DEVICE)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Input channels:", INPUT_CHANNELS)
    print("Output classes:", NUM_CLASSES)
    print("Embedding dimensions:", EMBED_DIMS)

    print("Total parameters:", f"{total_parameters:,}")
    print("Trainable parameters:", f"{trainable_parameters:,}")

    return model


# ============================================================
# 8. CREATE ORIGINAL KAN-SPECIFIC OPTIMIZER GROUPS
# ============================================================

def create_optimizer(model):

    kan_parameters = []
    other_parameters = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        # Same parameter classification as original train.py
        if (
            "layer" in name.lower()
            and "fc" in name.lower()
        ):

            kan_parameters.append(parameter)

        else:

            other_parameters.append(parameter)

    print("\nOptimizer parameter groups:")

    print(
        "KAN parameters:",
        f"{sum(p.numel() for p in kan_parameters):,}"
    )

    print(
        "Other parameters:",
        f"{sum(p.numel() for p in other_parameters):,}"
    )

    optimizer = optim.Adam(
        [
            {
                "params": other_parameters,
                "lr": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY
            },
            {
                "params": kan_parameters,
                "lr": KAN_LEARNING_RATE,
                "weight_decay": KAN_WEIGHT_DECAY
            }
        ]
    )

    return optimizer


# ============================================================
# 9. CALCULATE BINARY METRICS
# ============================================================

def calculate_metrics(logits, targets):

    probabilities = torch.sigmoid(logits)

    predictions = probabilities >= THRESHOLD
    targets = targets >= 0.5

    predictions = predictions.bool()
    targets = targets.bool()

    tp = (predictions & targets).sum(dim=(1, 2, 3)).float()

    fp = (predictions & ~targets).sum(dim=(1, 2, 3)).float()

    fn = (~predictions & targets).sum(dim=(1, 2, 3)).float()

    smooth = 1e-7

    dice = (
        2 * tp + smooth
    ) / (
        2 * tp + fp + fn + smooth
    )

    iou = (
        tp + smooth
    ) / (
        tp + fp + fn + smooth
    )

    precision = (
        tp + smooth
    ) / (
        tp + fp + smooth
    )

    recall = (
        tp + smooth
    ) / (
        tp + fn + smooth
    )

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
        "precision": precision.mean().item(),
        "recall": recall.mean().item()
    }


# ============================================================
# 10. TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    total_images = 0

    for images, masks in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        masks = masks.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        # Forward
        outputs = model(images)

        # Original U-KAN BCE + Dice loss
        loss = criterion(outputs, masks)

        # Backward
        loss.backward()

        optimizer.step()

        # Metrics
        metrics = calculate_metrics(
            outputs.detach(),
            masks
        )

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_dice += metrics["dice"] * batch_size
        total_iou += metrics["iou"] * batch_size

        total_images += batch_size

    return {
        "loss": total_loss / total_images,
        "dice": total_dice / total_images,
        "iou": total_iou / total_images
    }


# ============================================================
# 11. VALIDATE ONE EPOCH
# ============================================================

@torch.no_grad()
def validate_one_epoch(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_precision = 0.0
    total_recall = 0.0

    total_images = 0

    for images, masks in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        masks = masks.to(
            DEVICE,
            non_blocking=True
        )

        outputs = model(images)

        loss = criterion(outputs, masks)

        metrics = calculate_metrics(
            outputs,
            masks
        )

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_dice += metrics["dice"] * batch_size
        total_iou += metrics["iou"] * batch_size

        total_precision += metrics["precision"] * batch_size
        total_recall += metrics["recall"] * batch_size

        total_images += batch_size

    return {
        "loss": total_loss / total_images,
        "dice": total_dice / total_images,
        "iou": total_iou / total_images,
        "precision": total_precision / total_images,
        "recall": total_recall / total_images
    }


# ============================================================
# 12. SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    best_dice,
    filename
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_dice": best_dice,
        "seed": SEED,
        "embed_dims": EMBED_DIMS,
        "input_channels": INPUT_CHANNELS,
        "num_classes": NUM_CLASSES
    }

    torch.save(
        checkpoint,
        CHECKPOINT_DIR / filename
    )


# ============================================================
# 13. SAVE TRAINING HISTORY
# ============================================================

def save_history(history):

    if not history:
        return

    fieldnames = list(history[0].keys())

    with open(
        HISTORY_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(history)

    with open(
        HISTORY_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )


# ============================================================
# 14. MAIN TRAINING
# ============================================================

def main():

    set_seed(SEED)

    create_directories()

    check_environment()

    train_loader, val_loader = create_dataloaders()

    model = build_model()

    criterion = BCEDiceLoss()

    optimizer = create_optimizer(model)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=MIN_LR
    )

    print("\nLoss function: Original BCEDiceLoss")
    print("Optimizer: Adam")
    print("Scheduler: CosineAnnealingLR")
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", EPOCHS)
    print("Early stopping patience:", EARLY_STOPPING_PATIENCE)

    # Save configuration
    config = {
        "experiment": EXPERIMENT_NAME,
        "model": "Vanilla U-KAN",
        "dataset": "ARCADE Stenosis",
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "input_channels": INPUT_CHANNELS,
        "num_classes": NUM_CLASSES,
        "embed_dims": EMBED_DIMS,
        "no_kan": NO_KAN,
        "deep_supervision": DEEP_SUPERVISION,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "kan_learning_rate": KAN_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "kan_weight_decay": KAN_WEIGHT_DECAY,
        "loss": "Original BCEDiceLoss",
        "optimizer": "Adam",
        "scheduler": "CosineAnnealingLR",
        "min_lr": MIN_LR,
        "threshold": THRESHOLD,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "device": str(DEVICE)
    }

    with open(
        CONFIG_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    history = []

    best_val_dice = -1.0
    best_epoch = -1

    patience_counter = 0

    start_time = time.time()

    print("\n" + "=" * 70)
    print("STARTING VANILLA U-KAN TRAINING")
    print("=" * 70)

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        print(
            f"\nEpoch [{epoch}/{EPOCHS}]"
        )

        # Training
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # Validation
        val_metrics = validate_one_epoch(
            model,
            val_loader,
            criterion
        )

        # Scheduler
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        current_kan_lr = optimizer.param_groups[1]["lr"]

        epoch_time = time.time() - epoch_start

        print(
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Dice: {train_metrics['dice']:.4f} | "
            f"Train IoU: {train_metrics['iou']:.4f}"
        )

        print(
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Dice: {val_metrics['dice']:.4f} | "
            f"Val IoU: {val_metrics['iou']:.4f}"
        )

        print(
            f"Val Precision: {val_metrics['precision']:.4f} | "
            f"Val Recall: {val_metrics['recall']:.4f}"
        )

        print(
            f"LR: {current_lr:.7f} | "
            f"KAN LR: {current_kan_lr:.7f} | "
            f"Time: {epoch_time:.1f}s"
        )

        # Record history
        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_dice": train_metrics["dice"],
            "train_iou": train_metrics["iou"],
            "val_loss": val_metrics["loss"],
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "learning_rate": current_lr,
            "kan_learning_rate": current_kan_lr,
            "epoch_time_seconds": epoch_time
        }

        history.append(record)

        save_history(history)

        # Save last checkpoint every epoch
        save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            best_val_dice,
            "last_model.pth"
        )

        # Save best model based on validation Dice
        if val_metrics["dice"] > best_val_dice:

            best_val_dice = val_metrics["dice"]
            best_epoch = epoch

            patience_counter = 0

            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_dice,
                "best_model.pth"
            )

            print("\nBEST MODEL SAVED")
            print("Best epoch:", best_epoch)
            print("Best validation Dice:", f"{best_val_dice:.4f}")

        else:

            patience_counter += 1

            print(
                "No validation Dice improvement:",
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}"
            )

        # Clear unused cached memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Early stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")

            print("Best epoch:", best_epoch)

            print(
                "Best validation Dice:",
                f"{best_val_dice:.4f}"
            )

            break

    # ========================================================
    # TRAINING FINISHED
    # ========================================================

    total_time = time.time() - start_time

    final_summary = {
        "model": "Vanilla U-KAN",
        "dataset": "ARCADE Stenosis",
        "best_epoch": best_epoch,
        "best_validation_dice": best_val_dice,
        "epochs_completed": len(history),
        "training_time_seconds": total_time,
        "training_time_hours": total_time / 3600,
        "checkpoint": str(
            CHECKPOINT_DIR / "best_model.pth"
        )
    }

    with open(
        OUTPUT_ROOT / "training_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_summary,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("VANILLA U-KAN TRAINING COMPLETED")
    print("=" * 70)

    print("Best epoch:", best_epoch)

    print(
        "Best validation Dice:",
        f"{best_val_dice:.4f}"
    )

    print(
        f"Training duration: {total_time / 3600:.3f} hours"
    )

    print("Best model:", CHECKPOINT_DIR / "best_model.pth")
    print("Last model:", CHECKPOINT_DIR / "last_model.pth")
    print("History CSV:", HISTORY_CSV)
    print("Training summary:", OUTPUT_ROOT / "training_summary.json")

    print("=" * 70)


if __name__ == "__main__":
    main()
