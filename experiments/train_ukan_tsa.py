import sys
import json
import csv
import time
import random
import numpy as np
import torch
import torch.optim as optim

from pathlib import Path
from torch.utils.data import DataLoader


# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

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

if str(UKAN_SOURCE) not in sys.path:
    sys.path.insert(0, str(UKAN_SOURCE))

from archs import UKAN
from kan import KANLinear

from data.ukan_arcade_dataset import ARCADEUKANDataset


# ============================================================
# 2. EXPERIMENT SETTINGS
# ============================================================

EXPERIMENT_NAME = "UKAN_TSA_K3_FOCAL_TVERSKY"

USE_STRIP_ATTENTION = False
USE_TSA = True

SEED = 42

KERNEL_SIZE = 3
# Dataset
IMAGE_SIZE = 512
INPUT_CHANNELS = 1
NUM_CLASSES = 1

# U-KAN architecture
EMBED_DIMS = [128, 160, 256]

NO_KAN = False
DEEP_SUPERVISION = False

# Training
EPOCHS = 500
BATCH_SIZE = 1
NUM_WORKERS = 0

# Optimizer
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

# Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Results
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "ukan_tsa_k3_focal_tversky"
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
    print("U-KAN + TUBULAR-STRIP ATTENTION TRAINING")
    print("=" * 70)

    print("Experiment:", EXPERIMENT_NAME)
    print("Python:", sys.executable)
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
# 6. LOAD ARCADE DATASET
# ============================================================

def create_dataloaders():

    print("\nLoading ARCADE stenosis dataset...")

    train_dataset = ARCADEUKANDataset(
        split="train",
        image_size=IMAGE_SIZE
    )

    val_dataset = ARCADEUKANDataset(
        split="val",
        image_size=IMAGE_SIZE
    )

    # Test data is not used during training.
    # It is reserved for final evaluation.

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
# FOCAL-TVERSKY LOSS
# ============================================================

class FocalTverskyLoss(torch.nn.Module):

    def __init__(
        self,
        alpha=0.7,
        beta=0.3,
        gamma=4.0 / 3.0,
        smooth=1e-6
    ):
        super().__init__()

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits, targets):

        # Convert logits to probabilities.
        probabilities = torch.sigmoid(logits)

        targets = targets.float()

        # Calculate per-image TP, FP, FN.
        dims = (1, 2, 3)

        tp = (probabilities * targets).sum(dim=dims)

        fp = (
            probabilities * (1.0 - targets)
        ).sum(dim=dims)

        fn = (
            (1.0 - probabilities) * targets
        ).sum(dim=dims)

        # Tversky Index.
        tversky_index = (
            tp + self.smooth
        ) / (
            tp
            + self.alpha * fn
            + self.beta * fp
            + self.smooth
        )

        # Focal-Tversky Loss.
        loss = torch.pow(
            1.0 - tversky_index,
            self.gamma
        )

        return loss.mean()

# ============================================================
# 7. BUILD U-KAN + TSA MODEL
# ============================================================

def build_model():

    print("\nBuilding U-KAN + TSA model...")

    model = UKAN(
        num_classes=NUM_CLASSES,
        input_channels=INPUT_CHANNELS,
        deep_supervision=DEEP_SUPERVISION,
        img_size=IMAGE_SIZE,
        in_chans=INPUT_CHANNELS,
        embed_dims=EMBED_DIMS,
        no_kan=NO_KAN,
        use_strip_attention=USE_STRIP_ATTENTION,
        use_tsa=USE_TSA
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

    tsa_parameters = sum(
        p.numel()
        for p in model.tsa.parameters()
        if p.requires_grad
    )

    tsa_kan_parameters = sum(
        p.numel()
        for module in model.tsa.modules()
        if isinstance(module, KANLinear)
        for p in module.parameters()
        if p.requires_grad
    )

    print("Input channels:", INPUT_CHANNELS)
    print("Output classes:", NUM_CLASSES)
    print("Embedding dimensions:", EMBED_DIMS)

    print("Strip Attention:", USE_STRIP_ATTENTION)
    print("TSA:", USE_TSA)

    print("Total parameters:", f"{total_parameters:,}")
    print("Trainable parameters:", f"{trainable_parameters:,}")

    print("TSA parameters:", f"{tsa_parameters:,}")
    print("TSA KAN parameters:", f"{tsa_kan_parameters:,}")

    return model


# ============================================================
# 8. CREATE OPTIMIZER WITH KAN PARAMETER GROUPS
# ============================================================

def create_optimizer(model):

    kan_parameter_ids = set()

    # Identify every KANLinear module in the model.
    # This includes the KAN gate inside TSA.

    for module in model.modules():

        if isinstance(module, KANLinear):

            for parameter in module.parameters():

                if parameter.requires_grad:
                    kan_parameter_ids.add(id(parameter))

    kan_parameters = []
    other_parameters = []

    for parameter in model.parameters():

        if not parameter.requires_grad:
            continue

        if id(parameter) in kan_parameter_ids:
            kan_parameters.append(parameter)

        else:
            other_parameters.append(parameter)

    # Create Adam optimizer.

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

    # --------------------------------------------------------
    # Verify optimizer parameter coverage
    # --------------------------------------------------------

    all_trainable_ids = {
        id(p)
        for p in model.parameters()
        if p.requires_grad
    }

    optimizer_parameters = [
        p
        for group in optimizer.param_groups
        for p in group["params"]
    ]

    optimizer_ids = [
        id(p)
        for p in optimizer_parameters
    ]

    assert len(optimizer_ids) == len(set(optimizer_ids)), (
        "Duplicate optimizer parameters detected!"
    )

    assert set(optimizer_ids) == all_trainable_ids, (
        "Some trainable parameters are missing from optimizer!"
    )

    # --------------------------------------------------------
    # Verify learning rates
    # --------------------------------------------------------

    assert optimizer.param_groups[0]["lr"] == LEARNING_RATE

    assert optimizer.param_groups[1]["lr"] == KAN_LEARNING_RATE

    # --------------------------------------------------------
    # Verify TSA KAN parameters are in KAN group
    # --------------------------------------------------------

    tsa_kan_ids = {
        id(p)
        for module in model.tsa.modules()
        if isinstance(module, KANLinear)
        for p in module.parameters()
        if p.requires_grad
    }

    kan_ids = {
        id(p)
        for p in kan_parameters
    }

    other_ids = {
        id(p)
        for p in other_parameters
    }

    assert tsa_kan_ids.issubset(kan_ids), (
        "TSA KAN parameters are missing from KAN optimizer group!"
    )

    assert tsa_kan_ids.isdisjoint(other_ids), (
        "TSA KAN parameters are incorrectly assigned!"
    )

    # --------------------------------------------------------
    # Print verification
    # --------------------------------------------------------

    print("\nOptimizer verification: PASSED")

    print(
        "KAN parameters:",
        f"{sum(p.numel() for p in kan_parameters):,}"
    )

    print(
        "Other parameters:",
        f"{sum(p.numel() for p in other_parameters):,}"
    )

    print(
        "TSA KAN parameters:",
        f"{sum(p.numel() for p in model.tsa.parameters() if p.requires_grad):,}"
    )

    print("Ordinary learning rate:", LEARNING_RATE)
    print("KAN learning rate:", KAN_LEARNING_RATE)

    return optimizer


# ============================================================
# 9. CALCULATE BINARY SEGMENTATION METRICS
# ============================================================

def calculate_metrics(logits, targets):

    probabilities = torch.sigmoid(logits)

    predictions = probabilities >= THRESHOLD
    targets = targets >= 0.5

    predictions = predictions.bool()
    targets = targets.bool()

    tp = (
        predictions & targets
    ).sum(dim=(1, 2, 3)).float()

    fp = (
        predictions & ~targets
    ).sum(dim=(1, 2, 3)).float()

    fn = (
        ~predictions & targets
    ).sum(dim=(1, 2, 3)).float()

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

        # Focal-Tversky Loss
        loss = criterion(outputs, masks)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite training loss detected: {loss.item()}"
            )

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

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite validation loss detected: {loss.item()}"
            )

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

        "num_classes": NUM_CLASSES,

        "use_strip_attention": USE_STRIP_ATTENTION,

        "use_tsa": USE_TSA,

        "experiment_name": EXPERIMENT_NAME,

        "threshold": THRESHOLD,

        "tsa_kernel_size": KERNEL_SIZE,

        "loss_name": "Focal-Tversky Loss",

        "loss_alpha": 0.7,

        "loss_beta": 0.3,

        "loss_gamma": 4.0 / 3.0,

        "loss_smooth": 1e-6,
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

    criterion = FocalTverskyLoss(
        alpha=0.7,
        beta=0.3,
        gamma=4.0 / 3.0,
        smooth=1e-6
    )

    optimizer = create_optimizer(model)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=MIN_LR
    )

    print("\n" + "=" * 70)
    print("TRAINING CONFIGURATION")
    print("=" * 70)

    print("Model: U-KAN + Tubular-Strip Attention")
    print("Dataset: ARCADE Stenosis")
    print("Loss: Focal-Tversky Loss")
    print("Optimizer: Adam")
    print("Scheduler: CosineAnnealingLR")

    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", EPOCHS)

    print("Learning rate:", LEARNING_RATE)
    print("KAN learning rate:", KAN_LEARNING_RATE)

    print("Early stopping patience:", EARLY_STOPPING_PATIENCE)

    print("Threshold:", THRESHOLD)

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    config = {

        "experiment": EXPERIMENT_NAME,

        "model": "U-KAN + Tubular-Strip Attention",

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

        "loss": "Focal-Tversky Loss",

        "alpha": 0.7,

        "beta": 0.3,

        "gamma": 4.0 / 3.0,

        "smooth": 1e-6,

        "optimizer": "Adam",

        "tsa_kernel_size": KERNEL_SIZE,

        "scheduler": "CosineAnnealingLR",

        "min_lr": MIN_LR,

        "threshold": THRESHOLD,

        "use_strip_attention": USE_STRIP_ATTENTION,

        "use_tsa": USE_TSA,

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

    # --------------------------------------------------------
    # Training initialization
    # --------------------------------------------------------

    history = []

    best_val_dice = -1.0
    best_epoch = -1

    patience_counter = 0

    start_time = time.time()

    print("\n" + "=" * 70)
    print("U-KAN + TSA TRAINING STARTED")
    print("=" * 70)

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        print(
            f"\nEpoch [{epoch}/{EPOCHS}]"
        )

        # Train
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # Validate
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

        # ----------------------------------------------------
        # Print results
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Record history
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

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

            print(
                "Best validation Dice:",
                f"{best_val_dice:.4f}"
            )

        else:

            patience_counter += 1

            print(
                "No validation Dice improvement:",
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}"
            )

        # ----------------------------------------------------
        # Save latest checkpoint
        # ----------------------------------------------------

        save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            best_val_dice,
            "last_model.pth"
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")

            print("Best epoch:", best_epoch)

            print(
                "Best validation Dice:",
                f"{best_val_dice:.4f}"
            )

            break

    # ========================================================
    # 15. TRAINING FINISHED
    # ========================================================

    total_time = time.time() - start_time

    final_summary = {

        "experiment": EXPERIMENT_NAME,

        "model": "U-KAN + Tubular-Strip Attention",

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
    print("U-KAN + TSA TRAINING COMPLETED")
    print("=" * 70)

    print("Best epoch:", best_epoch)

    print(
        "Best validation Dice:",
        f"{best_val_dice:.4f}"
    )

    print(
        f"Training duration: {total_time / 3600:.3f} hours"
    )

    print(
        "Best model:",
        CHECKPOINT_DIR / "best_model.pth"
    )

    print(
        "Last model:",
        CHECKPOINT_DIR / "last_model.pth"
    )

    print("History CSV:", HISTORY_CSV)

    print("Training summary:", OUTPUT_ROOT / "training_summary.json")

    print("=" * 70)


# ============================================================
# 16. RUN
# ============================================================

if __name__ == "__main__":
    main()
