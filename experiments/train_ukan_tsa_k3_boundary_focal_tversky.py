import sys
import json
import csv
import time
import random
import argparse
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader


# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

# This script is intended to be saved in PROJECT_ROOT/experiments/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

UKAN_SOURCE = PROJECT_ROOT / "third_party" / "U-KAN" / "Seg_UKAN"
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

EXPERIMENT_NAME = "UKAN_TSA_K3_BOUNDARY_AWARE_FOCAL_TVERSKY"

USE_STRIP_ATTENTION = False
USE_TSA = True
SEED = 42

KERNEL_SIZE = 3
IMAGE_SIZE = 512
INPUT_CHANNELS = 1
NUM_CLASSES = 1

EMBED_DIMS = [128, 160, 256]
NO_KAN = False
DEEP_SUPERVISION = False

EPOCHS = 500
BATCH_SIZE = 2
NUM_WORKERS = 0

LEARNING_RATE = 1e-4
KAN_LEARNING_RATE = 1e-2
WEIGHT_DECAY = 1e-4
KAN_WEIGHT_DECAY = 1e-4

MIN_LR = 1e-5
EARLY_STOPPING_PATIENCE = 200
THRESHOLD = 0.50

# Boundary-Aware Focal-Tversky parameters from the user's formula.
ALPHA = 0.7
BETA = 0.3
GAMMA = 4.0 / 3.0
BOUNDARY_LAMBDA = 4.0
EDGE_COEFFICIENT_MU = 1.0
BOUNDARY_KERNEL_SIZE = 3
SMOOTH = 1e-6

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_ROOT = (
    PROJECT_ROOT / "results" / "ukan_tsa_k3_boundary_focal_tversky"
)
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"
HISTORY_CSV = OUTPUT_ROOT / "training_history.csv"
HISTORY_JSON = OUTPUT_ROOT / "training_history.json"
CONFIG_JSON = OUTPUT_ROOT / "training_config.json"
SUMMARY_JSON = OUTPUT_ROOT / "training_summary.json"


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 4. BOUNDARY-AWARE FOCAL-TVERSKY LOSS
# ============================================================

def morphological_gradient(x, kernel_size=BOUNDARY_KERNEL_SIZE):
    """Differentiable max-minus-min morphological gradient."""
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(
            f"Expected a (B, 1, H, W) tensor; received {tuple(x.shape)}"
        )
    if kernel_size % 2 != 1:
        raise ValueError("Morphological kernel size must be odd.")

    padding = kernel_size // 2
    dilated = F.max_pool2d(
        x, kernel_size=kernel_size, stride=1, padding=padding
    )
    eroded = -F.max_pool2d(
        -x, kernel_size=kernel_size, stride=1, padding=padding
    )
    return (dilated - eroded).clamp_min(0.0)


class BoundaryAwareFocalTverskyLoss(torch.nn.Module):
    """
    L = (1 - TI_BA)^gamma + mu * L_edge

    TI_BA uses ground-truth boundary weights:
        w = 1 + lambda * B_g

    L_edge is a soft morphological edge Dice loss between B_p and B_g.
    """

    def __init__(
        self,
        alpha=ALPHA,
        beta=BETA,
        gamma=GAMMA,
        boundary_lambda=BOUNDARY_LAMBDA,
        mu=EDGE_COEFFICIENT_MU,
        kernel_size=BOUNDARY_KERNEL_SIZE,
        smooth=SMOOTH,
    ):
        super().__init__()
        if alpha < 0 or beta < 0:
            raise ValueError("Alpha and beta must be non-negative.")
        if gamma <= 0:
            raise ValueError("Gamma must be positive.")
        if boundary_lambda < 0 or mu < 0:
            raise ValueError("Boundary lambda and mu must be non-negative.")
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("Boundary kernel size must be a positive odd integer.")

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.boundary_lambda = float(boundary_lambda)
        self.mu = float(mu)
        self.kernel_size = int(kernel_size)
        self.smooth = float(smooth)

    def forward(self, logits, targets):
        if logits.shape != targets.shape:
            raise ValueError(
                f"Logits/target shape mismatch: {tuple(logits.shape)} "
                f"vs {tuple(targets.shape)}"
            )
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError(
                f"Expected binary segmentation tensors (B,1,H,W); "
                f"received {tuple(logits.shape)}"
            )

        probabilities = torch.sigmoid(logits)
        targets = targets.to(dtype=probabilities.dtype)

        # Ground-truth boundary is a fixed target; predicted boundary
        # remains differentiable with respect to the model logits.
        boundary_gt = morphological_gradient(targets, self.kernel_size)
        boundary_pred = morphological_gradient(
            probabilities, self.kernel_size
        )

        # Spatial weights are defined by the ground-truth boundary.
        weights = 1.0 + self.boundary_lambda * boundary_gt

        dims = (1, 2, 3)
        weighted_tp = (weights * targets * probabilities).sum(dim=dims)
        weighted_fn = (
            weights * (1.0 - probabilities) * targets
        ).sum(dim=dims)
        weighted_fp = (
            weights * probabilities * (1.0 - targets)
        ).sum(dim=dims)

        tversky_index = (
            weighted_tp + self.smooth
        ) / (
            weighted_tp
            + self.alpha * weighted_fn
            + self.beta * weighted_fp
            + self.smooth
        )

        focal_tversky = torch.pow(
            (1.0 - tversky_index).clamp_min(0.0), self.gamma
        )

        # Per-image soft morphological Edge Dice alignment.
        edge_intersection = (
            boundary_pred * boundary_gt
        ).sum(dim=dims)
        edge_denominator = (
            boundary_pred.square().sum(dim=dims)
            + boundary_gt.square().sum(dim=dims)
        )
        edge_dice = (
            2.0 * edge_intersection + self.smooth
        ) / (edge_denominator + self.smooth)
        edge_loss = 1.0 - edge_dice

        total_loss = focal_tversky + self.mu * edge_loss

        if not torch.isfinite(total_loss).all():
            raise RuntimeError("Non-finite Boundary-Aware Focal-Tversky loss.")

        return total_loss.mean()


# ============================================================
# 5. DIRECTORIES AND ENVIRONMENT
# ============================================================

def create_directories():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def check_environment():
    print("=" * 72)
    print("EXPERIMENT 6: U-KAN + TSA + BOUNDARY-AWARE FOCAL-TVERSKY")
    print("=" * 72)
    print("Experiment:", EXPERIMENT_NAME)
    print("Python:", sys.executable)
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This experiment requires GPU.")
    print("CUDA version:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Device:", DEVICE)
    print("=" * 72)


# ============================================================
# 6. DATA
# ============================================================

def create_dataloaders():
    print("\nLoading ARCADE stenosis dataset...")
    train_dataset = ARCADEUKANDataset(
        split="train", image_size=IMAGE_SIZE
    )
    val_dataset = ARCADEUKANDataset(
        split="val", image_size=IMAGE_SIZE
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Training batches per epoch:", len(train_loader))
    print("Validation batches:", len(val_loader))
    return train_loader, val_loader


# ============================================================
# 7. MODEL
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
        use_tsa=USE_TSA,
    ).to(DEVICE)

    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    tsa_parameters = sum(
        p.numel() for p in model.tsa.parameters() if p.requires_grad
    )
    tsa_kan_parameters = sum(
        p.numel()
        for module in model.tsa.modules()
        if isinstance(module, KANLinear)
        for p in module.parameters()
        if p.requires_grad
    )

    print("Embedding dimensions:", EMBED_DIMS)
    print("Strip Attention:", USE_STRIP_ATTENTION)
    print("TSA:", USE_TSA)
    print("TSA kernel size:", KERNEL_SIZE)
    print("Total parameters:", f"{total_parameters:,}")
    print("Trainable parameters:", f"{trainable_parameters:,}")
    print("TSA parameters:", f"{tsa_parameters:,}")
    print("TSA KAN parameters:", f"{tsa_kan_parameters:,}")
    return model


# ============================================================
# 8. OPTIMIZER
# ============================================================

def create_optimizer(model):
    kan_parameter_ids = set()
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

    if not kan_parameters or not other_parameters:
        raise RuntimeError(
            "Optimizer parameter groups are unexpectedly empty."
        )

    optimizer = optim.Adam(
        [
            {
                "params": other_parameters,
                "lr": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": kan_parameters,
                "lr": KAN_LEARNING_RATE,
                "weight_decay": KAN_WEIGHT_DECAY,
            },
        ]
    )

    all_trainable_ids = {
        id(p) for p in model.parameters() if p.requires_grad
    }
    optimizer_parameters = [
        p for group in optimizer.param_groups for p in group["params"]
    ]
    optimizer_ids = [id(p) for p in optimizer_parameters]

    assert len(optimizer_ids) == len(set(optimizer_ids)), (
        "Duplicate optimizer parameters detected."
    )
    assert set(optimizer_ids) == all_trainable_ids, (
        "Some trainable parameters are missing from optimizer."
    )
    assert optimizer.param_groups[0]["lr"] == LEARNING_RATE
    assert optimizer.param_groups[1]["lr"] == KAN_LEARNING_RATE

    tsa_kan_ids = {
        id(p)
        for module in model.tsa.modules()
        if isinstance(module, KANLinear)
        for p in module.parameters()
        if p.requires_grad
    }
    kan_ids = {id(p) for p in kan_parameters}
    other_ids = {id(p) for p in other_parameters}
    assert tsa_kan_ids.issubset(kan_ids)
    assert tsa_kan_ids.isdisjoint(other_ids)

    print("\nOptimizer verification: PASSED")
    print("KAN parameters:", f"{sum(p.numel() for p in kan_parameters):,}")
    print("Other parameters:", f"{sum(p.numel() for p in other_parameters):,}")
    print("Ordinary LR:", LEARNING_RATE)
    print("KAN LR:", KAN_LEARNING_RATE)
    return optimizer


# ============================================================
# 9. METRICS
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
    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
        "precision": precision.mean().item(),
        "recall": recall.mean().item(),
    }


# ============================================================
# 10. BATCH-2 PREFLIGHT (NO TRAINING)
# ============================================================

def preflight_batch2(model, criterion):
    """
    Verify the actual model, loss and backward pass with BATCH_SIZE=2
    before beginning the long training run. No optimizer step is taken.
    """
    print("\nRunning batch-size-2 GPU preflight...")
    model.eval()  # Avoid changing BatchNorm running statistics.
    model.zero_grad(set_to_none=True)

    images = torch.randn(
        BATCH_SIZE, INPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE,
        device=DEVICE
    )
    masks = (torch.rand(
        BATCH_SIZE, NUM_CLASSES, IMAGE_SIZE, IMAGE_SIZE,
        device=DEVICE
    ) > 0.98).float()

    try:
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        outputs = model(images)
        if isinstance(outputs, (tuple, list)):
            raise RuntimeError(
                "Model returned multiple outputs although "
                "DEEP_SUPERVISION=False. Check the model output."
            )
        if outputs.shape != masks.shape:
            raise RuntimeError(
                f"Model output shape {tuple(outputs.shape)} does not match "
                f"mask shape {tuple(masks.shape)}."
            )
        loss = criterion(outputs, masks)
        loss.backward()

        if not torch.isfinite(loss):
            raise RuntimeError("Preflight loss is not finite.")
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Non-finite gradient found in {name}.")

        peak_gb = None
        if DEVICE.type == "cuda":
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        print("Batch-2 forward pass: PASSED")
        print("Output shape:", tuple(outputs.shape))
        print("Loss:", f"{loss.item():.6f}")
        print("Batch-2 backward pass: PASSED")
        if peak_gb is not None:
            print("Preflight peak allocated GPU memory:", f"{peak_gb:.2f} GB")

    except RuntimeError as exc:
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        if "out of memory" in str(exc).lower():
            raise RuntimeError(
                "Batch size 2 caused CUDA out-of-memory during preflight. "
                "Training was stopped before starting. Do not change to "
                "batch size 1 silently; first review GPU memory usage."
            ) from exc
        raise
    finally:
        model.zero_grad(set_to_none=True)
        del images, masks
        if "outputs" in locals():
            del outputs
        if "loss" in locals():
            del loss
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    model.train()


# ============================================================
# 11. TRAIN / VALIDATE
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    totals = {"loss": 0.0, "dice": 0.0, "iou": 0.0}
    total_images = 0

    for images, masks in loader:
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, masks)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite training loss detected: {loss.item()}"
            )

        loss.backward()
        optimizer.step()

        metrics = calculate_metrics(outputs.detach(), masks)
        batch_size = images.size(0)
        totals["loss"] += loss.item() * batch_size
        totals["dice"] += metrics["dice"] * batch_size
        totals["iou"] += metrics["iou"] * batch_size
        total_images += batch_size

    if total_images == 0:
        raise RuntimeError("Training loader is empty.")
    return {key: value / total_images for key, value in totals.items()}


@torch.no_grad()
def validate_one_epoch(model, loader, criterion):
    model.eval()
    totals = {
        "loss": 0.0, "dice": 0.0, "iou": 0.0,
        "precision": 0.0, "recall": 0.0,
    }
    total_images = 0

    for images, masks in loader:
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, masks)
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite validation loss detected: {loss.item()}"
            )

        metrics = calculate_metrics(outputs, masks)
        batch_size = images.size(0)
        totals["loss"] += loss.item() * batch_size
        for key in ("dice", "iou", "precision", "recall"):
            totals[key] += metrics[key] * batch_size
        total_images += batch_size

    if total_images == 0:
        raise RuntimeError("Validation loader is empty.")
    return {key: value / total_images for key, value in totals.items()}


# ============================================================
# 12. CHECKPOINTS AND HISTORY
# ============================================================

def checkpoint_metadata():
    return {
        "experiment_name": EXPERIMENT_NAME,
        "model_name": "U-KAN + TSA",
        "dataset": "ARCADE Stenosis",
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "input_channels": INPUT_CHANNELS,
        "num_classes": NUM_CLASSES,
        "embed_dims": EMBED_DIMS,
        "no_kan": NO_KAN,
        "deep_supervision": DEEP_SUPERVISION,
        "use_strip_attention": USE_STRIP_ATTENTION,
        "use_tsa": USE_TSA,
        "tsa_kernel_size": KERNEL_SIZE,
        "loss_name": "Boundary-Aware Focal-Tversky Loss",
        "loss_alpha": ALPHA,
        "loss_beta": BETA,
        "loss_gamma": GAMMA,
        "boundary_lambda": BOUNDARY_LAMBDA,
        "edge_coefficient_mu": EDGE_COEFFICIENT_MU,
        "boundary_kernel_size": BOUNDARY_KERNEL_SIZE,
        "loss_smooth": SMOOTH,
        "batch_size": BATCH_SIZE,
        "threshold": THRESHOLD,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "kan_learning_rate": KAN_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "kan_weight_decay": KAN_WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR",
        "min_lr": MIN_LR,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    }


def save_checkpoint(model, optimizer, scheduler, epoch, best_dice, filename):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_dice": best_dice,
        **checkpoint_metadata(),
    }
    torch.save(checkpoint, CHECKPOINT_DIR / filename)


def save_history(history):
    if not history:
        return
    with open(HISTORY_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(HISTORY_JSON, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)


# ============================================================
# 13. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train Experiment 6: U-KAN + TSA + BA-Focal-Tversky."
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run model/loss/gradient batch-2 checks, then exit without training.",
    )
    args = parser.parse_args()

    set_seed()
    create_directories()
    check_environment()

    train_loader, val_loader = create_dataloaders()
    if len(train_loader.dataset) == 0 or len(val_loader.dataset) == 0:
        raise RuntimeError("Training or validation dataset is empty.")

    model = build_model()
    criterion = BoundaryAwareFocalTverskyLoss(
        alpha=ALPHA,
        beta=BETA,
        gamma=GAMMA,
        boundary_lambda=BOUNDARY_LAMBDA,
        mu=EDGE_COEFFICIENT_MU,
        kernel_size=BOUNDARY_KERNEL_SIZE,
        smooth=SMOOTH,
    )

    # Always verify the requested batch size before a long training run.
    preflight_batch2(model, criterion)
    if args.preflight_only:
        print("\nPreflight completed. Training was not started.")
        return

    optimizer = create_optimizer(model)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=MIN_LR
    )

    config = {
        **checkpoint_metadata(),
        "epochs": EPOCHS,
        "num_workers": NUM_WORKERS,
        "device": str(DEVICE),
        "output_directory": str(OUTPUT_ROOT),
        "checkpoint_selection": "Best validation macro Dice at threshold 0.50",
        "test_data_used_during_training": False,
        "loss_formula": (
            "(1 - TI_BA)^gamma + mu * (1 - EdgeDice); "
            "TI_BA uses weights 1 + lambda * ground_truth_morphological_gradient"
        ),
    }
    with open(CONFIG_JSON, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    print("\nTRAINING CONFIGURATION")
    print("Model: U-KAN + TSA (k=3)")
    print("Loss: Boundary-Aware Focal-Tversky")
    print("Alpha / Beta / Gamma:", ALPHA, BETA, GAMMA)
    print("Boundary lambda / mu:", BOUNDARY_LAMBDA, EDGE_COEFFICIENT_MU)
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", EPOCHS)
    print("Early stopping patience:", EARLY_STOPPING_PATIENCE)
    print("Output:", OUTPUT_ROOT)

    history = []
    best_val_dice = -1.0
    best_epoch = -1
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer
        )
        val_metrics = validate_one_epoch(
            model, val_loader, criterion
        )
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        current_kan_lr = optimizer.param_groups[1]["lr"]
        epoch_seconds = time.time() - epoch_start

        print(f"\nEpoch [{epoch}/{EPOCHS}]")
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
            f"LR: {current_lr:.7f} | KAN LR: {current_kan_lr:.7f} | "
            f"Time: {epoch_seconds:.1f}s"
        )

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
            "epoch_time_seconds": epoch_seconds,
        }
        history.append(record)
        save_history(history)

        # Select checkpoint by validation macro Dice at fixed threshold 0.50.
        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            best_epoch = epoch
            patience_counter = 0
            save_checkpoint(
                model, optimizer, scheduler, epoch,
                best_val_dice, "best_model.pth"
            )
            print("\nBEST MODEL SAVED")
            print("Best epoch:", best_epoch)
            print("Best validation Dice:", f"{best_val_dice:.4f}")
        else:
            patience_counter += 1
            print(
                "No validation Dice improvement:",
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}",
            )

        save_checkpoint(
            model, optimizer, scheduler, epoch,
            best_val_dice, "last_model.pth"
        )

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping triggered.")
            break

    total_seconds = time.time() - start_time
    summary = {
        "experiment": EXPERIMENT_NAME,
        "best_epoch": best_epoch,
        "best_validation_dice_at_threshold_0_50": best_val_dice,
        "epochs_completed": len(history),
        "training_time_seconds": total_seconds,
        "training_time_hours": total_seconds / 3600.0,
        "best_checkpoint": str(CHECKPOINT_DIR / "best_model.pth"),
        "last_checkpoint": str(CHECKPOINT_DIR / "last_model.pth"),
        "config": checkpoint_metadata(),
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 72)
    print("EXPERIMENT 6 TRAINING COMPLETED")
    print("Best epoch:", best_epoch)
    print("Best validation Dice:", f"{best_val_dice:.4f}")
    print(f"Training duration: {total_seconds / 3600.0:.3f} hours")
    print("Best checkpoint:", CHECKPOINT_DIR / "best_model.pth")
    print("Training summary:", SUMMARY_JSON)
    print("=" * 72)


if __name__ == "__main__":
    main()
