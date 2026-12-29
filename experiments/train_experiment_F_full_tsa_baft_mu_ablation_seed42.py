import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader


# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

def find_project_root():
    """Find the project directory containing U-KAN and the data package."""
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (
            (candidate / "third_party" / "U-KAN" / "Seg_UKAN").is_dir()
            and (candidate / "data" / "ukan_arcade_dataset.py").is_file()
        ):
            return candidate
    raise FileNotFoundError(
        "Could not find project root. Put this script inside your project "
        "or one of its subfolders. Expected third_party/U-KAN/Seg_UKAN "
        "and data/ukan_arcade_dataset.py."
    )


PROJECT_ROOT = find_project_root()
UKAN_SOURCE = PROJECT_ROOT / "third_party" / "U-KAN" / "Seg_UKAN"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(UKAN_SOURCE) not in sys.path:
    sys.path.insert(0, str(UKAN_SOURCE))

from archs import UKAN
from kan import KANLinear
from data.ukan_arcade_dataset import ARCADEUKANDataset


# ============================================================
# 2. SHARED EXPERIMENT SETTINGS
# ============================================================

SEED = 42
MU_VALUES = [2.0]
IMAGE_SIZE = 512
INPUT_CHANNELS = 1
NUM_CLASSES = 1
EMBED_DIMS = [128, 160, 256]
NO_KAN = False
DEEP_SUPERVISION = False

EPOCHS = 500
BATCH_SIZE = 1
NUM_WORKERS = 0

LEARNING_RATE = 1e-4
KAN_LEARNING_RATE = 1e-2
WEIGHT_DECAY = 1e-4
KAN_WEIGHT_DECAY = 1e-4

MIN_LR = 1e-5
EARLY_STOPPING_PATIENCE = 50
THRESHOLD = 0.50

FOCAL_TVERSKY_ALPHA = 0.7
FOCAL_TVERSKY_BETA = 0.3
FOCAL_TVERSKY_GAMMA = 4.0 / 3.0
FOCAL_TVERSKY_SMOOTH = 1e-6

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_ROOT = PROJECT_ROOT / "results" / "experiment_F_full_tsa_baft"

# A: Vanilla U-KAN
# B: TSA without Pinch-Gradient, MLP gate
# C: TSA with Pinch-Gradient, MLP gate
# D: TSA without Pinch-Gradient, KAN gate
# E: Full TSA: Pinch-Gradient + KAN gate
EXPERIMENTS = {
    "F": {
        "name": "F_Full_TSA_BA_FT",
        "use_tsa": True,
        "use_pinch_gradient": True,
        "gate_type": "kan",
    },
}


# ============================================================
# 3. FOCAL-TVERSKY LOSS (IDENTICAL FOR A-E)
# ============================================================

def morphological_gradient(x, kernel_size=3):
    """Differentiable max-minus-min morphological gradient."""
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"Expected (B,1,H,W), got {tuple(x.shape)}")
    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be odd")
    padding = kernel_size // 2
    dilated = F.max_pool2d(x, kernel_size, stride=1, padding=padding)
    eroded = -F.max_pool2d(-x, kernel_size, stride=1, padding=padding)
    return (dilated - eroded).clamp_min(0.0)


class BoundaryAwareFocalTverskyLoss(nn.Module):
    """BA-FT = (1 - weighted_Tversky)^gamma + mu * soft_edge_Dice_loss."""
    def __init__(self, alpha=0.7, beta=0.3, gamma=4.0/3.0,
                 boundary_lambda=4.0, mu=1.0, kernel_size=3, smooth=1e-6):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.boundary_lambda = float(boundary_lambda)
        self.mu = float(mu)
        self.kernel_size = int(kernel_size)
        self.smooth = float(smooth)
        if self.kernel_size < 1 or self.kernel_size % 2 != 1:
            raise ValueError("kernel_size must be a positive odd integer")

    def forward(self, logits, targets):
        if logits.shape != targets.shape:
            raise ValueError(f"Shape mismatch: {logits.shape} vs {targets.shape}")
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError("Expected binary segmentation tensors (B,1,H,W)")
        probs = torch.sigmoid(logits)
        targets = targets.to(dtype=probs.dtype)
        boundary_gt = morphological_gradient(targets, self.kernel_size)
        boundary_pred = morphological_gradient(probs, self.kernel_size)
        weights = 1.0 + self.boundary_lambda * boundary_gt
        dims = (1, 2, 3)
        tp = (weights * targets * probs).sum(dim=dims)
        fn = (weights * targets * (1.0 - probs)).sum(dim=dims)
        fp = (weights * (1.0 - targets) * probs).sum(dim=dims)
        ti = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        focal_tversky = torch.pow((1.0 - ti).clamp_min(0.0), self.gamma)
        edge_intersection = (boundary_pred * boundary_gt).sum(dim=dims)
        edge_denominator = boundary_pred.square().sum(dim=dims) + boundary_gt.square().sum(dim=dims)
        edge_dice = (2.0 * edge_intersection + self.smooth) / (edge_denominator + self.smooth)
        edge_loss = 1.0 - edge_dice
        loss = focal_tversky + self.mu * edge_loss
        if not torch.isfinite(loss).all():
            raise RuntimeError("Non-finite BA-FT loss")
        return loss.mean()


# ============================================================
# 4. REPRODUCIBILITY AND DATA
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_dataloaders(seed):
    train_dataset = ARCADEUKANDataset(
        split="train",
        image_size=IMAGE_SIZE,
    )
    val_dataset = ARCADEUKANDataset(
        split="val",
        image_size=IMAGE_SIZE,
    )

    # A fresh generator with the same seed gives each experiment the
    # same training-sample shuffle sequence.
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    print(f"Train images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print("Test images are not used during training or model selection.")

    return train_loader, val_loader


# ============================================================
# 5. MODEL AND OPTIMIZER
# ============================================================

def build_model(experiment):
    model = UKAN(
        num_classes=NUM_CLASSES,
        input_channels=INPUT_CHANNELS,
        deep_supervision=DEEP_SUPERVISION,
        img_size=IMAGE_SIZE,
        in_chans=INPUT_CHANNELS,
        embed_dims=EMBED_DIMS,
        no_kan=NO_KAN,
        use_strip_attention=False,
        use_tsa=experiment["use_tsa"],
        tsa_use_pinch_gradient=experiment["use_pinch_gradient"],
        tsa_gate_type=experiment["gate_type"],
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    if experiment["use_tsa"]:
        tsa_params = sum(p.numel() for p in model.tsa.parameters())
        print(f"TSA parameters: {tsa_params:,}")

    return model


def create_optimizer(model):
    # Find all KANLinear parameters, including U-KAN's KAN blocks and
    # the optional KAN gate inside TSA.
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
            "Unexpected optimizer grouping: both KAN and ordinary "
            "trainable parameter groups should be non-empty."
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
    optimizer_ids = [
        id(p)
        for group in optimizer.param_groups
        for p in group["params"]
    ]
    assert len(optimizer_ids) == len(set(optimizer_ids)), (
        "Duplicate optimizer parameters detected."
    )
    assert set(optimizer_ids) == all_trainable_ids, (
        "Some trainable parameters are missing from the optimizer."
    )

    print(
        "KAN parameters:",
        f"{sum(p.numel() for p in kan_parameters):,}",
    )
    print(
        "Other parameters:",
        f"{sum(p.numel() for p in other_parameters):,}",
    )
    print("Optimizer parameter coverage: PASSED")
    return optimizer


# ============================================================
# 6. METRICS
# ============================================================

def calculate_metrics(logits, targets):
    predictions = torch.sigmoid(logits) >= THRESHOLD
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
# 7. TRAIN AND VALIDATE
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
            raise RuntimeError(f"Non-finite training loss: {loss.item()}")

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
    keys = ("loss", "dice", "iou", "precision", "recall")
    totals = {key: 0.0 for key in keys}
    total_images = 0

    for images, masks in loader:
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, masks)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite validation loss: {loss.item()}")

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
# 8. SAVE RESULTS
# ============================================================

def save_checkpoint(path, model, optimizer, scheduler, epoch, best_dice,
                    experiment, seed, mu):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_dice": best_dice,
            "seed": seed,
            "experiment": experiment,
            "embed_dims": EMBED_DIMS,
            "image_size": IMAGE_SIZE,
            "threshold": THRESHOLD,
            "loss": "Boundary-Aware Focal-Tversky (BA-FT)",
            "loss_alpha": 0.7,
            "loss_beta": 0.3,
            "loss_gamma": 4.0 / 3.0,
            "boundary_lambda": 4.0,
            "edge_coefficient_mu": float(mu),
            "boundary_kernel_size": 3,
            "loss_smooth": 1e-6,
        },
        path,
    )


def save_history(history, output_dir):
    if not history:
        return
    csv_path = output_dir / "training_history.csv"
    json_path = output_dir / "training_history.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


# ============================================================
# 9. RUN ONE EXPERIMENT
# ============================================================

def run_experiment(experiment_id, seed, epochs, mu):
    experiment = EXPERIMENTS[experiment_id]
    experiment_name = experiment["name"]
    mu_label = f"mu_{mu:g}"
    output_dir = OUTPUT_ROOT / experiment_name / f"seed_{seed}" / mu_label
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 76)
    print(f"EXPERIMENT {experiment_id}: {experiment_name}")
    print("=" * 76)
    print(f"Seed: {seed}")
    print(f"Edge-loss coefficient (mu): {mu:g}")
    print(f"Device: {DEVICE}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
    print("Loss: Boundary-Aware Focal-Tversky (BA-FT)")
    print(f"TSA enabled: {experiment['use_tsa']}")
    print(f"Pinch-Gradient: {experiment['use_pinch_gradient'] if experiment['use_tsa'] else 'Not applicable'}")
    print(f"Gate: {experiment['gate_type'] if experiment['use_tsa'] else 'Not applicable'}")

    set_seed(seed)
    train_loader, val_loader = create_dataloaders(seed)
    model = build_model(experiment)
    criterion = BoundaryAwareFocalTverskyLoss(mu=mu).to(DEVICE)
    optimizer = create_optimizer(model)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=MIN_LR,
    )

    config = {
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "seed": seed,
        "dataset": "ARCADE Stenosis",
        "image_size": IMAGE_SIZE,
        "input_channels": INPUT_CHANNELS,
        "num_classes": NUM_CLASSES,
        "embed_dims": EMBED_DIMS,
        "no_kan": NO_KAN,
        "deep_supervision": DEEP_SUPERVISION,
        "epochs_max": epochs,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "learning_rate": LEARNING_RATE,
        "kan_learning_rate": KAN_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "kan_weight_decay": KAN_WEIGHT_DECAY,
        "loss": "Boundary-Aware Focal-Tversky (BA-FT)",
        "loss_alpha": 0.7,
        "loss_beta": 0.3,
        "loss_gamma": 4.0 / 3.0,
        "boundary_lambda": 4.0,
        "edge_coefficient_mu": float(mu),
        "boundary_kernel_size": 3,
        "loss_smooth": 1e-6,
        "optimizer": "Adam",
        "scheduler": "CosineAnnealingLR",
        "min_lr": MIN_LR,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "threshold": THRESHOLD,
        "use_tsa": experiment["use_tsa"],
        "use_pinch_gradient": experiment["use_pinch_gradient"],
        "gate_type": experiment["gate_type"],
        "device": str(DEVICE),
    }
    with (output_dir / "training_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    history = []
    best_val_dice = -1.0
    best_epoch = -1
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer
        )
        val_metrics = validate_one_epoch(model, val_loader, criterion)
        scheduler.step()

        ordinary_lr = optimizer.param_groups[0]["lr"]
        kan_lr = optimizer.param_groups[1]["lr"]
        epoch_seconds = time.time() - epoch_start

        print(
            f"\n[{experiment_id}] Epoch {epoch}/{epochs} | "
            f"Train loss {train_metrics['loss']:.4f} | "
            f"Train Dice {train_metrics['dice']:.4f} | "
            f"Val loss {val_metrics['loss']:.4f} | "
            f"Val Dice {val_metrics['dice']:.4f} | "
            f"Val IoU {val_metrics['iou']:.4f}"
        )
        print(
            f"Val precision {val_metrics['precision']:.4f} | "
            f"Val recall {val_metrics['recall']:.4f} | "
            f"LR {ordinary_lr:.7g} | KAN LR {kan_lr:.7g} | "
            f"{epoch_seconds:.1f}s"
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
            "learning_rate": ordinary_lr,
            "kan_learning_rate": kan_lr,
            "epoch_time_seconds": epoch_seconds,
        }
        history.append(record)
        save_history(history, output_dir)

        save_checkpoint(
            checkpoint_dir / "last_model.pth",
            model, optimizer, scheduler, epoch, best_val_dice,
            experiment, seed, mu,
        )

        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            best_epoch = epoch
            patience_counter = 0
            save_checkpoint(
                checkpoint_dir / "best_model.pth",
                model, optimizer, scheduler, epoch, best_val_dice,
                experiment, seed, mu,
            )
            print(f"BEST MODEL SAVED: epoch {best_epoch}, Dice {best_val_dice:.4f}")
        else:
            patience_counter += 1
            print(
                f"No validation Dice improvement: "
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}"
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered.")
            break

    total_seconds = time.time() - start_time
    summary = {
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "seed": seed,
        "edge_coefficient_mu": float(mu),
        "best_epoch": best_epoch,
        "best_validation_dice": best_val_dice,
        "epochs_completed": len(history),
        "training_time_seconds": total_seconds,
        "training_time_hours": total_seconds / 3600.0,
        "best_checkpoint": str(checkpoint_dir / "best_model.pth"),
    }
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "-" * 76)
    print(f"FINISHED {experiment_name} (mu={mu:g})")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation Dice: {best_val_dice:.4f}")
    print(f"Duration: {total_seconds / 3600.0:.2f} hours")
    print(f"Results: {output_dir}")
    print("-" * 76)


# ============================================================
# 10. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Experiment F: Full TSA + BA-FT mu ablation."
    )
    parser.add_argument(
        "--experiment",
        choices=["F"],
        required=True,
        help="Run Experiment F only.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--mu-values", type=float, nargs="+", default=MU_VALUES,
        help="One or more edge-loss coefficients to run (default: 0 0.25 0.5 1 2).",
    )
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if not args.mu_values or any(mu < 0 for mu in args.mu_values):
        raise ValueError("--mu-values must contain non-negative values.")
    if len(set(args.mu_values)) != len(args.mu_values):
        raise ValueError("--mu-values must not contain duplicates.")

    print("=" * 76)
    print("EXPERIMENT F: FULL TSA + BA-FT MU ABLATION")
    print("=" * 76)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"U-KAN source: {UKAN_SOURCE}")
    print(f"Device: {DEVICE}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Output root: {OUTPUT_ROOT}")

    selected = list(EXPERIMENTS.keys()) if args.experiment == "all" else [args.experiment]
    print(f"Seed: {args.seed}")
    print(f"Mu values: {args.mu_values}")
    for experiment_id in selected:
        for mu in args.mu_values:
            run_experiment(experiment_id, args.seed, args.epochs, mu)

    print("\nSelected experiment(s) completed.")


if __name__ == "__main__":
    main()
