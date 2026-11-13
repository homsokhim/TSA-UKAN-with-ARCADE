
import cv2
import torch
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset, DataLoader


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "stenosis_binary_segmentation"
)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 512

SUPPORTED_EXTENSIONS = [
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp"
]


# ============================================================
# ARCADE U-KAN DATASET
# ============================================================

class ARCADEUKANDataset(Dataset):

    def __init__(
        self,
        split="train",
        dataset_root=DATASET_ROOT,
        image_size=IMAGE_SIZE
    ):

        self.split = split
        self.dataset_root = Path(dataset_root)
        self.image_size = image_size

        if split not in ["train", "val", "test"]:
            raise ValueError(
                "Split must be train, val, or test."
            )

        self.image_dir = (
            self.dataset_root
            / split
            / "images"
        )

        self.mask_dir = (
            self.dataset_root
            / split
            / "binary_masks"
        )

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found: {self.image_dir}"
            )

        if not self.mask_dir.exists():
            raise FileNotFoundError(
                f"Mask directory not found: {self.mask_dir}"
            )

        # Collect image files
        self.image_paths = sorted([
            path
            for path in self.image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ])

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"No images found in {self.image_dir}"
            )

        # Match every image with its binary mask
        self.samples = []

        missing_masks = []

        for image_path in self.image_paths:

            mask_path = self.mask_dir / (
                image_path.stem + ".png"
            )

            if not mask_path.exists():

                missing_masks.append(image_path.name)

            else:

                self.samples.append(
                    (image_path, mask_path)
                )

        if missing_masks:

            raise FileNotFoundError(
                f"{len(missing_masks)} masks are missing. "
                f"Examples: {missing_masks[:5]}"
            )

        print(
            f"{split.upper()} dataset loaded: "
            f"{len(self.samples)} images"
        )

    # --------------------------------------------------------
    # Dataset length
    # --------------------------------------------------------

    def __len__(self):

        return len(self.samples)

    # --------------------------------------------------------
    # Load one image and mask
    # --------------------------------------------------------

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        # Load grayscale image
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise RuntimeError(
                f"Cannot read image: {image_path}"
            )

        # Load binary mask
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            raise RuntimeError(
                f"Cannot read mask: {mask_path}"
            )

        # Check original image and mask dimensions
        if image.shape != mask.shape:

            raise ValueError(
                f"Image and mask dimensions do not match: "
                f"{image_path.name} "
                f"{image.shape} vs {mask.shape}"
            )

        # Resize only if necessary
        if image.shape != (
            self.image_size,
            self.image_size
        ):

            image = cv2.resize(
                image,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_LINEAR
            )

            mask = cv2.resize(
                mask,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_NEAREST
            )

        # Normalize image to [0, 1]
        image = image.astype(np.float32) / 255.0

        # Convert mask to binary values: 0 or 1
        mask = (mask > 0).astype(np.float32)

        # Add channel dimension
        image = np.expand_dims(image, axis=0)
        mask = np.expand_dims(mask, axis=0)

        # Convert to PyTorch tensors
        image = torch.from_numpy(
            image.copy()
        ).float()

        mask = torch.from_numpy(
            mask.copy()
        ).float()

        return image, mask


# ============================================================
# CREATE DATALOADERS
# ============================================================

def create_ukan_dataloaders(
    batch_size=1,
    num_workers=0
):

    train_dataset = ARCADEUKANDataset(
        split="train"
    )

    val_dataset = ARCADEUKANDataset(
        split="val"
    )

    test_dataset = ARCADEUKANDataset(
        split="test"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )


# ============================================================
# TEST DATASET LOADER
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("ARCADE U-KAN DATASET TEST")
    print("=" * 65)

    train_loader, val_loader, test_loader = (
        create_ukan_dataloaders(
            batch_size=1,
            num_workers=0
        )
    )

    # Test one training batch
    images, masks = next(iter(train_loader))

    print("\nTRAIN BATCH CHECK")

    print("Image shape:", tuple(images.shape))
    print("Mask shape:", tuple(masks.shape))

    print(
        "Image min/max:",
        images.min().item(),
        images.max().item()
    )

    print(
        "Mask unique values:",
        torch.unique(masks).tolist()
    )

    print("\nDATASET SUMMARY")

    print("Train images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Test images:", len(test_loader.dataset))

    assert images.shape == (1, 1, 512, 512)
    assert masks.shape == (1, 1, 512, 512)

    assert images.min() >= 0
    assert images.max() <= 1

    assert set(torch.unique(masks).tolist()).issubset(
        {0.0, 1.0}
    )

    print("\n" + "=" * 65)
    print("DATASET TEST PASSED")
    print("=" * 65)
