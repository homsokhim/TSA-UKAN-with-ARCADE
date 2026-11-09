
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class ArcadeStenosisDataset(Dataset):

    def __init__(self, root_dir, split):

        self.root_dir = Path(root_dir)
        self.split = split

        self.image_dir = (
            self.root_dir / split / "images"
        )

        self.mask_dir = (
            self.root_dir / split / "binary_masks"
        )

        if not self.image_dir.exists():
            raise FileNotFoundError(self.image_dir)

        if not self.mask_dir.exists():
            raise FileNotFoundError(self.mask_dir)

        self.image_paths = sorted(
            self.image_dir.glob("*.png")
        )

        self.mask_paths = sorted(
            self.mask_dir.glob("*.png")
        )

        image_names = {
            path.name for path in self.image_paths
        }

        mask_names = {
            path.name for path in self.mask_paths
        }

        if image_names != mask_names:
            raise ValueError(
                f"Image-mask filenames do not match: {split}"
            )

        self.image_paths = sorted(
            self.image_paths,
            key=lambda p: p.name
        )

        self.mask_paths = sorted(
            self.mask_paths,
            key=lambda p: p.name
        )

        print(
            f"{split}: {len(self.image_paths)} image-mask pairs loaded"
        )

    def __len__(self):

        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]
        mask_path = self.mask_paths[index]

        # Load grayscale image
        image = Image.open(
            image_path
        ).convert("L")

        # Load binary mask
        mask = Image.open(
            mask_path
        ).convert("L")

        image_array = np.asarray(
            image,
            dtype=np.float32
        ).copy()

        mask_array = np.asarray(
            mask,
            dtype=np.float32
        ).copy()

        # Normalize image: 0-255 -> 0-1
        image_array /= 255.0

        # Convert mask: 0/255 -> 0/1
        mask_array = (mask_array > 127).astype(
            np.float32
        )

        # Add channel dimension: H,W -> 1,H,W
        image_tensor = torch.from_numpy(
            image_array
        ).unsqueeze(0)

        mask_tensor = torch.from_numpy(
            mask_array
        ).unsqueeze(0)

        return image_tensor, mask_tensor


def create_dataloaders(
    dataset_root,
    batch_size=2,
    num_workers=0
):

    train_dataset = ArcadeStenosisDataset(
        dataset_root, "train"
    )

    val_dataset = ArcadeStenosisDataset(
        dataset_root, "val"
    )

    test_dataset = ArcadeStenosisDataset(
        dataset_root, "test"
    )

    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )

    return train_loader, val_loader, test_loader
