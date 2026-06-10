"""
Dataset classes and DataLoader builder.

Supports:
- RotationExpandedDataset: 4x augmentation via 0/90/180/270° rotation (train)
- ImageFolderWithIndices: standard dataset returning (image, label, index, path)
- build_dataloader(): factory for train / val / test loaders
"""
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from typing import Optional

from config import (
    DATASET_ROOT, TEST_DATASET_ROOT,
    IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS, PIN_MEMORY,
)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def build_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Standard pipeline: Resize → Tensor → ImageNet-normalize."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ---------------------------------------------------------------------------
# Dataset classes
# ---------------------------------------------------------------------------

class RotationExpandedDataset(torch.utils.data.Dataset):
    """
    Wraps an ImageFolder and expands it 4× by applying
    0°, 90°, 180°, 270° rotations — used for training only.
    Returns: (image_tensor, label, original_index, path)
    """

    def __init__(self, base_dataset, indices=None, transform=None):
        self.base_dataset = base_dataset
        self.indices = indices if indices is not None else list(range(len(base_dataset)))
        self.transform = transform
        self.class_to_idx = getattr(base_dataset, "class_to_idx", {})

    def __len__(self):
        return len(self.indices) * 4

    def __getitem__(self, index):
        subset_index = index // 4
        rotation_type = index % 4
        original_index = self.indices[subset_index]
        path, target = self.base_dataset.samples[original_index]
        sample = self.base_dataset.loader(path)

        if rotation_type == 1:
            sample = TF.rotate(sample, 90)
        elif rotation_type == 2:
            sample = TF.rotate(sample, 180)
        elif rotation_type == 3:
            sample = TF.rotate(sample, 270)

        if self.transform is not None:
            sample = self.transform(sample)
        return sample, target, original_index, path


class ImageFolderWithIndices(torch.utils.data.Dataset):
    """
    Wraps an ImageFolder and returns original index and path alongside
    image and label. Used for val and test (no rotation augmentation).
    Returns: (image_tensor, label, original_index, path)
    """

    def __init__(self, base_dataset, indices=None, transform=None):
        self.base_dataset = base_dataset
        self.indices = indices if indices is not None else list(range(len(base_dataset)))
        self.transform = transform
        self.class_to_idx = getattr(base_dataset, "class_to_idx", {})

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original_index = self.indices[index]
        path, target = self.base_dataset.samples[original_index]
        sample = self.base_dataset.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, target, original_index, path


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def build_dataloader(
    mode: str,
    indices=None,
    image_size: int = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
):
    """
    Build a DataLoader for the given mode.

    Args:
        mode: "train" | "val" | "test"
        indices: Optional subset indices (for train/val splits)
        image_size: Resize target (default: IMAGE_SIZE from config)
        batch_size: Loader batch size
        num_workers: DataLoader workers

    Returns:
        (DataLoader, idx_to_class dict)
    """
    transform = build_transforms(image_size)

    if mode in ("train", "val"):
        base_dataset = ImageFolder(str(DATASET_ROOT))
        if mode == "train":
            n = len(indices) if indices is not None else len(base_dataset)
            print(f"[DataLoader] 4× expanded train dataset ({n} original images → {n * 4} augmented)")
            dataset = RotationExpandedDataset(base_dataset, indices, transform=transform)
        else:
            n = len(indices) if indices is not None else len(base_dataset)
            print(f"[DataLoader] Standard val dataset ({n} images)")
            dataset = ImageFolderWithIndices(base_dataset, indices, transform=transform)

    elif mode == "test":
        base_dataset = ImageFolder(str(TEST_DATASET_ROOT))
        dataset = ImageFolderWithIndices(base_dataset, indices, transform=transform)

    else:
        raise ValueError(f"Unknown mode: {mode!r}. Expected 'train', 'val', or 'test'.")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
    )
    idx_to_class = {idx: cls for cls, idx in dataset.class_to_idx.items()}
    return loader, idx_to_class
