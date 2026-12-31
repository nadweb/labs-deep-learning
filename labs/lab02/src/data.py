"""Data loading and leak-free preprocessing pipeline for CIFAR-10 (Lab 2).

Follows Chapter 3 (Slides 4-5, 24) and Chapter 4 (Slides 16-19) of the course slides:
- Uses torchvision.datasets.CIFAR10, torchvision.transforms, and DataLoader.
- Keeps separate train_transform (with augmentation) and eval_transform (no augmentation)
  so Validation and Test sets never leak training augmentation.
- Locks Train/Validation split deterministically with stratified sampling per class.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Build separate preprocessing transforms for training and evaluation.

    Args:
        img_size: Target spatial resolution (H = W). ImageNet pre-trained
            models (ResNet, VGG, DenseNet) expect 224x224 by default.

    Returns:
        Tuple of (train_transform, eval_transform).
    """
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    return train_transform, eval_transform


def _stratified_split_indices(
    targets: List[int],
    val_size: int,
    seed: int,
) -> Tuple[List[int], List[int]]:
    """Split sample indices into disjoint train and validation lists per class."""
    total = len(targets)
    if not (0 < val_size < total):
        raise ValueError(f"val_size must be in (0, {total}), got {val_size}")

    class_to_indices = defaultdict(list)
    for idx, label in enumerate(targets):
        class_to_indices[int(label)].append(idx)

    num_classes = len(class_to_indices)
    val_per_class = val_size // num_classes
    remainder = val_size % num_classes

    generator = torch.Generator().manual_seed(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []

    for class_rank, class_id in enumerate(sorted(class_to_indices.keys())):
        idx_list = class_to_indices[class_id]
        perm = torch.randperm(len(idx_list), generator=generator).tolist()
        shuffled = [idx_list[i] for i in perm]

        n_val = val_per_class + (1 if class_rank < remainder else 0)
        val_indices.extend(shuffled[:n_val])
        train_indices.extend(shuffled[n_val:])

    return train_indices, val_indices


def get_dataloaders(
    data_dir: str | Path = "./data",
    img_size: int = 224,
    batch_size: int = 64,
    val_size: int = 5000,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Load CIFAR-10 and return leak-free train, validation, and test DataLoaders.

    Two separate CIFAR10 instances are created for train=True so the training
    Subset applies data augmentation while the validation Subset uses clean
    evaluation transforms only.

    Args:
        data_dir: Directory where CIFAR-10 files are stored/downloaded.
        img_size: Target image height and width after Resize.
        batch_size: Mini-batch size for DataLoaders.
        val_size: Number of samples held out from the 50,000 training images.
        seed: Random seed locking the Train/Validation split.
        num_workers: Worker processes for DataLoader (use 0 on Windows notebooks
            if multiprocessing causes overhead).
        pin_memory: Pin host memory for faster GPU transfer when CUDA is used.

    Returns:
        (train_loader, val_loader, test_loader, class_names)
    """
    data_path = str(data_dir)
    train_transform, eval_transform = get_transforms(img_size=img_size)

    # Load two dataset views so train augmentation never leaks into validation
    full_train_aug = torchvision.datasets.CIFAR10(
        root=data_path,
        train=True,
        download=True,
        transform=train_transform,
    )
    full_train_eval = torchvision.datasets.CIFAR10(
        root=data_path,
        train=True,
        download=False,
        transform=eval_transform,
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_path,
        train=False,
        download=True,
        transform=eval_transform,
    )

    train_indices, val_indices = _stratified_split_indices(
        targets=full_train_aug.targets,
        val_size=val_size,
        seed=seed,
    )

    train_dataset = Subset(full_train_aug, train_indices)
    val_dataset = Subset(full_train_eval, val_indices)

    use_pin_memory = pin_memory and torch.cuda.is_available()
    use_persistent = num_workers > 0
    loader_generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent,
    )

    return train_loader, val_loader, test_loader, list(test_dataset.classes)


def unnormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Invert ImageNet normalization for visualizing image tensors in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(-1, 1, 1)
    if tensor.ndim == 4:
        mean = mean.unsqueeze(0)
        std = std.unsqueeze(0)
    return torch.clamp(tensor * std + mean, 0.0, 1.0)
