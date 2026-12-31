"""Unit tests for Lab 2 core pipeline (src/data.py and src/engine.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

LAB02_DIR = Path(__file__).resolve().parents[1]
if str(LAB02_DIR) not in sys.path:
    sys.path.insert(0, str(LAB02_DIR))

from src.data import _stratified_split_indices, get_transforms, unnormalize
from src.engine import (
    count_parameters,
    evaluate,
    fit,
    load_model,
    sanity_overfit_one_batch,
    save_model,
    set_seed,
)


def test_transforms_separate_augmentation() -> None:
    """Validation/test transforms must not contain random augmentation."""
    train_tf, eval_tf = get_transforms(img_size=128)
    train_names = [type(t).__name__ for t in train_tf.transforms]
    eval_names = [type(t).__name__ for t in eval_tf.transforms]

    assert "RandomHorizontalFlip" in train_names
    assert "RandomHorizontalFlip" not in eval_names
    assert "Resize" in eval_names
    assert "Normalize" in eval_names


def test_stratified_split_disjoint_and_balanced() -> None:
    """Train and validation splits must be disjoint, deterministic, and class-balanced."""
    targets = [c for c in range(10) for _ in range(100)]
    train_idx_1, val_idx_1 = _stratified_split_indices(targets, val_size=100, seed=42)
    train_idx_2, val_idx_2 = _stratified_split_indices(targets, val_size=100, seed=42)

    assert train_idx_1 == train_idx_2
    assert val_idx_1 == val_idx_2
    assert len(train_idx_1) == 900
    assert len(val_idx_1) == 100
    assert set(train_idx_1).isdisjoint(set(val_idx_1))

    # Each of the 10 classes should have exactly 10 validation samples
    val_labels = [targets[i] for i in val_idx_1]
    for c in range(10):
        assert val_labels.count(c) == 10


def test_unnormalize_range() -> None:
    """Unnormalized image tensors should stay bounded in [0, 1]."""
    sample = torch.zeros(3, 32, 32)
    restored = unnormalize(sample)
    assert restored.shape == (3, 32, 32)
    assert float(restored.min()) >= 0.0
    assert float(restored.max()) <= 1.0


def test_sanity_overfit_one_batch_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """1-batch sanity overfit must reduce loss; save/load must preserve predictions."""
    set_seed(42)
    device = torch.device("cpu")

    x = torch.randn(16, 12)
    y = torch.randint(0, 4, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)

    model = nn.Sequential(
        nn.Linear(12, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )
    total, trainable = count_parameters(model)
    assert total == trainable and total > 0

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    result = sanity_overfit_one_batch(
        model=model,
        train_dataloader=loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_samples=8,
        num_steps=50,
        loss_threshold=0.1,
        log_every=25,
    )
    assert result["passed"] is True
    assert result["final_loss"] < result["initial_loss"]

    ckpt_path = tmp_path / "best_test_model.pth"
    history = fit(
        model=model,
        train_dataloader=loader,
        val_dataloader=loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_epochs=2,
        save_path=ckpt_path,
    )
    assert ckpt_path.exists()
    assert len(history["train_loss"]) == 2

    loss_before, acc_before = evaluate(model, loader, criterion, device)

    reloaded = nn.Sequential(
        nn.Linear(12, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )
    load_model(reloaded, ckpt_path, device)
    loss_after, acc_after = evaluate(reloaded, loader, criterion, device)

    assert abs(loss_before - loss_after) < 1e-6
    assert abs(acc_before - acc_after) < 1e-6
