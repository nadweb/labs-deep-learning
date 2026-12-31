"""Core training, validation, sanity-check, and checkpoint engine for Lab 2.

Directly follows Chapter 3 slides:
- Training loop 6 steps (Slides 8-9)
- Validation loop with model.eval() and torch.no_grad() (Slides 10-11)
- Save and load model state_dict (Slide 12)
- Optional TensorBoard SummaryWriter logging (Slides 13-15)
- GPU device placement (Slide 19)
- Optional Early Stopping (Chapter 4, Slides 20-21)
"""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU (Chapter 3, Slide 19)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params) for verifying freeze/fine-tune setups."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def train_one_epoch(
    model: nn.Module,
    train_dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one training epoch following the 6 steps in Chapter 3, Slides 8-9.

    Returns:
        (avg_loss, accuracy_percent)
    """
    model.train()
    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for data, labels in train_dataloader:
        # 1. Move data to device (GPU if available, otherwise CPU)
        data = data.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # 2. Zero gradients (important before each batch)
        optimizer.zero_grad()

        # 3. Forward pass: compute model outputs
        outputs = model(data)

        # 4. Calculate loss
        loss = criterion(outputs, labels)

        # 5. Backward pass: compute gradients
        loss.backward()

        # 6. Optimization step: update weights
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        _, predicted_labels = torch.max(outputs.data, 1)
        total_samples += batch_size
        correct_predictions += (predicted_labels == labels).sum().item()

    avg_loss = total_loss / total_samples
    accuracy = 100.0 * correct_predictions / total_samples
    return avg_loss, accuracy


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model on validation or test set (Chapter 3, Slides 10-11).

    Returns:
        (avg_loss, accuracy_percent)
    """
    model.eval()  # Set model to evaluation mode (important for BatchNorm, Dropout)
    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():  # Disable gradient calculations during evaluation
        for data, labels in dataloader:
            data = data.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(data)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            _, predicted_labels = torch.max(outputs.data, 1)
            total_samples += batch_size
            correct_predictions += (predicted_labels == labels).sum().item()

    avg_loss = total_loss / total_samples
    accuracy = 100.0 * correct_predictions / total_samples
    model.train()  # Switch model back to training mode after validation
    return avg_loss, accuracy


# Alias for readability when evaluating on test_loader
evaluate = validate


def sanity_overfit_one_batch(
    model: nn.Module,
    train_dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_samples: int = 8,
    num_steps: int = 40,
    loss_threshold: float = 0.15,
    log_every: int = 10,
) -> Dict[str, Any]:
    """1-Batch Sanity Overfit Gate before full training.

    Pulls a tiny mini-batch (default 8 samples) and optimizes repeatedly to
    verify tensor shapes, gradient flow, and loss reduction. Note: instantiate
    a fresh model afterwards before full training.
    """
    model.to(device)
    model.train()

    batch_data, batch_labels = next(iter(train_dataloader))
    data = batch_data[:num_samples].to(device)
    labels = batch_labels[:num_samples].to(device)

    losses = []
    final_acc = 0.0

    for step in range(1, num_steps + 1):
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        losses.append(loss_val)

        _, predicted = torch.max(outputs.data, 1)
        final_acc = 100.0 * (predicted == labels).sum().item() / labels.size(0)

        if step == 1 or step % log_every == 0 or step == num_steps:
            print(
                f"[SANITY] Step [{step:02d}/{num_steps}] | "
                f"Loss: {loss_val:.4f} | Batch Acc: {final_acc:.1f}%"
            )

    passed = (losses[-1] < losses[0]) and (losses[-1] <= loss_threshold or final_acc >= 95.0)
    status = "[PASS]" if passed else "[WARN]"
    print(
        f"{status} 1-Batch Overfit Gate: "
        f"initial_loss={losses[0]:.4f} -> final_loss={losses[-1]:.4f}, "
        f"final_acc={final_acc:.1f}%"
    )

    return {
        "input_shape": tuple(data.shape),
        "output_shape": tuple(outputs.shape),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "final_acc": final_acc,
        "losses": losses,
        "passed": passed,
    }


def save_model(model: nn.Module, save_path: str | Path) -> Path:
    """Save model state_dict to disk (Chapter 3, Slide 12)."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def load_model(
    model: nn.Module,
    load_path: str | Path,
    device: torch.device,
) -> nn.Module:
    """Load saved state_dict into an instantiated model and set eval mode (Slide 12)."""
    state_dict = torch.load(load_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def fit(
    model: nn.Module,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int = 5,
    save_path: Optional[str | Path] = None,
    writer: Optional[Any] = None,
    patience: Optional[int] = None,
) -> Dict[str, Any]:
    """Full training and validation loop with best-checkpoint saving.

    Supports optional TensorBoard SummaryWriter logging (Chapter 3, Slide 14)
    and optional validation Early Stopping (Chapter 4, Slides 20-21).
    Restores the best validation weights onto `model` before returning.
    """
    model.to(device)
    history: Dict[str, Any] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_time": [],
        "best_val_acc": 0.0,
        "best_val_loss": float("inf"),
        "best_epoch": 0,
    }

    best_model_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        start_time = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model=model,
            train_dataloader=train_dataloader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_acc = validate(
            model=model,
            dataloader=val_dataloader,
            criterion=criterion,
            device=device,
        )

        elapsed = time.perf_counter() - start_time
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_time"].append(elapsed)

        if writer is not None:
            writer.add_scalar("Loss/train", train_loss, epoch + 1)
            writer.add_scalar("Loss/val", val_loss, epoch + 1)
            writer.add_scalar("Accuracy/train", train_acc, epoch + 1)
            writer.add_scalar("Accuracy/val", val_acc, epoch + 1)
            writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch + 1)

        improved = val_acc > history["best_val_acc"]
        if improved:
            history["best_val_acc"] = val_acc
            history["best_val_loss"] = val_loss
            history["best_epoch"] = epoch + 1
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            if save_path is not None:
                save_model(model, save_path)
            marker = " [BEST]"
        else:
            epochs_no_improve += 1
            marker = ""

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"Time: {elapsed:.1f}s{marker}"
        )

        if patience is not None and epochs_no_improve >= patience:
            print(f"[INFO] Early stopping triggered after {epoch + 1} epochs.")
            break

    # Restore best checkpoint weights onto the model
    model.load_state_dict(best_model_state)
    return history
