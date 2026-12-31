"""Run Lab 2 Baseline ResNet-18 experiments (Freeze vs Fine-tune layer4 + fc).

Directly follows Chapter 3 slides (Slides 5, 8-12, 19-21, 23-24) using
multi-worker DataLoader (safe on Windows under __main__) to keep the GPU fed.
Supports running scenarios independently (--scenario freeze | finetune | all)
so results persist cleanly after each scenario.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.tensorboard import SummaryWriter

LAB02_DIR = Path(__file__).resolve().parent
if str(LAB02_DIR) not in sys.path:
    sys.path.insert(0, str(LAB02_DIR))

from src.data import get_dataloaders
from src.engine import (
    count_parameters,
    evaluate,
    fit,
    get_device,
    load_model,
    sanity_overfit_one_batch,
    set_seed,
)


def build_resnet18_freeze(num_classes: int = 10) -> nn.Module:
    """Transfer Learning: freeze all backbone layers, train fc only (Slide 20)."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model


def build_resnet18_finetune(num_classes: int = 10) -> nn.Module:
    """Fine-tuning: unfreeze layer4 and replace fc (Slide 21)."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = True
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model


def save_comparison_figure(summary: dict, fig_path: Path) -> None:
    """Plot and save Train/Val Loss and Accuracy curves for Freeze vs Fine-tune."""
    fr = summary["experiments"]["freeze"]
    ft = summary["experiments"]["finetune"]
    epochs = range(1, len(fr["history"]["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, fr["history"]["train_loss"], "o--", label="Freeze Train Loss")
    axes[0].plot(epochs, fr["history"]["val_loss"], "o-", label="Freeze Val Loss")
    axes[0].plot(epochs, ft["history"]["train_loss"], "s--", label="Fine-tune Train Loss")
    axes[0].plot(epochs, ft["history"]["val_loss"], "s-", label="Fine-tune Val Loss")
    axes[0].set_title("ResNet-18 Baseline: Loss (CIFAR-10, 128x128)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, fr["history"]["train_acc"], "o--", label="Freeze Train Acc")
    axes[1].plot(epochs, fr["history"]["val_acc"], "o-", label="Freeze Val Acc")
    axes[1].plot(epochs, ft["history"]["train_acc"], "s--", label="Fine-tune Train Acc")
    axes[1].plot(epochs, ft["history"]["val_acc"], "s-", label="Fine-tune Val Acc")
    axes[1].set_title("ResNet-18 Baseline: Accuracy (CIFAR-10, 128x128)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lab 2 ResNet-18 Baseline.")
    parser.add_argument(
        "--scenario",
        choices=["freeze", "finetune", "all"],
        default="all",
        help="Which scenario to execute.",
    )
    args = parser.parse_args()

    seed = 42
    img_size = 128
    batch_size = 64
    num_epochs = 5
    lr = 0.001
    momentum = 0.9
    num_workers = 2

    summary_path = LAB02_DIR / "results" / "baseline_resnet18_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {"config": {}, "sanity_overfit": {}, "experiments": {}}

    set_seed(seed)
    device = get_device()
    print(f"[INFO] PyTorch: {torch.__version__} | Device: {device}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    summary["config"] = {
        "seed": seed,
        "img_size": img_size,
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "num_workers": num_workers,
        "optimizer": "SGD",
        "lr": lr,
        "momentum": momentum,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }

    train_loader, val_loader, test_loader, class_names = get_dataloaders(
        data_dir=LAB02_DIR / "data",
        img_size=img_size,
        batch_size=batch_size,
        val_size=5000,
        seed=seed,
        num_workers=num_workers,
    )
    print(
        f"[INFO] Train: {len(train_loader.dataset)} | "
        f"Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)} | "
        f"Classes: {len(class_names)}"
    )

    criterion = nn.CrossEntropyLoss()

    # 1. Run 1-Batch Sanity Overfit Gate if not yet recorded
    if not summary.get("sanity_overfit", {}).get("passed", False):
        print("\n[INFO] === 1-BATCH SANITY OVERFIT GATE ===")
        set_seed(seed)
        sanity_model = build_resnet18_finetune(num_classes=10)
        sanity_optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, sanity_model.parameters()),
            lr=1e-3,
        )
        sanity_result = sanity_overfit_one_batch(
            model=sanity_model,
            train_dataloader=train_loader,
            criterion=criterion,
            optimizer=sanity_optimizer,
            device=device,
            num_samples=8,
            num_steps=40,
        )
        assert sanity_result["passed"], "1-Batch Sanity Overfit Gate failed!"
        summary["sanity_overfit"] = {
            "initial_loss": sanity_result["initial_loss"],
            "final_loss": sanity_result["final_loss"],
            "final_acc": sanity_result["final_acc"],
            "passed": sanity_result["passed"],
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        del sanity_model, sanity_optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Scenario 1: Transfer Learning (Freeze all backbone, train fc only)
    if args.scenario in ("freeze", "all"):
        print("\n[INFO] === SCENARIO 1: RESNET-18 FREEZE (FC ONLY) ===")
        set_seed(seed)
        model_freeze = build_resnet18_freeze(num_classes=10)
        total_fr, trainable_fr = count_parameters(model_freeze)
        print(f"[INFO] Freeze params: {trainable_fr:,} / {total_fr:,} trainable")

        optimizer_freeze = optim.SGD(model_freeze.fc.parameters(), lr=lr, momentum=momentum)
        ckpt_freeze = LAB02_DIR / "checkpoints" / "resnet18_freeze_best.pth"
        writer_freeze = SummaryWriter(
            log_dir=str(LAB02_DIR / "runs" / f"resnet18_freeze_lr{lr}_bs{batch_size}")
        )
        history_freeze = fit(
            model=model_freeze,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            criterion=criterion,
            optimizer=optimizer_freeze,
            device=device,
            num_epochs=num_epochs,
            save_path=ckpt_freeze,
            writer=writer_freeze,
        )
        writer_freeze.close()

        reloaded_freeze = load_model(build_resnet18_freeze(num_classes=10), ckpt_freeze, device)
        test_loss_freeze, test_acc_freeze = evaluate(reloaded_freeze, test_loader, criterion, device)
        print(f"[PASS] Freeze Test (reloaded): Loss={test_loss_freeze:.4f} | Acc={test_acc_freeze:.2f}%")

        summary["experiments"]["freeze"] = {
            "total_params": total_fr,
            "trainable_params": trainable_fr,
            "avg_epoch_time_sec": sum(history_freeze["epoch_time"]) / len(history_freeze["epoch_time"]),
            "best_val_acc": history_freeze["best_val_acc"],
            "best_val_loss": history_freeze["best_val_loss"],
            "test_loss": test_loss_freeze,
            "test_acc": test_acc_freeze,
            "history": history_freeze,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[INFO] Saved Freeze results to {summary_path}")

        del model_freeze, reloaded_freeze, optimizer_freeze
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Scenario 2: Fine-tuning (Unfreeze layer4 + fc)
    if args.scenario in ("finetune", "all"):
        print("\n[INFO] === SCENARIO 2: RESNET-18 FINE-TUNE (LAYER4 + FC) ===")
        set_seed(seed)
        model_finetune = build_resnet18_finetune(num_classes=10)
        total_ft, trainable_ft = count_parameters(model_finetune)
        print(f"[INFO] Fine-tune params: {trainable_ft:,} / {total_ft:,} trainable")

        optimizer_finetune = optim.SGD(
            filter(lambda p: p.requires_grad, model_finetune.parameters()),
            lr=lr,
            momentum=momentum,
        )
        ckpt_finetune = LAB02_DIR / "checkpoints" / "resnet18_finetune_best.pth"
        writer_finetune = SummaryWriter(
            log_dir=str(LAB02_DIR / "runs" / f"resnet18_finetune_lr{lr}_bs{batch_size}")
        )
        history_finetune = fit(
            model=model_finetune,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            criterion=criterion,
            optimizer=optimizer_finetune,
            device=device,
            num_epochs=num_epochs,
            save_path=ckpt_finetune,
            writer=writer_finetune,
        )
        writer_finetune.close()

        reloaded_finetune = load_model(build_resnet18_finetune(num_classes=10), ckpt_finetune, device)
        test_loss_finetune, test_acc_finetune = evaluate(reloaded_finetune, test_loader, criterion, device)
        print(f"[PASS] Fine-tune Test (reloaded): Loss={test_loss_finetune:.4f} | Acc={test_acc_finetune:.2f}%")

        summary["experiments"]["finetune"] = {
            "total_params": total_ft,
            "trainable_params": trainable_ft,
            "avg_epoch_time_sec": sum(history_finetune["epoch_time"]) / len(history_finetune["epoch_time"]),
            "best_val_acc": history_finetune["best_val_acc"],
            "best_val_loss": history_finetune["best_val_loss"],
            "test_loss": test_loss_finetune,
            "test_acc": test_acc_finetune,
            "history": history_finetune,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[INFO] Saved Fine-tune results to {summary_path}")

    # 4. Generate comparison chart once both scenarios exist
    if "freeze" in summary["experiments"] and "finetune" in summary["experiments"]:
        fig_path = LAB02_DIR / "results" / "figures" / "baseline_resnet18_freeze_vs_finetune.png"
        save_comparison_figure(summary, fig_path)
        print(f"[INFO] Saved figure to {fig_path}")


if __name__ == "__main__":
    main()
