import argparse
import random
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.semantic_dataset import SemanticPetDataset
from src.semantic_model import build_model
from src.semantic_metrics import SegmentationMetrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None
):

    training = optimizer is not None

    model.train(training)

    metrics = SegmentationMetrics()
    total_loss = 0.0
    total_samples = 0

    progress = tqdm(
        loader,
        desc="TRAIN" if training else "VAL",
        leave=False
    )

    for images, masks in progress:

        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda"
            ):

                outputs = model(images)
                loss = criterion(outputs, masks)

            if training:

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        metrics.update(outputs.detach(), masks)

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    results = metrics.compute()
    results["loss"] = total_loss / total_samples

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="baseline")

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "semantic_segmentation"
        / args.run_name
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=4)

    train_dataset = SemanticPetDataset("train")
    val_dataset = SemanticPetDataset("val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda"
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda"
    )

    model = build_model(pretrained=True).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda"
    )

    best_miou = -1.0
    best_epoch = 0
    patience_counter = 0

    history = []

    training_start = time.time()

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.time()

        print(f"\nEpoch {epoch}/{args.epochs}")

        train_results = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scaler
        )

        val_results = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        epoch_time = time.time() - epoch_start

        row = {
            "epoch": epoch,
            "epoch_time_seconds": epoch_time
        }

        for key, value in train_results.items():
            row[f"train_{key}"] = value

        for key, value in val_results.items():
            row[f"val_{key}"] = value

        history.append(row)

        pd.DataFrame(history).to_csv(
            output_dir / "training_history.csv",
            index=False
        )

        print(f"TRAIN Loss: {train_results['loss']:.4f}")
        print(f"TRAIN mIoU: {train_results['mean_iou']:.4f}")
        print(f"VAL Loss:   {val_results['loss']:.4f}")
        print(f"VAL mIoU:   {val_results['mean_iou']:.4f}")
        print(f"VAL Pet IoU: {val_results['pet_iou']:.4f}")
        print(f"VAL Background IoU: {val_results['background_iou']:.4f}")
        print(f"VAL Border IoU: {val_results['border_iou']:.4f}")
        print(f"VAL Pixel Accuracy: {val_results['pixel_accuracy']:.4f}")
        print(f"Epoch time: {epoch_time:.2f} seconds")

        if device.type == "cuda":

            memory = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            print(f"Peak allocated GPU memory: {memory:.2f} GB")

        if val_results["mean_iou"] > best_miou:

            best_miou = val_results["mean_iou"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_results,
                    "config": vars(args)
                },
                output_dir / "best_model.pth"
            )

            print("Best model saved!")

        else:

            patience_counter += 1

            print(
                f"Early stopping counter: "
                f"{patience_counter}/{args.patience}"
            )

        if patience_counter >= args.patience:

            print("Early stopping triggered.")
            break

    total_time = time.time() - training_start

    summary = {
        "best_epoch": best_epoch,
        "best_val_miou": best_miou,
        "total_training_seconds": total_time
    }

    with open(output_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\nTraining completed!")
    print(f"Best epoch: {best_epoch}")
    print(f"Best VAL mIoU: {best_miou:.4f}")
    print(f"Total training time: {total_time / 60:.2f} minutes")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()