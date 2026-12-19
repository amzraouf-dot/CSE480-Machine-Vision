
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.instance_dataset import (
    PetInstanceDataset,
    collate_fn
)

from src.instance_model import (
    build_instance_model,
    count_parameters
)

from src.instance_evaluation import evaluate_instance


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    epoch
):

    model.train()

    loss_sums = {}
    total_loss_sum = 0.0

    successful_updates = 0
    skipped_updates = 0
    total_images = 0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    progress = tqdm(
        loader,
        desc=f"Training epoch {epoch}"
    )

    for images, targets in progress:

        images = [
            image.to(device)
            for image in images
        ]

        targets = [
            {
                key: value.to(device)
                for key, value in target.items()
            }
            for target in targets
        ]

        optimizer.zero_grad(set_to_none=True)

        # Forward pass and built-in multi-task loss
        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            loss_dict = model(images, targets)

            total_loss = sum(loss_dict.values())

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Non-finite loss during epoch {epoch}"
            )

        # Backward pass
        scaler.scale(total_loss).backward()

        previous_scale = scaler.get_scale()

        # Update parameters if gradients are finite
        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() < previous_scale:
            skipped_updates += 1
        else:
            successful_updates += 1

        batch_size = len(images)

        loss_value = total_loss.item()

        total_loss_sum += (
            loss_value * batch_size
        )

        total_images += batch_size

        # Record all five loss components
        for name, value in loss_dict.items():

            loss_sums[name] = (
                loss_sums.get(name, 0.0)
                + value.item() * batch_size
            )

        progress.set_postfix(
            loss=f"{loss_value:.4f}",
            mean=f"{total_loss_sum / total_images:.4f}",
            skipped=skipped_updates
        )

        del loss_dict, total_loss

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    results = {
        "train_loss": (
            total_loss_sum / total_images
        ),
        "train_time_seconds": elapsed,
        "train_images": total_images,
        "successful_updates": successful_updates,
        "skipped_updates": skipped_updates,
        "gradient_scale": scaler.get_scale(),
        "train_peak_gpu_mib": (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )
    }

    for name, value in loss_sums.items():

        results[f"train_{name}"] = (
            value / total_images
        )

    # Release gradient memory before validation
    optimizer.zero_grad(set_to_none=True)

    return results


def measure_validation_loss(model, loader, device):

    """
    Torchvision detection models return losses
    in training mode.

    Disable gradients and keep normalization
    layers in evaluation mode while measuring
    validation loss.
    """

    model.train()

    for module in model.modules():

        if isinstance(
            module,
            torch.nn.modules.batchnorm._BatchNorm
        ):
            module.eval()

    total_loss = 0.0
    total_images = 0

    # Preserve the training random-number state
    # because the RPN and RoI heads sample proposals.
    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()]
    ):

        torch.manual_seed(SEED)

        with torch.no_grad():

            for images, targets in tqdm(
                loader,
                desc="Validation loss"
            ):

                images = [
                    image.to(device)
                    for image in images
                ]

                targets = [
                    {
                        key: value.to(device)
                        for key, value in target.items()
                    }
                    for target in targets
                ]

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):

                    losses = model(images, targets)
                    loss = sum(losses.values())

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite validation loss."
                    )

                total_loss += (
                    loss.item() * len(images)
                )

                total_images += len(images)

    model.eval()

    return total_loss / total_images


def append_csv(csv_path, row):

    file_exists = csv_path.exists()

    with open(
        csv_path,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(row.keys())
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def save_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    epoch,
    best_mask_ap,
    config
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_mask_ap": best_mask_ap,
        "config": config
    }

    # Write to a temporary file first
    # to reduce the risk of incomplete checkpoints.
    temporary_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)

    temporary_path.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lr",
        type=float,
        default=0.0005
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--run-name",
        type=str,
        required=True
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.lr <= 0:
        raise ValueError(
            "Epochs and learning rate must be positive."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    set_seed(SEED)

    device = torch.device("cuda")

    batch_size = 1
    min_size = 320
    max_size = 512
    trainable_backbone_layers = 2

    # Load TRAIN and VAL only
    train_dataset = PetInstanceDataset(
        split="train",
        include_border=False,
        valid_only=True
    )

    val_dataset = PetInstanceDataset(
        split="val",
        include_border=False,
        valid_only=True
    )

    # Optional small test of the complete pipeline
    if args.smoke_test:

        train_dataset = Subset(
            train_dataset,
            list(range(32))
        )

        val_dataset = Subset(
            val_dataset,
            list(range(16))
        )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    # Create a fresh model for each experiment
    model = build_instance_model(
        num_classes=2,
        min_size=min_size,
        max_size=max_size,
        trainable_backbone_layers=(
            trainable_backbone_layers
        )
    ).to(device)

    optimizer = torch.optim.SGD(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=args.lr,
        momentum=0.9,
        weight_decay=0.0005
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=128.0
    )

    total, trainable, frozen = count_parameters(
        model
    )

    run_dir = (
        PROJECT_ROOT
        / "results"
        / "instance_segmentation"
        / args.run_name
    )

    # Prevent accidental experiment overwriting
    if run_dir.exists():
        raise FileExistsError(
            f"Run already exists: {run_dir}"
        )

    run_dir.mkdir(parents=True)

    csv_path = run_dir / "history.csv"

    best_path = run_dir / "best_model.pth"
    last_path = run_dir / "last_model.pth"

    config = {
        "run_name": args.run_name,
        "architecture": "Mask R-CNN ResNet50 FPN",
        "pretrained_weights": "COCO",
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "batch_size": batch_size,
        "optimizer": "SGD",
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "min_size": min_size,
        "max_size": max_size,
        "evaluation_max_side": 512,
        "evaluation_mask_threshold": 0.5,
        "trainable_backbone_layers": (
            trainable_backbone_layers
        ),
        "include_border": False,
        "valid_only": True,
        "mixed_precision": True,
        "initial_gradient_scale": 128.0,
        "seed": SEED,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": frozen,
        "gpu": torch.cuda.get_device_name(0),
        "smoke_test": args.smoke_test
    }

    with open(
        run_dir / "config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(config, file, indent=4)

    print("\nINSTANCE SEGMENTATION TRAINING")
    print(json.dumps(config, indent=4))

    best_mask_ap = float("-inf")
    best_epoch = 0

    experiment_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):

        print("\n" + "=" * 60)
        print(f"EPOCH {epoch}/{args.epochs}")
        print("=" * 60)

        # Stage 1: Train
        train_results = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            epoch
        )

        # Stage 2: Measure validation loss
        val_loss = measure_validation_loss(
            model,
            val_loader,
            device
        )

        # Stage 3: Evaluate all four AP metrics
        val_results = evaluate_instance(
            model,
            val_loader,
            device,
            mask_threshold=0.5,
            max_side=512
        )

        current_ap = val_results["mask_ap50_95"]

        if not np.isfinite(current_ap) or current_ap < 0:
            raise RuntimeError(
                "Invalid validation Mask AP."
            )

        # Stage 4: Select checkpoint using VAL only
        is_best = current_ap > best_mask_ap

        if is_best:

            best_mask_ap = current_ap
            best_epoch = epoch

            save_checkpoint(
                best_path,
                model,
                optimizer,
                scaler,
                epoch,
                best_mask_ap,
                config
            )

            print("\nNew best checkpoint saved!")

        save_checkpoint(
            last_path,
            model,
            optimizer,
            scaler,
            epoch,
            best_mask_ap,
            config
        )

        # Stage 5: Save experiment history
        row = {
            "epoch": epoch,
            "learning_rate": args.lr,
            **train_results,
            "val_loss": val_loss,
            **{
                f"val_{key}": value
                for key, value in val_results.items()
            },
            "best_checkpoint": int(is_best)
        }

        append_csv(csv_path, row)

        print("\nEPOCH RESULTS")

        print(
            f"Training loss: "
            f"{train_results['train_loss']:.6f}"
        )

        print(
            f"Validation loss: {val_loss:.6f}"
        )

        print(
            f"VAL Box AP50: "
            f"{val_results['box_ap50']:.6f}"
        )

        print(
            f"VAL Box AP50:95: "
            f"{val_results['box_ap50_95']:.6f}"
        )

        print(
            f"VAL Mask AP50: "
            f"{val_results['mask_ap50']:.6f}"
        )

        print(
            f"VAL Mask AP50:95: "
            f"{val_results['mask_ap50_95']:.6f}"
        )

        print(
            f"Inference time: "
            f"{val_results['inference_ms_per_image']:.2f}"
            " ms/image"
        )

        print("Best epoch:", best_epoch)

        print(
            f"Best validation Mask AP: "
            f"{best_mask_ap:.6f}"
        )

    elapsed = (
        time.perf_counter() - experiment_start
    )

    summary = {
        "run_name": args.run_name,
        "learning_rate": args.lr,
        "best_epoch": best_epoch,
        "best_val_mask_ap50_95": best_mask_ap,
        "experiment_time_seconds": elapsed,
        "smoke_test": args.smoke_test
    }

    with open(
        run_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nTRAINING COMPLETED")
    print(json.dumps(summary, indent=4))
    print("Results directory:", run_dir)


if __name__ == "__main__":
    main()
