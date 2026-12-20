
import time
import random

import numpy as np
import torch

from torch.utils.data import DataLoader, Subset

from src.instance_dataset import (
    PetInstanceDataset,
    collate_fn
)

from src.instance_model import build_instance_model


SEED = 42
NUM_SAMPLES = 32
BATCH_SIZE = 1
LEARNING_RATE = 0.0005


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    print("GPU:", torch.cuda.get_device_name(0))

    # Load valid TRAIN samples only
    dataset = PetInstanceDataset(
        split="train",
        include_border=False,
        valid_only=True
    )

    # Select a reproducible random subset
    rng = np.random.default_rng(SEED)

    indices = rng.choice(
        len(dataset),
        size=NUM_SAMPLES,
        replace=False
    ).tolist()

    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    # Initialize pretrained model
    model = build_instance_model(
        num_classes=2,
        min_size=320,
        max_size=512,
        trainable_backbone_layers=2
    ).to(device)

    model.train()

    optimizer = torch.optim.SGD(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=LEARNING_RATE,
        momentum=0.9,
        weight_decay=0.0005
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=128.0
    )

    step_times = []
    losses = []

    skipped_updates = 0
    successful_updates = 0
    timed_images = 0

    torch.cuda.reset_peak_memory_stats()

    print("\nBENCHMARK CONFIGURATION")
    print("Samples:", NUM_SAMPLES)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Mixed precision: Enabled")

    for step, (images, targets) in enumerate(loader):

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

        torch.cuda.synchronize()
        start = time.perf_counter()

        # Forward propagation
        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            loss_dict = model(images, targets)
            total_loss = sum(loss_dict.values())

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Non-finite loss at step {step + 1}"
            )

        # Backpropagation
        scaler.scale(total_loss).backward()

        previous_scale = scaler.get_scale()

        # Automatically skip unsafe optimizer updates
        scaler.step(optimizer)
        scaler.update()

        current_scale = scaler.get_scale()

        if current_scale < previous_scale:

            skipped_updates += 1
            status = "Skipped: gradient overflow"

        else:

            successful_updates += 1
            status = "Updated"

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        loss_value = total_loss.item()
        losses.append(loss_value)

        # Exclude first three warm-up steps
        # from the average timing measurement
        if step >= 3:
            step_times.append(elapsed)
            timed_images += len(images)

        print(
            f"Step {step + 1:02d}/{len(loader)} | "
            f"Loss: {loss_value:.4f} | "
            f"Time: {elapsed:.3f}s | "
            f"Scale: {current_scale:.1f} | "
            f"{status}"
        )

        del total_loss, loss_dict

    average_time = sum(step_times) / timed_images

    peak_allocated = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved()
        / 1024**2
    )

    estimated_epoch_seconds = (
        average_time * len(dataset)
    )

    print("\nFINAL BENCHMARK RESULTS")

    print("Successful updates:", successful_updates)
    print("Skipped updates:", skipped_updates)

    print(
        f"Mean training loss: "
        f"{np.mean(losses):.4f}"
    )

    print(
        f"Average time per image: "
        f"{average_time:.4f} seconds"
    )

    print(
        f"Peak GPU allocated: "
        f"{peak_allocated:.2f} MiB"
    )

    print(
        f"Peak GPU reserved: "
        f"{peak_reserved:.2f} MiB"
    )

    print(
        f"Estimated compute time per epoch: "
        f"{estimated_epoch_seconds / 60:.2f} minutes"
    )

    print("Final gradient scale:", scaler.get_scale())

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
