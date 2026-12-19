import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.semantic_dataset import SemanticPetDataset
from src.semantic_model import build_model
from src.semantic_metrics import SegmentationMetrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "semantic_segmentation"
)

CHECKPOINT_PATH = (
    RESULTS_DIR / "tune_lr_low" / "best_model.pth"
)

OUTPUT_DIR = RESULTS_DIR / "test_evaluation"


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load the original Milestone 1 TEST split

    test_dataset = SemanticPetDataset("test")

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda"
    )

    print(f"TEST images: {len(test_dataset)}")

    assert len(test_dataset) == 3669

    # Load the selected model

    model = build_model(pretrained=False).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(f"Loaded checkpoint: {CHECKPOINT_PATH}")
    print(f"Best checkpoint epoch: {checkpoint['epoch']}")

    assert checkpoint["epoch"] == 20

    criterion = nn.CrossEntropyLoss()

    metrics = SegmentationMetrics()

    total_loss = 0.0
    total_samples = 0

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    # Evaluate without updating model parameters

    with torch.inference_mode():

        for images, masks in tqdm(
            test_loader,
            desc="Evaluating TEST"
        ):

            images = images.to(
                device,
                non_blocking=True
            )

            masks = masks.to(
                device,
                non_blocking=True
            )

            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda"
            ):

                outputs = model(images)

                loss = criterion(outputs, masks)

            metrics.update(outputs, masks)

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size

            total_samples += batch_size

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time

    results = metrics.compute()

    results["loss"] = total_loss / total_samples

    results["num_images"] = total_samples

    results["checkpoint_epoch"] = checkpoint["epoch"]

    results["evaluation_time_seconds"] = elapsed_time

    assert total_samples == len(test_dataset)

    # Save numerical results

    with open(
        OUTPUT_DIR / "test_metrics.json",
        "w"
    ) as f:

        json.dump(results, f, indent=4)

    pd.DataFrame([results]).to_csv(
        OUTPUT_DIR / "test_metrics.csv",
        index=False
    )

    # Save the pixel-level confusion matrix

    class_names = ["Pet", "Background", "Border"]

    confusion = pd.DataFrame(
        metrics.confusion_matrix.numpy(),
        index=class_names,
        columns=class_names
    )

    confusion.index.name = "Ground Truth"

    confusion.to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    # Display final results

    print("\n" + "=" * 50)

    print("FINAL TEST RESULTS")

    print("=" * 50)

    print(f"TEST images: {total_samples}")

    print(f"Checkpoint epoch: {checkpoint['epoch']}")

    print(f"TEST Loss: {results['loss']:.4f}")

    print(
        f"TEST Mean IoU: "
        f"{results['mean_iou'] * 100:.2f}%"
    )

    print(
        f"TEST Pet IoU: "
        f"{results['pet_iou'] * 100:.2f}%"
    )

    print(
        f"TEST Background IoU: "
        f"{results['background_iou'] * 100:.2f}%"
    )

    print(
        f"TEST Border IoU: "
        f"{results['border_iou'] * 100:.2f}%"
    )

    print(
        f"TEST Pixel Accuracy: "
        f"{results['pixel_accuracy'] * 100:.2f}%"
    )

    print(
        f"Total evaluation time: "
        f"{elapsed_time:.2f} seconds"
    )

    print("\nPixel-level confusion matrix:")

    print(confusion)

    print(f"\nResults saved to: {OUTPUT_DIR}")

    print("\nTEST evaluation completed successfully!")


if __name__ == "__main__":
    main()