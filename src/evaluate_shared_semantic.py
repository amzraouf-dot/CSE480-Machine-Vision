import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.semantic_dataset import SemanticPetDataset
from src.semantic_model import build_model
from src.shared_segmentation_metrics import BinaryPetIoU


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "semantic_segmentation"
)

CHECKPOINT_PATH = (
    RESULTS_DIR / "tune_lr_low" / "best_model.pth"
)

OUTPUT_DIR = RESULTS_DIR / "shared_evaluation"

BATCH_SIZE = 8


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load the original TEST split.
    dataset = SemanticPetDataset(split="test")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda"
    )

    assert len(dataset) == 3669

    # Identify background-only annotations using
    # original-resolution ground-truth masks.
    excluded_indices = set()

    print("\nAuditing original TEST annotations...")

    for idx in tqdm(range(len(dataset))):

        _, original_mask = dataset.dataset[idx]

        original_mask = np.asarray(original_mask)

        if not np.isin(original_mask, [1, 2, 3]).all():
            raise ValueError(
                f"Invalid trimap labels at index {idx}"
            )

        if not np.any(original_mask == 1):
            excluded_indices.add(idx)

    print(f"Excluded annotations: {len(excluded_indices)}")

    assert len(excluded_indices) == 7

    # Load the selected model.
    model = build_model(pretrained=False).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    print("\nSelected checkpoint loaded successfully.")

    full_metric = BinaryPetIoU()
    subset_metric = BinaryPetIoU()

    image_results = []

    image_index = 0

    with torch.inference_mode():

        for images, masks in tqdm(
            loader,
            desc="Evaluating shared Pet IoU"
        ):

            images = images.to(
                device,
                non_blocking=True
            )

            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
                dtype=torch.float16
            ):

                outputs = model(images)

            predictions = (
                outputs.argmax(dim=1)
                .cpu()
                .numpy()
            )

            # Restore original trimap labels:
            # 0 -> 1: Pet
            # 1 -> 2: Background
            # 2 -> 3: Border
            trimaps = masks.numpy() + 1

            for prediction, trimap in zip(
                predictions,
                trimaps
            ):

                binary_prediction = (
                    prediction == 0
                ).astype(np.uint8)

                full_metric.update(
                    binary_prediction,
                    trimap
                )

                included = (
                    image_index not in excluded_indices
                )

                if included:

                    subset_metric.update(
                        binary_prediction,
                        trimap
                    )

                individual_metric = BinaryPetIoU()

                individual_metric.update(
                    binary_prediction,
                    trimap
                )

                individual_result = (
                    individual_metric.compute()
                )

                image_results.append({
                    "test_subset_index": image_index,
                    "included_in_supplementary": included,
                    "intersection": individual_result[
                        "intersection"
                    ],
                    "union": individual_result["union"],
                    "pet_iou": individual_result["pet_iou"]
                })

                image_index += 1

    full_result = full_metric.compute()
    subset_result = subset_metric.compute()

    assert full_result["num_images"] == 3669
    assert subset_result["num_images"] == 3662

    results = {
        "model": "U-Net ResNet-34",
        "checkpoint": str(
            CHECKPOINT_PATH.relative_to(PROJECT_ROOT)
        ),
        "evaluation_resolution": [256, 256],
        "foreground_label": 1,
        "background_label": 2,
        "ignored_label": 3,
        "aggregation": "global_intersection_over_union",
        "full_test": full_result,
        "non_empty_foreground_subset": subset_result,
        "excluded_test_indices": sorted(excluded_indices)
    }

    # Save overall results.
    with open(
        OUTPUT_DIR / "shared_test_metrics.json",
        "w"
    ) as f:

        json.dump(results, f, indent=4)

    # Save comparison-ready CSV.
    summary = pd.DataFrame([
        {
            "model": "U-Net ResNet-34",
            "evaluation": "Full TEST",
            **full_result
        },
        {
            "model": "U-Net ResNet-34",
            "evaluation": "Non-empty foreground subset",
            **subset_result
        }
    ])

    summary.to_csv(
        OUTPUT_DIR / "shared_test_metrics.csv",
        index=False
    )

    # Save per-image results for reproducibility.
    pd.DataFrame(image_results).to_csv(
        OUTPUT_DIR / "per_image_pet_iou.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("SHARED BINARY PET IoU RESULTS")
    print("=" * 60)

    print("\nFull TEST set:")

    print(f"Images: {full_result['num_images']}")
    print(f"Intersection: {full_result['intersection']}")
    print(f"Union: {full_result['union']}")
    print(f"Pet IoU: {full_result['pet_iou']:.4%}")

    print("\nNon-empty foreground subset:")

    print(f"Images: {subset_result['num_images']}")
    print(f"Intersection: {subset_result['intersection']}")
    print(f"Union: {subset_result['union']}")
    print(f"Pet IoU: {subset_result['pet_iou']:.4%}")

    print(
        "\nExcluded TEST indices:",
        sorted(excluded_indices)
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")

    print("\nShared evaluation completed successfully!")


if __name__ == "__main__":
    main()