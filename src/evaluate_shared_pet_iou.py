
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms.functional import to_tensor

from src.instance_model import build_instance_model
from src.shared_segmentation_metrics import BinaryPetIoU


THRESHOLDS_PATH = Path(
    "results/instance_segmentation/"
    "shared_pet_iou/selected_thresholds.json"
)

OUTPUT_DIR = Path(
    "results/instance_segmentation/shared_pet_iou"
)

TEST_SPLIT_PATH = Path("splits/test_indices.npy")

DATA_ROOT = "data"
OUTPUT_SIZE = (256, 256)
MAX_INPUT_SIDE = 512

# Established before final TEST model evaluation
# by our segmentation annotation audit.
EXPECTED_INVALID_TEST_INDICES = {
    1093, 1690, 1858, 2292, 2837, 2856, 3473
}


def resize_mask(mask):
    """Resize 2D masks using nearest-neighbor interpolation."""
    return F.interpolate(
        mask[None, None].float(),
        size=OUTPUT_SIZE,
        mode="nearest",
    )[0, 0]


def prepare_image(image):
    """
    Match the image preparation used during
    our validation threshold search.
    """
    image = to_tensor(image.convert("RGB"))

    height, width = image.shape[-2:]
    longest_side = max(height, width)

    if longest_side > MAX_INPUT_SIDE:
        scale = MAX_INPUT_SIDE / longest_side

        new_size = (
            max(1, round(height * scale)),
            max(1, round(width * scale)),
        )

        image = F.interpolate(
            image[None],
            size=new_size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0]

    return image


def load_configuration():
    if not THRESHOLDS_PATH.is_file():
        raise FileNotFoundError(
            f"Missing VAL threshold selection: {THRESHOLDS_PATH}"
        )

    with THRESHOLDS_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        config = json.load(file)

    if config.get("selection_split") != "val":
        raise ValueError("Thresholds must be selected on VAL.")

    checkpoint_path = Path(config["checkpoint"])

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    return config, checkpoint_path


def load_model(checkpoint_path, device):
    model = build_instance_model(
        num_classes=2,
        min_size=320,
        max_size=512,
        trainable_backbone_layers=2,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["epoch"] != 7:
        raise ValueError(
            "Unexpected checkpoint epoch. Expected epoch 7."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


def main():
    config, checkpoint_path = load_configuration()

    score_threshold = float(config["score_threshold"])
    mask_threshold = float(config["mask_threshold"])

    print("Checkpoint:", checkpoint_path)
    print("Score threshold:", score_threshold)
    print("Mask threshold:", mask_threshold)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Evaluation resolution: 256x256")
    print("Ground-truth border ignored: Yes")

    dataset = OxfordIIITPet(
        root=DATA_ROOT,
        split="test",
        target_types="segmentation",
        download=False,
    )

    test_indices = np.load(TEST_SPLIT_PATH)

    if len(test_indices) != 3669:
        raise ValueError(
            "Expected all 3,669 original TEST images."
        )

    if len(set(map(int, test_indices))) != len(test_indices):
        raise ValueError("Duplicate TEST indices found.")

    model = load_model(checkpoint_path, device)

    full_metric = BinaryPetIoU()
    valid_metric = BinaryPetIoU()

    invalid_indices = set()
    per_image_rows = []

    with torch.inference_mode():
        for original_index in tqdm(
            test_indices,
            desc="Evaluating shared TEST Pet IoU",
        ):
            original_index = int(original_index)

            image, trimap_image = dataset[original_index]

            trimap = torch.from_numpy(
                np.asarray(
                    trimap_image,
                    dtype=np.uint8,
                ).copy()
            )

            # Determine annotation validity at original
            # resolution, before resizing.
            has_pet_annotation = bool(
                (trimap == 1).any().item()
            )

            if not has_pet_annotation:
                invalid_indices.add(original_index)

            trimap_256 = (
                resize_mask(trimap)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )

            model_image = prepare_image(image).to(device)

            output = model([model_image])[0]

            scores = output["scores"]
            labels = output["labels"]
            masks = output["masks"][:, 0]

            selected = (
                (labels == 1)
                & (scores >= score_threshold)
            )

            if selected.any().item():
                probability_map = masks[selected].amax(dim=0)
            else:
                probability_map = torch.zeros(
                    model_image.shape[-2:],
                    device=device,
                )

            binary_prediction = (
                probability_map >= mask_threshold
            )

            prediction_256 = (
                resize_mask(binary_prediction)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )

            # Primary metric: every original TEST image.
            full_metric.update(
                prediction_256,
                trimap_256,
            )

            # Supplementary metric: exclude annotations
            # which have no pet foreground pixels.
            if has_pet_annotation:
                valid_metric.update(
                    prediction_256,
                    trimap_256,
                )

            valid_pixels = trimap_256 != 3
            ground_truth = trimap_256 == 1
            predicted_pet = prediction_256.astype(bool)

            intersection = int(
                (
                    predicted_pet
                    & ground_truth
                    & valid_pixels
                ).sum()
            )

            union = int(
                (
                    (predicted_pet | ground_truth)
                    & valid_pixels
                ).sum()
            )

            per_image_rows.append({
                "original_test_index": original_index,
                "has_pet_annotation": has_pet_annotation,
                "intersection": intersection,
                "union": union,
                "pet_iou": (
                    intersection / union
                    if union > 0
                    else ""
                ),
            })

    # Audit the split against our known annotation issues.
    if invalid_indices != EXPECTED_INVALID_TEST_INDICES:
        raise RuntimeError(
            "TEST annotation audit mismatch!\n"
            f"Expected: {sorted(EXPECTED_INVALID_TEST_INDICES)}\n"
            f"Found: {sorted(invalid_indices)}"
        )

    full_result = full_metric.compute()
    valid_result = valid_metric.compute()

    if full_result["num_images"] != 3669:
        raise RuntimeError("Incorrect full TEST sample count.")

    if valid_result["num_images"] != 3662:
        raise RuntimeError("Incorrect valid TEST sample count.")

    if (
        full_result["intersection"]
        != sum(row["intersection"] for row in per_image_rows)
    ):
        raise RuntimeError("Intersection accounting mismatch.")

    if (
        full_result["union"]
        != sum(row["union"] for row in per_image_rows)
    ):
        raise RuntimeError("Union accounting mismatch.")

    results = {
        "model": "Mask R-CNN ResNet-50 FPN",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": 7,
        "score_threshold": score_threshold,
        "mask_threshold": mask_threshold,
        "threshold_selection_split": "val",
        "evaluation_resolution": [256, 256],
        "ignore_ground_truth_border": True,
        "model_input_max_side": MAX_INPUT_SIDE,
        "precision": "FP32",
        "full_test": full_result,
        "valid_annotation_test": valid_result,
        "invalid_test_indices": sorted(invalid_indices),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = OUTPUT_DIR / "test_shared_pet_iou.json"

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=4)

    csv_path = OUTPUT_DIR / "test_per_image_iou.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(per_image_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(per_image_rows)

    print("\n" + "=" * 60)
    print("FINAL SHARED TEST PET IoU RESULTS")
    print("=" * 60)

    print("\nPRIMARY: FULL TEST")
    print("Images:", full_result["num_images"])
    print("Intersection:", full_result["intersection"])
    print("Union:", full_result["union"])
    print(
        "Global Pet IoU:",
        f"{full_result['pet_iou']:.6%}",
    )

    print("\nSUPPLEMENTARY: VALID ANNOTATIONS")
    print("Images:", valid_result["num_images"])
    print("Intersection:", valid_result["intersection"])
    print("Union:", valid_result["union"])
    print(
        "Global Pet IoU:",
        f"{valid_result['pet_iou']:.6%}",
    )

    print("\nInvalid annotation indices:")
    print(sorted(invalid_indices))

    print("\nResults saved:")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
