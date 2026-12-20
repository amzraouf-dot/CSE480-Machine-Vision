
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


CHECKPOINT = Path(
    "results/instance_segmentation/lr_001/best_model.pth"
)
DATA_ROOT = "data"
VAL_SPLIT = Path("splits/val_indices.npy")
OUTPUT_DIR = Path(
    "results/instance_segmentation/shared_pet_iou"
)

SCORE_THRESHOLDS = [0.3, 0.5, 0.7, 0.9]
MASK_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]

OUTPUT_SIZE = (256, 256)
MAX_INPUT_SIDE = 512
SEED = 42


def resize_mask(mask, output_size=OUTPUT_SIZE):
    """Nearest-neighbor resize of a 2D tensor."""
    return F.interpolate(
        mask[None, None].float(),
        size=output_size,
        mode="nearest",
    )[0, 0]


def prepare_image(image):
    """
    Match the existing instance AP evaluation's
    external maximum input side of 512 pixels.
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


def load_selected_model(device):
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint: {CHECKPOINT}"
        )

    model = build_instance_model(
        num_classes=2,
        min_size=320,
        max_size=512,
        trainable_backbone_layers=2,
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Loaded checkpoint epoch:", checkpoint["epoch"])

    return model


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Checkpoint:", CHECKPOINT)
    print("Split: VAL only")
    print("Shared evaluation size: 256x256")
    print("Ground-truth border: ignored")

    dataset = OxfordIIITPet(
        root=DATA_ROOT,
        split="trainval",
        target_types="segmentation",
        download=False,
    )

    indices = np.load(VAL_SPLIT)

    metrics = {
        (score, mask): BinaryPetIoU()
        for score in SCORE_THRESHOLDS
        for mask in MASK_THRESHOLDS
    }

    model = load_selected_model(device)

    with torch.inference_mode():
        for index in tqdm(indices, desc="Evaluating VAL"):
            image, trimap_image = dataset[int(index)]

            # Keep 1=pet, 2=background, 3=border.
            trimap = torch.from_numpy(
                np.asarray(trimap_image, dtype=np.uint8).copy()
            )

            trimap_256 = (
                resize_mask(trimap).to(torch.uint8).cpu().numpy()
            )

            model_image = prepare_image(image).to(device)

            output = model([model_image])[0]

            scores = output["scores"]
            labels = output["labels"]
            masks = output["masks"][:, 0]

            for score_threshold in SCORE_THRESHOLDS:
                selected = (
                    (labels == 1)
                    & (scores >= score_threshold)
                )

                if selected.any().item():
                    max_probability = masks[selected].amax(dim=0)
                else:
                    max_probability = torch.zeros(
                        model_image.shape[-2:],
                        device=device,
                    )

                for mask_threshold in MASK_THRESHOLDS:
                    binary_prediction = (
                        max_probability >= mask_threshold
                    )

                    prediction_256 = (
                        resize_mask(binary_prediction)
                        .to(torch.uint8)
                        .cpu()
                        .numpy()
                    )

                    metrics[
                        (score_threshold, mask_threshold)
                    ].update(prediction_256, trimap_256)

    rows = []

    for (score, mask), metric in metrics.items():
        result = metric.compute()

        rows.append({
            "score_threshold": score,
            "mask_threshold": mask,
            "global_pet_iou": result["pet_iou"],
            "intersection": result["intersection"],
            "union": result["union"],
            "images": result["num_images"],
        })

    # Sort by highest VAL IoU.
    # Use conventional 0.5 thresholds to break exact ties.
    rows.sort(
        key=lambda row: (
            -row["global_pet_iou"],
            abs(row["score_threshold"] - 0.5)
            + abs(row["mask_threshold"] - 0.5),
            row["score_threshold"],
            row["mask_threshold"],
        )
    )

    best = rows[0]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "val_threshold_search.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model": "Mask R-CNN ResNet-50 FPN",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": 7,
        "selection_split": "val",
        "images": len(indices),
        "resolution": [256, 256],
        "ignored_border": True,
        "score_threshold": best["score_threshold"],
        "mask_threshold": best["mask_threshold"],
        "val_pet_iou": best["global_pet_iou"],
    }

    json_path = OUTPUT_DIR / "selected_thresholds.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 55)
    print("VALIDATION THRESHOLD SEARCH COMPLETE")
    print("=" * 55)

    print("Images evaluated:", len(indices))
    print("Best score threshold:", best["score_threshold"])
    print("Best mask threshold:", best["mask_threshold"])
    print(f"Best VAL Pet IoU: {best['global_pet_iou']:.6%}")
    print("Results:", csv_path)
    print("Selected thresholds:", json_path)


if __name__ == "__main__":
    main()
