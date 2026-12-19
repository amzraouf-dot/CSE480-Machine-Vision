
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from matplotlib.patches import Rectangle
from PIL import Image
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms.functional import to_tensor

from src.instance_model import build_instance_model
from src.shared_segmentation_metrics import BinaryPetIoU


CHECKPOINT_PATH = Path(
    "results/instance_segmentation/lr_001/best_model.pth"
)
THRESHOLDS_PATH = Path(
    "results/instance_segmentation/"
    "shared_pet_iou/selected_thresholds.json"
)
OUTPUT_DIR = Path(
    "results/figures/instance_segmentation"
)

# Fixed examples, rather than selecting images after
# inspecting the model's TEST predictions.
VALID_EXAMPLES = [0, 100, 500, 2000]
INVALID_EXAMPLES = [1093, 3473]

IMAGE_SIZE = 256
MAX_INPUT_SIDE = 512


def resize_nearest(mask):
    return F.interpolate(
        mask[None, None].float(),
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="nearest",
    )[0, 0]


def prepare_model_image(image):
    tensor = to_tensor(image.convert("RGB"))

    height, width = tensor.shape[-2:]

    if max(height, width) > MAX_INPUT_SIDE:
        scale = MAX_INPUT_SIDE / max(height, width)

        new_height = max(1, round(height * scale))
        new_width = max(1, round(width * scale))

        tensor = F.interpolate(
            tensor[None],
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0]

    return tensor


def load_model(device):
    model = build_instance_model(
        num_classes=2,
        min_size=320,
        max_size=512,
        trainable_backbone_layers=2,
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if int(checkpoint["epoch"]) != 7:
        raise RuntimeError(
            "Expected the selected epoch-7 checkpoint."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.to(device)
    model.eval()

    return model


def load_thresholds():
    with THRESHOLDS_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        config = json.load(file)

    if config.get("selection_split") != "val":
        raise RuntimeError(
            "Thresholds must be selected on VAL."
        )

    return (
        float(config["score_threshold"]),
        float(config["mask_threshold"]),
    )


def evaluate_example(
    dataset,
    index,
    model,
    device,
    score_threshold,
    mask_threshold,
):
    image, trimap_image = dataset[index]

    original_trimap = torch.from_numpy(
        np.asarray(
            trimap_image, dtype=np.uint8
        ).copy()
    )

    trimap_256 = (
        resize_nearest(original_trimap)
        .to(torch.uint8)
        .numpy()
    )

    displayed_image = np.asarray(
        image.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR,
        )
    )

    model_image = prepare_model_image(image).to(device)

    with torch.inference_mode():
        output = model([model_image])[0]

        selected = (
            (output["labels"] == 1)
            & (output["scores"] >= score_threshold)
        )

        selected_boxes = (
            output["boxes"][selected]
            .detach().cpu().numpy()
        )

        selected_scores = (
            output["scores"][selected]
            .detach().cpu().numpy()
        )

        if selected.any().item():
            probability = (
                output["masks"][selected, 0]
                .amax(dim=0)
            )
        else:
            probability = torch.zeros(
                model_image.shape[-2:],
                device=device,
            )

        prediction_256 = (
            resize_nearest(
                probability >= mask_threshold
            )
            .to(torch.uint8)
            .cpu().numpy()
        )

    metric = BinaryPetIoU()
    metric.update(prediction_256, trimap_256)
    result = metric.compute()

    return {
        "index": index,
        "image": displayed_image,
        "trimap": trimap_256,
        "prediction": prediction_256,
        "boxes": selected_boxes,
        "scores": selected_scores,
        "model_height": model_image.shape[-2],
        "model_width": model_image.shape[-1],
        "intersection": result["intersection"],
        "union": result["union"],
        "iou": result["pet_iou"],
        "has_pet": bool((original_trimap == 1).any()),
    }


def draw_overlay(ax, image, mask, color):
    ax.imshow(image)

    # Transparent overlay on the selected mask pixels.
    overlay = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE, 4),
        dtype=np.float32,
    )

    overlay[mask.astype(bool), :3] = color
    overlay[mask.astype(bool), 3] = 0.48

    ax.imshow(overlay)
    ax.set_xticks([])
    ax.set_yticks([])


def save_figure(rows, filename, title):
    fig, axes = plt.subplots(
        len(rows),
        3,
        figsize=(13, 4 * len(rows)),
        squeeze=False,
    )

    for row_number, record in enumerate(rows):
        image = record["image"]
        trimap = record["trimap"]
        prediction = record["prediction"]

        original_ax, gt_ax, prediction_ax = axes[
            row_number
        ]

        original_ax.imshow(image)
        original_ax.set_title(
            f"TEST index {record['index']}: Original"
        )

        draw_overlay(
            gt_ax,
            image,
            trimap == 1,
            color=(0.15, 0.9, 0.25),
        )

        # Ground-truth border is shown separately.
        border_overlay = np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE, 4),
            dtype=np.float32,
        )
        border_overlay[trimap == 3] = [
            1.0, 0.72, 0.05, 0.4
        ]
        gt_ax.imshow(border_overlay)

        gt_ax.set_title(
            "Ground truth: Green=Pet, Gold=Ignored Border"
        )

        draw_overlay(
            prediction_ax,
            image,
            prediction,
            color=(0.1, 0.55, 1.0),
        )

        # Convert box coordinates from the model
        # input resolution to the 256x256 display.
        scale_x = (
            IMAGE_SIZE / record["model_width"]
        )
        scale_y = (
            IMAGE_SIZE / record["model_height"]
        )

        for box, score in zip(
            record["boxes"],
            record["scores"],
        ):
            xmin, ymin, xmax, ymax = box

            prediction_ax.add_patch(
                Rectangle(
                    (xmin * scale_x, ymin * scale_y),
                    (xmax - xmin) * scale_x,
                    (ymax - ymin) * scale_y,
                    fill=False,
                    edgecolor="cyan",
                    linewidth=1.5,
                )
            )

        iou = record["iou"]

        prediction_ax.set_title(
            f"Mask R-CNN: Pet IoU={iou:.3f}"
            if iou is not None
            else "Mask R-CNN: undefined IoU"
        )

        for ax in axes[row_number]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.975)
    )

    output_path = OUTPUT_DIR / filename

    fig.savefig(
        output_path,
        dpi=170,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("Saved:", output_path)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA required for this demonstration."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device("cuda")

    model = load_model(device)

    score_threshold, mask_threshold = (
        load_thresholds()
    )

    print("Selected checkpoint: epoch 7")
    print("Confidence threshold:", score_threshold)
    print("Mask threshold:", mask_threshold)

    dataset = OxfordIIITPet(
        root="data",
        split="test",
        target_types="segmentation",
        download=False,
    )

    all_examples = []
    indices = VALID_EXAMPLES + INVALID_EXAMPLES

    for index in indices:
        print("Evaluating example:", index)

        result = evaluate_example(
            dataset,
            index,
            model,
            device,
            score_threshold,
            mask_threshold,
        )

        all_examples.append(result)

    valid_rows = [
        r for r in all_examples
        if r["index"] in VALID_EXAMPLES
    ]

    invalid_rows = [
        r for r in all_examples
        if r["index"] in INVALID_EXAMPLES
    ]

    if not all(r["has_pet"] for r in valid_rows):
        raise RuntimeError(
            "A designated valid example lacks pet labels."
        )

    if any(r["has_pet"] for r in invalid_rows):
        raise RuntimeError(
            "A designated invalid example has pet labels."
        )

    save_figure(
        valid_rows,
        "final_test_predictions.png",
        "Mask R-CNN: Selected TEST Examples",
    )

    save_figure(
        invalid_rows,
        "invalid_annotation_examples.png",
        "Annotation Limitation: Visible Pets Without Pet Labels",
    )

    csv_path = (
        OUTPUT_DIR / "prediction_examples.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "original_test_index",
                "has_pet_annotation",
                "intersection",
                "union",
                "pet_iou",
                "num_retained_detections",
            ],
        )
        writer.writeheader()

        for record in all_examples:
            writer.writerow({
                "original_test_index": record["index"],
                "has_pet_annotation": record["has_pet"],
                "intersection": record["intersection"],
                "union": record["union"],
                "pet_iou": record["iou"],
                "num_retained_detections": len(
                    record["scores"]
                ),
            })

    print("Saved:", csv_path)
    print("Visualization generation completed.")


if __name__ == "__main__":
    main()
