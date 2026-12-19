
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from src.instance_dataset import PetInstanceDataset
from src.instance_model import build_instance_model


def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load a valid training sample
    dataset = PetInstanceDataset(
        split="train",
        include_border=False,
        valid_only=True
    )

    image, target = dataset[0]

    # Initialize model before fine-tuning
    model = build_instance_model().to(device)

    model.eval()

    # Perform inference
    with torch.inference_mode():

        prediction = model(
            [image.to(device)]
        )[0]

    prediction = {
        key: value.cpu()
        for key, value in prediction.items()
    }

    # Convert image tensor to display format
    rgb_image = image.permute(1, 2, 0).numpy()

    gt_mask = target["masks"][0].numpy()

    confidence_threshold = 0.5
    mask_threshold = 0.5

    scores = prediction["scores"]

    keep = scores >= confidence_threshold

    boxes = prediction["boxes"][keep]
    masks = prediction["masks"][keep]
    scores = scores[keep]

    print("Total detections:",
          len(prediction["boxes"]))

    print("Retained detections:", len(boxes))

    print("Maximum confidence:",
          prediction["scores"].max().item()
          if len(prediction["scores"]) > 0
          else 0.0)

    # Combine retained instance masks
    predicted_mask = np.zeros(
        gt_mask.shape,
        dtype=bool
    )

    for mask in masks:

        binary_mask = (
            mask[0].numpy() >= mask_threshold
        )

        predicted_mask |= binary_mask

    # Calculate illustrative pet IoU
    ground_truth = gt_mask.astype(bool)

    intersection = np.logical_and(
        predicted_mask,
        ground_truth
    ).sum()

    union = np.logical_or(
        predicted_mask,
        ground_truth
    ).sum()

    iou = intersection / union if union > 0 else 0.0

    print(f"Sample pet IoU: {iou:.4f}")

    # Visualize predictions and ground truth
    fig, axes = plt.subplots(
        1, 4, figsize=(18, 5)
    )

    axes[0].imshow(rgb_image)
    axes[0].set_title("Original Image")

    axes[1].imshow(
        gt_mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Ground Truth Mask")

    axes[2].imshow(rgb_image)

    for box, score in zip(boxes, scores):

        xmin, ymin, xmax, ymax = box.tolist()

        rectangle = patches.Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            linewidth=2,
            edgecolor="lime",
            facecolor="none"
        )

        axes[2].add_patch(rectangle)

        axes[2].text(
            xmin,
            ymin,
            f"Pet {score.item():.2f}",
            color="white",
            fontsize=9,
            bbox={
                "facecolor": "green",
                "alpha": 0.8
            }
        )

    axes[2].set_title("Predicted Boxes")

    axes[3].imshow(
        predicted_mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[3].set_title(
        f"Predicted Mask | IoU={iou:.3f}"
    )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        "Mask R-CNN Before Fine-Tuning",
        fontsize=15
    )

    plt.tight_layout()

    output_dir = Path(
        "results/figures/instance_segmentation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "before_finetuning.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("Figure saved:", output_path)

    plt.show()


if __name__ == "__main__":
    main()
