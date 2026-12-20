from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from src.semantic_dataset import SemanticPetDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "semantic_segmentation"


def denormalize(image):
    image = image.permute(1, 2, 0).numpy()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    image = image * std + mean

    return np.clip(image, 0, 1)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = SemanticPetDataset(split="val")

    # Reproducible sample selection
    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(dataset),
        size=5,
        replace=False
    )

    colors = ["#2ecc71", "#202020", "#e74c3c"]
    cmap = ListedColormap(colors)

    fig, axes = plt.subplots(5, 3, figsize=(12, 18))

    for row, idx in enumerate(indices):

        image, mask = dataset[int(idx)]

        image = denormalize(image)
        mask = mask.numpy()

        # Original image
        axes[row, 0].imshow(image)
        axes[row, 0].set_title("Original Image")

        # Ground-truth segmentation mask
        axes[row, 1].imshow(
            mask,
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest"
        )
        axes[row, 1].set_title("Ground Truth")

        # Overlay
        axes[row, 2].imshow(image)
        axes[row, 2].imshow(
            mask,
            cmap=cmap,
            vmin=0,
            vmax=2,
            alpha=0.4,
            interpolation="nearest"
        )
        axes[row, 2].set_title("Mask Overlay")

        for ax in axes[row]:
            ax.axis("off")

    legend = [
        Patch(color=colors[0], label="Pet"),
        Patch(color=colors[1], label="Background"),
        Patch(color=colors[2], label="Border")
    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=3,
        fontsize=12
    )

    fig.suptitle(
        "Oxford-IIIT Pet — Semantic Segmentation Dataset",
        fontsize=18
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])

    output_path = OUTPUT_DIR / "dataset_samples.png"

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    print(f"Visualization saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()