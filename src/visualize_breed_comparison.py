
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

from src.dataset import load_dataset
from src.preprocessing import resize_image
from src.color_features import normalized_histogram
from src.lbp import uniform_lbp_map, lbp_histogram
from src.glcm import compute_glcm, glcm_statistics


OUTPUT_DIR = Path("results/figures/breed_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIZE = 96
NUM_BREEDS = 3


def main():

    dataset = load_dataset("train")

    # Select examples with distinct class labels.
    samples = []
    selected_labels = set()

    for i in range(len(dataset)):

        pil_image, label = dataset[i]
        label = int(label)

        if label in selected_labels:
            continue

        image = np.asarray(
            pil_image.convert("RGB"),
            dtype=np.uint8
        )

        image = resize_image(image, SIZE)

        samples.append((image, label))
        selected_labels.add(label)

        if len(samples) == NUM_BREEDS:
            break

    if len(samples) != NUM_BREEDS:
        raise RuntimeError(
            "Not enough distinct breeds found."
        )

    fig, axes = plt.subplots(
        NUM_BREEDS,
        4,
        figsize=(16, 11),
        constrained_layout=True
    )

    for row, (image, label) in enumerate(samples):

        # Original image
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"Breed class {label}")
        axes[row, 0].axis("off")

        # Red-channel colour histogram
        color_hist = normalized_histogram(
            image[:, :, 0],
            bins=16,
            levels=256
        )

        axes[row, 1].bar(
            np.arange(16),
            color_hist,
            color="red"
        )

        axes[row, 1].set_title("Red Histogram")
        axes[row, 1].set_xlabel("Bin")
        axes[row, 1].set_ylabel("Frequency")

        # Uniform LBP histogram
        lbp_map = uniform_lbp_map(image)
        lbp_hist = lbp_histogram(lbp_map)

        axes[row, 2].bar(
            np.arange(10),
            lbp_hist,
            color="steelblue"
        )

        axes[row, 2].set_title("LBP Histogram")
        axes[row, 2].set_xlabel("LBP Bin")
        axes[row, 2].set_ylabel("Frequency")

        # GLCM statistics for distance 1, angle 0
        glcm = compute_glcm(
            image,
            distance=1,
            angle=0,
            levels=16
        )

        stats = glcm_statistics(glcm)

        statistic_names = [
            "Contrast",
            "Homogeneity",
            "Energy",
            "Correlation",
            "Entropy"
        ]

        axes[row, 3].axis("off")

        text = "\n".join(
            f"{name}: {value:.4f}"
            for name, value in zip(
                statistic_names, stats
            )
        )

        axes[row, 3].text(
            0.05,
            0.9,
            text,
            fontsize=11,
            va="top",
            family="monospace"
        )

        axes[row, 3].set_title(
            "GLCM Statistics (d=1, 0 degrees)"
        )

        print(
            f"Selected breed class {label}"
        )

    fig.suptitle(
        "Oxford-IIIT Pet - Handcrafted Features "
        "Across Different Breeds",
        fontsize=15
    )

    output_path = (
        OUTPUT_DIR / "breed_feature_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


if __name__ == "__main__":
    main()
