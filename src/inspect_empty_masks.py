
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from torchvision.datasets import OxfordIIITPet
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = PROJECT_ROOT / "splits"

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "figures"
    / "instance_segmentation" / "empty_masks"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_split(split):

    official_split = (
        "test" if split == "test" else "trainval"
    )

    dataset = OxfordIIITPet(
        root=DATA_DIR,
        split=official_split,
        target_types="segmentation",
        download=False
    )

    indices = np.load(
        SPLITS_DIR / f"{split}_indices.npy"
    )

    invalid_count = 0

    for index in tqdm(
        indices,
        desc=f"Inspecting {split.upper()}"
    ):

        image, trimap = dataset[int(index)]

        trimap = np.array(trimap)

        pet_pixels = np.count_nonzero(trimap == 1)
        background_pixels = np.count_nonzero(trimap == 2)
        border_pixels = np.count_nonzero(trimap == 3)

        if pet_pixels > 0:
            continue

        invalid_count += 1

        print(f"\nSplit: {split.upper()}")
        print("Original index:", index)
        print("Image size:", image.size)
        print("Unique values:", np.unique(trimap))
        print("Pet pixels:", pet_pixels)
        print("Background pixels:", background_pixels)
        print("Border pixels:", border_pixels)

        # Compare the two foreground conventions
        mask_without_border = (
            trimap == 1
        ).astype(np.uint8)

        mask_with_border = (
            (trimap == 1) | (trimap == 3)
        ).astype(np.uint8)

        print(
            "Foreground if border included:",
            mask_with_border.sum()
        )

        # Save visual evidence for TRAIN and VAL
        # without inspecting TEST examples for model selection
        if split != "test":

            fig, axes = plt.subplots(
                1, 4, figsize=(16, 5)
            )

            axes[0].imshow(image)
            axes[0].set_title("Original image")

            axes[1].imshow(
                trimap,
                cmap="viridis",
                vmin=1,
                vmax=3
            )
            axes[1].set_title("Original trimap")

            axes[2].imshow(
                mask_without_border,
                cmap="gray",
                vmin=0,
                vmax=1
            )
            axes[2].set_title("Exclude border")

            axes[3].imshow(
                mask_with_border,
                cmap="gray",
                vmin=0,
                vmax=1
            )
            axes[3].set_title("Include border")

            for ax in axes:
                ax.axis("off")

            fig.suptitle(
                f"{split.upper()} - Index {index}"
            )

            plt.tight_layout()

            output_path = (
                OUTPUT_DIR / f"{split}_{index}.png"
            )

            plt.savefig(
                output_path,
                dpi=150,
                bbox_inches="tight"
            )

            plt.close(fig)

    print(
        f"\n{split.upper()} empty pet masks:"
        f" {invalid_count}"
    )


if __name__ == "__main__":

    for split in ("train", "val"):
        inspect_split(split)

    print("\nInspection completed.")
    print("Figures saved to:", OUTPUT_DIR)
