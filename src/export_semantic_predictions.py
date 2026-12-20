from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.semantic_dataset import SemanticPetDataset
from src.semantic_model import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results/semantic_segmentation/tune_lr_low/best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results/semantic_segmentation/comparison_masks"
)

TEST_INDICES = [0, 100, 500, 2000]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Match the shared binary IoU evaluation.
    device = torch.device("cpu")

    dataset = SemanticPetDataset(
        split="test",
        image_size=256
    )

    assert len(dataset) == 3669

    index_mapping = {
        int(original_idx): subset_idx
        for subset_idx, original_idx
        in enumerate(dataset.dataset.indices)
    }

    model = build_model(pretrained=False).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["epoch"] == 20

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Device:", device)
    print("Loaded final epoch-20 checkpoint.")

    with torch.inference_mode():

        for original_idx in TEST_INDICES:

            subset_idx = index_mapping[original_idx]

            image, _ = dataset[subset_idx]

            image = image.unsqueeze(0).to(device)

            outputs = model(image)

            prediction = (
                outputs.argmax(dim=1)
                .squeeze(0)
                .cpu()
                .numpy()
            )

            binary_mask = (
                (prediction == 0).astype(np.uint8) * 255
            )

            assert binary_mask.shape == (256, 256)
            assert np.isin(binary_mask, [0, 255]).all()

            output_path = (
                OUTPUT_DIR
                / f"unet_test_{original_idx}.png"
            )

            Image.fromarray(binary_mask).save(output_path)

            print(
                f"Saved: {output_path.name} | "
                f"Shape: {binary_mask.shape} | "
                f"Values: {np.unique(binary_mask)}"
            )

    print("\nAll prediction masks exported successfully.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()