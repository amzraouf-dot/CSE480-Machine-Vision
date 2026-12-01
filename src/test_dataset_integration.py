
import numpy as np

from src.dataset import load_dataset
from src.handcrafted import extract_handcrafted_features


def main():

    print("Loading official TRAIN dataset...")

    dataset = load_dataset("train")

    print("TRAIN images:", len(dataset))

    # Test the first three official training images.
    for i in range(3):

        pil_image, label = dataset[i]

        # PIL RGB image -> NumPy RGB image
        image = np.asarray(
            pil_image.convert("RGB"),
            dtype=np.uint8
        )

        features = extract_handcrafted_features(
            image,
            size=128
        )

        print(
            f"Image {i}: "
            f"shape={image.shape}, "
            f"label={label}, "
            f"features={features.shape}, "
            f"finite={np.all(np.isfinite(features))}"
        )

        assert features.shape == (8542,)
        assert np.all(np.isfinite(features))

    print("Dataset integration successful!")


if __name__ == "__main__":
    main()
