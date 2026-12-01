
import numpy as np

from src.dataset import load_dataset
from src.preprocessing import resize_image


def load_visualization_image(index=0, size=96):
    """
    Load one image from the official TRAIN split.

    All visualizations use the same shared
    dataset loader and preprocessing resolution.
    """

    dataset = load_dataset("train")

    pil_image, label = dataset[index]

    image = np.asarray(
        pil_image.convert("RGB"),
        dtype=np.uint8
    )

    image = resize_image(image, size)

    return image, label
