
from pathlib import Path
import numpy as np
from torch.utils.data import Subset
from torchvision.datasets import OxfordIIITPet

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = PROJECT_ROOT / "splits"


def load_dataset(split="train", transform=None):
    """
    Load the Oxford-IIIT Pet dataset using shared split indices.

    split: "train", "val", or "test"
    transform: optional image transformation
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")

    official_split = "test" if split == "test" else "trainval"

    dataset = OxfordIIITPet(
        root=DATA_DIR,
        split=official_split,
        target_types="category",
        transform=transform,
        download=False
    )

    indices = np.load(SPLITS_DIR / f"{split}_indices.npy")
    return Subset(dataset, indices.tolist())


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        dataset = load_dataset(split)
        image, label = dataset[0]

        print(
            f"{split.upper()}: {len(dataset)} images | "
            f"First image: {image.size} | Label: {label}"
        )
