from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision import transforms
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = PROJECT_ROOT / "splits"

IMAGE_SIZE = 256

CLASS_NAMES = {
    0: "Pet",
    1: "Background",
    2: "Border"
}


class SemanticPetDataset(Dataset):

    def __init__(self, split="train", image_size=IMAGE_SIZE):

        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")

        self.split = split
        self.image_size = image_size

        official_split = (
            "test" if split == "test" else "trainval"
        )

        dataset = OxfordIIITPet(
            root=DATA_DIR,
            split=official_split,
            target_types="segmentation",
            download=False
        )

        # Reuse the exact Milestone 1 indices
        indices = np.load(
            SPLITS_DIR / f"{split}_indices.npy"
        )

        self.dataset = Subset(
            dataset, indices.tolist()
        )

        # ImageNet normalization for pretrained encoder
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        image, mask = self.dataset[idx]

        image = image.convert("RGB")

        # Resize image
        image = TF.resize(
            image,
            (self.image_size, self.image_size),
            interpolation=InterpolationMode.BILINEAR
        )

        # Resize mask without changing class values
        mask = TF.resize(
            mask,
            (self.image_size, self.image_size),
            interpolation=InterpolationMode.NEAREST
        )

        # Apply synchronized augmentation to TRAIN only
        if self.split == "train":

            if torch.rand(1).item() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

        # Convert image to normalized tensor
        image = TF.to_tensor(image)
        image = self.normalize(image)

        # Convert mask values from 1,2,3 to 0,1,2
        mask = np.array(mask, dtype=np.int64)
        mask = torch.from_numpy(mask - 1)

        return image, mask


if __name__ == "__main__":

    for split in ("train", "val", "test"):

        dataset = SemanticPetDataset(split)

        image, mask = dataset[0]

        print(f"\n{split.upper()}")
        print(f"Dataset size: {len(dataset)}")
        print(f"Image shape: {image.shape}")
        print(f"Mask shape: {mask.shape}")
        print(f"Image dtype: {image.dtype}")
        print(f"Mask dtype: {mask.dtype}")
        print(f"Mask classes: {torch.unique(mask).tolist()}")

        assert image.shape == (3, 256, 256)
        assert mask.shape == (256, 256)
        assert mask.dtype == torch.long
        assert set(torch.unique(mask).tolist()).issubset(
            {0, 1, 2}
        )

    print("\nAll dataset checks passed successfully!")