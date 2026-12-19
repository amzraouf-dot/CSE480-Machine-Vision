
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms.functional import to_tensor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = PROJECT_ROOT / "splits"


class PetInstanceDataset(Dataset):

    def __init__(
        self,
        split="train",
        include_border=False,
        valid_only=True
    ):

        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")

        self.split = split
        self.include_border = include_border
        self.valid_only = valid_only

        # Preserve the original official dataset organization
        official_split = (
            "test" if split == "test" else "trainval"
        )

        # Load images with segmentation annotations
        self.dataset = OxfordIIITPet(
            root=DATA_DIR,
            split=official_split,
            target_types="segmentation",
            download=False
        )

        # Select original or segmentation-specific indices
        if self.valid_only:
            index_filename = f"segmentation_{split}_indices.npy"
        else:
            index_filename = f"{split}_indices.npy"

        self.indices = np.load(
            SPLITS_DIR / index_filename
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        # Load image and its corresponding trimap
        original_index = int(self.indices[index])
        image, trimap = self.dataset[original_index]

        # Convert annotation to a NumPy array
        trimap = np.array(trimap)

        # Validate annotation
        if trimap.ndim != 2:
            raise ValueError(
                "Expected a single-channel trimap."
            )

        if not np.isin(trimap, [1, 2, 3]).all():
            raise ValueError(
                "Unexpected trimap pixel values."
            )

        # Convert trimap into a binary instance mask
        if self.include_border:
            mask = (trimap == 1) | (trimap == 3)
        else:
            mask = trimap == 1

        mask = mask.astype(np.uint8)

        # Locate foreground coordinates
        ys, xs = np.where(mask == 1)

        if len(xs) == 0:
            raise ValueError(
                f"Empty foreground mask at index {original_index}"
            )

        # Generate bounding box
        xmin = int(xs.min())
        ymin = int(ys.min())
        xmax = int(xs.max()) + 1
        ymax = int(ys.max()) + 1

        # Convert image to a floating-point tensor
        image = to_tensor(image)

        # Check image and mask alignment
        if tuple(image.shape[-2:]) != mask.shape:
            raise ValueError(
                "Image and mask dimensions differ."
            )

        # Build Mask R-CNN target dictionary
        target = {
            "boxes": torch.tensor(
                [[xmin, ymin, xmax, ymax]],
                dtype=torch.float32
            ),

            "labels": torch.tensor(
                [1],
                dtype=torch.int64
            ),

            "masks": torch.tensor(
                mask[None, :, :],
                dtype=torch.uint8
            ),

            "image_id": torch.tensor(
                original_index,
                dtype=torch.int64
            ),

            "area": torch.tensor(
                [mask.sum()],
                dtype=torch.float32
            ),

            "iscrowd": torch.tensor(
                [0],
                dtype=torch.int64
            )
        }

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


if __name__ == "__main__":

    print("INSTANCE SEGMENTATION DATASET")
    print("Using filtered segmentation indices")
    print("Border pixels excluded from foreground\n")

    for split in ("train", "val", "test"):

        dataset = PetInstanceDataset(
            split=split,
            include_border=False,
            valid_only=True
        )

        print(f"{split.upper()}: {len(dataset)} images")

    dataset = PetInstanceDataset(
        split="train",
        include_border=False,
        valid_only=True
    )

    image, target = dataset[0]

    print("\nFirst TRAIN sample:")
    print("Image shape:", image.shape)
    print("Image dtype:", image.dtype)
    print(
        "Image range:",
        image.min().item(),
        image.max().item()
    )

    for key, value in target.items():
        print(
            key,
            "| Shape:", value.shape,
            "| Type:", value.dtype
        )

    print("\nBounding box:", target["boxes"])
    print("Label:", target["labels"])
    print("Mask values:", torch.unique(target["masks"]))
    print("Mask area:", target["area"])

    print("\nDataset sample loaded successfully!")
