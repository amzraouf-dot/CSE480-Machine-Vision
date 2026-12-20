
from pathlib import Path
import csv

import numpy as np
from torchvision.datasets import OxfordIIITPet
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = PROJECT_ROOT / "splits"

OUTPUT_DIR = PROJECT_ROOT / "results" / "tables"

CSV_PATH = OUTPUT_DIR / "invalid_segmentation_annotations.csv"


def has_valid_foreground(trimap):
    """Check whether the annotation contains pet pixels."""

    trimap = np.asarray(trimap)

    return bool(np.any(trimap == 1))


def get_valid_indices(split):

    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")

    official_split = (
        "test" if split == "test" else "trainval"
    )

    dataset = OxfordIIITPet(
        root=DATA_DIR,
        split=official_split,
        target_types="segmentation",
        download=False
    )

    original_indices = np.load(
        SPLITS_DIR / f"{split}_indices.npy"
    )

    valid_indices = []
    invalid_records = []

    for index in tqdm(
        original_indices,
        desc=f"Checking {split.upper()} masks"
    ):

        image, trimap = dataset[int(index)]
        trimap = np.asarray(trimap)

        if has_valid_foreground(trimap):

            valid_indices.append(int(index))

        else:

            invalid_records.append({
                "split": split,
                "original_index": int(index),
                "pet_pixels": int(
                    np.count_nonzero(trimap == 1)
                ),
                "background_pixels": int(
                    np.count_nonzero(trimap == 2)
                ),
                "border_pixels": int(
                    np.count_nonzero(trimap == 3)
                ),
                "reason": "Missing pet foreground"
            })

    return (
        np.asarray(valid_indices, dtype=np.int64),
        invalid_records
    )


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_invalid = []

    for split in ("train", "val", "test"):

        valid_indices, invalid_records = (
            get_valid_indices(split)
        )

        all_invalid.extend(invalid_records)

        # Save separate segmentation indices.
        # Never overwrite Milestone 1 split files.
        output_path = (
            SPLITS_DIR /
            f"segmentation_{split}_indices.npy"
        )

        np.save(output_path, valid_indices)

        print(f"\n{split.upper()}")
        print("Valid samples:", len(valid_indices))
        print("Excluded samples:", len(invalid_records))
        print("Saved:", output_path.name)

    fieldnames = [
        "split",
        "original_index",
        "pet_pixels",
        "background_pixels",
        "border_pixels",
        "reason"
    ]

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_invalid)

    print("\nTotal excluded:", len(all_invalid))
    print("Exclusion report:", CSV_PATH)
    print("Original Milestone 1 splits preserved.")


if __name__ == "__main__":
    main()
