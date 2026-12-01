
from pathlib import Path
import json

import numpy as np

from src.dataset import load_dataset
from src.handcrafted import get_handcrafted_feature_names


FEATURE_DIR = Path("features/baseline_96")

DESCRIPTORS = (
    "color",
    "lbp",
    "glcm",
    "hog",
    "pooled_hog",
)

EXPECTED_DIMS = (88, 170, 40, 4356, 144)


def main():
    for split in ("train", "val", "test"):
        dataset = load_dataset(split)

        X = np.load(
            FEATURE_DIR / f"{split}_handcrafted_full.npy",
            mmap_mode="r"
        )

        y = np.load(
            FEATURE_DIR / f"{split}_labels_full.npy"
        )

        assert X.shape == (len(dataset), 4798)
        assert y.shape == (len(dataset),)

        parts = [
            np.load(
                FEATURE_DIR / f"{split}_{name}_full.npy",
                mmap_mode="r"
            )
            for name in DESCRIPTORS
        ]

        for part, dims in zip(parts, EXPECTED_DIMS):
            assert part.shape == (len(dataset), dims)

        # Verify combined feature column ordering.
        start = 0
        for part, dims in zip(parts, EXPECTED_DIMS):
            assert np.array_equal(
                X[:, start:start + dims],
                part
            )
            start += dims

        # Verify saved labels follow the shared loader.
        for i in range(len(dataset)):
            _, label = dataset[i]
            assert y[i] == label

        print(f"{split.upper()}: {X.shape} verified")

    names = get_handcrafted_feature_names(size=96)

    with open(
        "features/handcrafted_dictionary_96.json",
        encoding="utf-8"
    ) as f:
        dictionary = json.load(f)

    assert len(names) == len(dictionary) == 4798

    for i, (name, entry) in enumerate(zip(names, dictionary)):
        assert entry["index"] == i
        assert entry["name"] == name

    print("\nAll final feature matrices verified!")


if __name__ == "__main__":
    main()
