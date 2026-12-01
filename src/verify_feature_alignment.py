
import numpy as np
from pathlib import Path

from src.dataset import load_dataset
from src.handcrafted import get_handcrafted_feature_names

FEATURE_DIR = Path("features/baseline_128")

for split in ("train", "val", "test"):
    dataset = load_dataset(split)

    X = np.load(
        FEATURE_DIR / f"{split}_handcrafted_full.npy",
        mmap_mode="r"
    )
    y = np.load(
        FEATURE_DIR / f"{split}_labels_full.npy"
    )

    assert X.shape == (len(dataset), 8542)
    assert y.shape == (len(dataset),)

    # Compare saved labels with shared dataset ordering.
    for i in range(len(dataset)):
        _, original_label = dataset[i]
        assert y[i] == original_label, (
            f"Label mismatch at {split}[{i}]"
        )

    print(
        f"{split.upper()}: "
        f"{X.shape} | Labels aligned"
    )

names = get_handcrafted_feature_names(size=128)
assert len(names) == 8542

print("\nAll feature matrices and labels verified!")
