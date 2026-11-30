
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import OxfordIIITPet

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = PROJECT_ROOT / "splits"

SEED = 42

def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    # Load the official dataset without downloading again
    trainval = OxfordIIITPet(
        root=DATA_DIR,
        split="trainval",
        target_types="category",
        download=False
    )

    test = OxfordIIITPet(
        root=DATA_DIR,
        split="test",
        target_types="category",
        download=False
    )

    # Collect breed labels
    labels = np.array([
        trainval[i][1] for i in range(len(trainval))
    ])

    # Indices of the official trainval dataset
    indices = np.arange(len(trainval))

    # Stratified 80/20 split
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=SEED,
        stratify=labels
    )

    # Preserve the official TEST set
    test_idx = np.arange(len(test))

    # Save the indices
    np.save(SPLITS_DIR / "train_indices.npy", train_idx)
    np.save(SPLITS_DIR / "val_indices.npy", val_idx)
    np.save(SPLITS_DIR / "test_indices.npy", test_idx)

    print("Splits created successfully!")
    print(f"TRAIN: {len(train_idx)} images")
    print(f"VAL:   {len(val_idx)} images")
    print(f"TEST:  {len(test_idx)} images")

    # Ensure no overlap between TRAIN and VAL
    assert set(train_idx).isdisjoint(set(val_idx))
    assert len(train_idx) + len(val_idx) == len(trainval)

    print("TRAIN and VAL have no overlap.")

if __name__ == "__main__":
    main()
