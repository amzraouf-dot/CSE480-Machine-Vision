
from pathlib import Path
from time import perf_counter

import numpy as np

from src.nearest_neighbor import predict_1nn


FEATURE_DIR = Path("features/baseline_128")

DESCRIPTORS = (
    "color",
    "lbp",
    "glcm",
    "pooled_hog",
)


def load_features(split):
    parts = []

    for name in DESCRIPTORS:
        path = FEATURE_DIR / f"{split}_{name}_full.npy"
        parts.append(np.load(path))

    X = np.concatenate(parts, axis=1)

    y = np.load(
        FEATURE_DIR / f"{split}_labels_full.npy"
    )

    return X, y


def main():
    print("Loading TRAIN and VAL features...")

    X_train, y_train = load_features("train")
    X_val, y_val = load_features("val")

    print("TRAIN:", X_train.shape)
    print("VAL:", X_val.shape)

    assert X_train.shape == (2944, 442)
    assert X_val.shape == (736, 442)

    print("\nRunning Student 3's 1-NN classifier...")

    start = perf_counter()

    predictions = predict_1nn(
        X_train,
        y_train,
        X_val,
        metric="euclidean"
    )

    elapsed = perf_counter() - start

    correct = np.sum(predictions == y_val)
    accuracy = correct / len(y_val)

    print("\n========== BASELINE RESULT ==========")
    print(f"Correct: {correct}/{len(y_val)}")
    print(f"VAL accuracy: {accuracy * 100:.2f}%")
    print(f"Prediction time: {elapsed:.2f} seconds")
    print("Preprocessing: resize-only, 128x128")
    print("Features: 442")


if __name__ == "__main__":
    main()
