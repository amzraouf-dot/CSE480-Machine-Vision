
from pathlib import Path
from time import perf_counter

import numpy as np

from src.nearest_neighbor import predict_1nn


def evaluate_resolution(size):
    folder = Path("features") / f"baseline_{size}"

    X_train = np.load(
        folder / "train_handcrafted_full.npy"
    )
    y_train = np.load(
        folder / "train_labels_full.npy"
    )

    X_val = np.load(
        folder / "val_handcrafted_full.npy"
    )
    y_val = np.load(
        folder / "val_labels_full.npy"
    )

    print(f"\nEvaluating {size}x{size}")
    print("TRAIN:", X_train.shape)
    print("VAL:", X_val.shape)

    start = perf_counter()

    predictions = predict_1nn(
        X_train,
        y_train,
        X_val,
        metric="euclidean"
    )

    elapsed = perf_counter() - start

    correct = int(np.sum(predictions == y_val))
    accuracy = correct / len(y_val)

    print(f"Correct: {correct}/{len(y_val)}")
    print(f"VAL accuracy: {accuracy * 100:.2f}%")
    print(f"Prediction time: {elapsed:.3f} seconds")

    return accuracy


def main():
    accuracy_128 = evaluate_resolution(128)
    accuracy_96 = evaluate_resolution(96)

    print("\n===== COMPARISON =====")
    print(f"128x128: {accuracy_128 * 100:.2f}%")
    print(f"96x96:  {accuracy_96 * 100:.2f}%")

    if accuracy_96 > accuracy_128:
        print("Higher accuracy: 96x96")
    elif accuracy_128 > accuracy_96:
        print("Higher accuracy: 128x128")
    else:
        print("Equal accuracy: prefer 96x96 for lower cost")


if __name__ == "__main__":
    main()
