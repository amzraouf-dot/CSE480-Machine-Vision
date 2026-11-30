
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from src.dataset import load_dataset
from src.handcrafted import extract_handcrafted_sets
from src.nearest_neighbor import predict_1nn

from src.preprocessing import (
    mean_filter,
    gaussian_filter,
    median_filter,
    histogram_equalization,
    contrast_stretching,
    intensity_normalization,
    resize_image,
)


DESCRIPTORS = (
    "color",
    "lbp",
    "glcm",
    "pooled_hog",
)

CONFIGS = {
    "baseline": 128,
    "mean": 128,
    "gaussian": 128,
    "median": 128,
    "equalization": 128,
    "stretching": 128,
    "normalization": 128,
    "resize_96": 96,
    "resize_64": 64,
}

OUTPUT = Path("results/tables/preprocessing_comparison.csv")


def preprocess(image, config, size):
    # Baseline: the handcrafted extractor performs resizing.
    if config == "baseline":
        return image

    if config.startswith("resize_"):
        return image

    # Keep resolution fixed before applying the selected
    # preprocessing operation.
    image = resize_image(image, size=size)

    if config == "mean":
        return mean_filter(image, kernel_size=3)

    if config == "gaussian":
        return gaussian_filter(
            image, kernel_size=3, sigma=1.0
        )

    if config == "median":
        return median_filter(image, kernel_size=3)

    if config == "equalization":
        return histogram_equalization(image)

    if config == "stretching":
        return contrast_stretching(image)

    if config == "normalization":
        return intensity_normalization(image)

    raise ValueError(f"Unknown configuration: {config}")


def extract_split(split, config, size):
    dataset = load_dataset(split)

    vectors = []
    labels = []

    start = perf_counter()

    for i in range(len(dataset)):
        pil_image, label = dataset[i]

        image = np.asarray(
            pil_image.convert("RGB"),
            dtype=np.uint8
        )

        processed = preprocess(image, config, size)

        features = extract_handcrafted_sets(
            processed, size=size
        )

        # Fixed descriptor combination: 442 dimensions.
        vector = np.concatenate([
            np.asarray(features[name], dtype=np.float32)
            for name in DESCRIPTORS
        ])

        if vector.shape != (442,):
            raise ValueError("Unexpected feature dimensions")

        if not np.all(np.isfinite(vector)):
            raise ValueError(
                f"Non-finite features at {split}[{i}]"
            )

        vectors.append(vector)
        labels.append(int(label))

        if (i + 1) % 500 == 0:
            print(f"  {split}: {i + 1}/{len(dataset)}")

    elapsed = perf_counter() - start

    X = np.stack(vectors)
    y = np.asarray(labels, dtype=np.int64)

    return X, y, elapsed / len(dataset)


def run_experiment(config):
    size = CONFIGS[config]

    print(f"\n===== {config.upper()} ({size}x{size}) =====")

    X_train, y_train, train_time = extract_split(
        "train", config, size
    )

    X_val, y_val, val_time = extract_split(
        "val", config, size
    )

    # Student 3's classifier standardizes from TRAIN only.
    start = perf_counter()

    predictions = predict_1nn(
        X_train,
        y_train,
        X_val,
        metric="euclidean"
    )

    prediction_time = perf_counter() - start

    correct = int(np.sum(predictions == y_val))
    accuracy = correct / len(y_val)

    avg_extraction_time = (
        train_time * len(y_train)
        + val_time * len(y_val)
    ) / (len(y_train) + len(y_val))

    print(f"\nConfiguration: {config}")
    print(f"Resolution: {size}x{size}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Correct: {correct}/{len(y_val)}")
    print(f"VAL accuracy: {accuracy * 100:.2f}%")
    print(
        f"Average extraction time: "
        f"{avg_extraction_time:.4f} s/image"
    )
    print(f"Prediction time: {prediction_time:.3f} s")

    return {
        "configuration": config,
        "resolution": size,
        "features": X_train.shape[1],
        "correct": correct,
        "val_images": len(y_val),
        "val_accuracy": accuracy,
        "val_accuracy_percent": round(accuracy * 100, 4),
        "extraction_seconds_per_image": round(
            avg_extraction_time, 6
        ),
        "prediction_seconds": round(prediction_time, 6),
    }


def save_result(result):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    rows_by_config = {}

    if OUTPUT.exists():
        with OUTPUT.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows_by_config[row["configuration"]] = row

    rows_by_config[result["configuration"]] = result

    fields = list(result.keys())

    with OUTPUT.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for config in CONFIGS:
            if config in rows_by_config:
                writer.writerow(rows_by_config[config])

    print(f"Result saved to: {OUTPUT}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        choices=[*CONFIGS.keys(), "all"],
        default="baseline"
    )

    args = parser.parse_args()

    selected = (
        list(CONFIGS)
        if args.config == "all"
        else [args.config]
    )

    for config in selected:
        result = run_experiment(config)
        save_result(result)


if __name__ == "__main__":
    main()
