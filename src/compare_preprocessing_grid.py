
import argparse
import csv
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from src.dataset import load_dataset
from src.handcrafted import extract_handcrafted_sets
from src.nearest_neighbor import predict_1nn

from src.preprocessing import (
    resize_image,
    mean_filter,
    gaussian_filter,
    median_filter,
    histogram_equalization,
    contrast_stretching,
    intensity_normalization,
)


RESOLUTIONS = (64, 96, 128)
FILTERS = ("none", "mean", "gaussian", "median")
CONTRASTS = ("none", "equalization", "stretching")
NORMALIZATIONS = ("off", "on")

DESCRIPTORS = (
    "color",
    "lbp",
    "glcm",
    "pooled_hog",
)

CONFIGS = list(product(
    RESOLUTIONS,
    FILTERS,
    CONTRASTS,
    NORMALIZATIONS,
))

OUTPUT = Path(
    "results/tables/preprocessing_grid_72.csv"
)

TOP10 = Path(
    "results/tables/preprocessing_top10.csv"
)


def config_name(config):
    size, filtering, contrast, normalization = config

    return (
        f"{size}_{filtering}_{contrast}_"
        f"norm_{normalization}"
    )


def preprocess(image, config):
    size, filtering, contrast, normalization = config

    image = resize_image(image, size=size)

    if filtering == "mean":
        image = mean_filter(image, kernel_size=3)

    elif filtering == "gaussian":
        image = gaussian_filter(
            image, kernel_size=3, sigma=1.0
        )

    elif filtering == "median":
        image = median_filter(image, kernel_size=3)

    if contrast == "equalization":
        image = histogram_equalization(image)

    elif contrast == "stretching":
        image = contrast_stretching(image)

    if normalization == "on":
        image = intensity_normalization(image)

    return image


def extract_split(dataset, split, config):

    size = config[0]

    vectors = []
    labels = []

    start = perf_counter()

    for i in range(len(dataset)):

        pil_image, label = dataset[i]

        image = np.asarray(
            pil_image.convert("RGB"),
            dtype=np.uint8
        )

        processed = preprocess(image, config)

        features = extract_handcrafted_sets(
            processed, size=size
        )

        vector = np.concatenate([
            np.asarray(features[name], dtype=np.float32)
            for name in DESCRIPTORS
        ])

        if vector.shape != (442,):
            raise ValueError(
                f"Unexpected feature shape: {vector.shape}"
            )

        if not np.all(np.isfinite(vector)):
            raise ValueError(
                f"Non-finite features at {split}[{i}]"
            )

        vectors.append(vector)
        labels.append(int(label))

        if (i + 1) % 500 == 0:
            print(
                f"  {split}: {i + 1}/{len(dataset)}",
                flush=True
            )

    elapsed = perf_counter() - start

    return (
        np.stack(vectors),
        np.asarray(labels, dtype=np.int64),
        elapsed
    )


def macro_f1_score(y_true, y_pred):

    scores = []

    for label in np.unique(y_true):

        tp = np.sum(
            (y_true == label) & (y_pred == label)
        )

        fp = np.sum(
            (y_true != label) & (y_pred == label)
        )

        fn = np.sum(
            (y_true == label) & (y_pred != label)
        )

        denominator = 2 * tp + fp + fn

        score = (
            2 * tp / denominator
            if denominator > 0
            else 0.0
        )

        scores.append(score)

    return float(np.mean(scores))


def run_experiment(config, train_dataset, val_dataset):

    size, filtering, contrast, normalization = config

    print(f"\nConfiguration: {config_name(config)}")

    X_train, y_train, train_time = extract_split(
        train_dataset, "TRAIN", config
    )

    X_val, y_val, val_time = extract_split(
        val_dataset, "VAL", config
    )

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

    macro_f1 = macro_f1_score(
        y_val, predictions
    )

    extraction_time = (
        train_time + val_time
    ) / (len(y_train) + len(y_val))

    result = {
        "configuration": config_name(config),
        "resolution": size,
        "filter": filtering,
        "contrast": contrast,
        "normalization": normalization,
        "features": X_train.shape[1],
        "train_images": len(y_train),
        "val_images": len(y_val),
        "correct": correct,
        "val_accuracy": accuracy,
        "val_accuracy_percent": round(
            accuracy * 100, 4
        ),
        "val_macro_f1_percent": round(
            macro_f1 * 100, 4
        ),
        "extraction_seconds_per_image": round(
            extraction_time, 6
        ),
        "prediction_seconds": round(
            prediction_time, 6
        ),
    }

    print(f"Correct: {correct}/{len(y_val)}")
    print(f"VAL accuracy: {accuracy * 100:.2f}%")
    print(f"Macro-F1: {macro_f1 * 100:.2f}%")
    print(
        f"Extraction: "
        f"{extraction_time * 1000:.3f} ms/image"
    )

    return result


def read_results():

    if not OUTPUT.exists():
        return {}

    with OUTPUT.open(
        newline="", encoding="utf-8"
    ) as f:

        return {
            row["configuration"]: row
            for row in csv.DictReader(f)
        }


def write_csv(path, rows):

    if not rows:
        return

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(path)


def save_result(result):

    results = read_results()

    results[result["configuration"]] = result

    ordered = [
        results[config_name(config)]
        for config in CONFIGS
        if config_name(config) in results
    ]

    write_csv(OUTPUT, ordered)

    print(f"Saved: {OUTPUT}")


def rank_results():

    results = list(read_results().values())

    ranked = sorted(
        results,
        key=lambda row: (
            -int(row["correct"]),
            float(row["extraction_seconds_per_image"]),
            row["configuration"],
        )
    )

    write_csv(TOP10, ranked[:10])

    print("\n========== BEST CONFIGURATIONS ==========")

    for i, row in enumerate(ranked[:10], start=1):

        print(
            f"{i}. {row['configuration']} | "
            f"{float(row['val_accuracy_percent']):.2f}%"
        )

    print(f"\nCompleted: {len(results)}/72")

    if len(results) == 72:
        print("FULL GRID SEARCH COMPLETE")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--list",
        action="store_true"
    )

    parser.add_argument(
        "--config",
        choices=[
            config_name(config)
            for config in CONFIGS
        ]
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    assert len(CONFIGS) == 72
    assert len(set(CONFIGS)) == 72

    if args.list:

        for i, config in enumerate(CONFIGS, start=1):
            print(f"{i:02d}. {config_name(config)}")

        print("\nTotal configurations: 72")
        return

    completed = read_results()

    selected = [
        config for config in CONFIGS
        if config_name(config) not in completed
        and (
            args.config is None
            or config_name(config) == args.config
        )
    ]

    if args.limit is not None:

        if args.limit < 1:
            parser.error("--limit must be positive")

        selected = selected[:args.limit]

    print(f"Total configurations: {len(CONFIGS)}")
    print(f"Already completed: {len(completed)}")
    print(f"Selected for this run: {len(selected)}")

    if not selected:
        rank_results()
        return

    train_dataset = load_dataset("train")
    val_dataset = load_dataset("val")

    assert len(train_dataset) == 2944
    assert len(val_dataset) == 736

    for config in selected:

        progress = len(read_results()) + 1

        print("\n" + "=" * 55)
        print(f"PROGRESS: {progress}/72")
        print("=" * 55)

        result = run_experiment(
            config,
            train_dataset,
            val_dataset
        )

        save_result(result)

    rank_results()


if __name__ == "__main__":
    main()
