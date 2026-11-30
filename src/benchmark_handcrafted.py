
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from src.dataset import load_dataset
from src.handcrafted import extract_handcrafted_sets


SAMPLE_COUNT = 30
IMAGE_SIZE = 128


def main():
    dataset = load_dataset("train")

    count = min(SAMPLE_COUNT, len(dataset))

    print(f"Benchmarking {count} TRAIN images...")

    times = []
    feature_sizes = {}

    for i in range(count):
        pil_image, label = dataset[i]

        image = np.asarray(
            pil_image.convert("RGB"),
            dtype=np.uint8
        )

        start = perf_counter()

        features = extract_handcrafted_sets(
            image, size=IMAGE_SIZE
        )

        elapsed = perf_counter() - start
        times.append(elapsed)

        for name, vector in features.items():
            feature_sizes[name] = len(vector)

        print(
            f"Image {i+1}/{count} | "
            f"Time: {elapsed:.3f} s | "
            f"Label: {label}"
        )

    # Exclude first run from timing summary
    measured = times[1:] if len(times) > 1 else times

    avg_time = np.mean(measured)
    total_features = sum(feature_sizes.values())

    print("\n========== BENCHMARK RESULTS ==========")
    print(f"Average time per image: {avg_time:.4f} s")
    print(f"Total features per image: {total_features}")

    for name, size in feature_sizes.items():
        print(f"{name}: {size} features")

    print("\nEstimated extraction times:")

    for split in ["train", "val", "test"]:
        n = len(load_dataset(split))
        estimate_minutes = n * avg_time / 60
        print(f"{split.upper()}: {estimate_minutes:.2f} min")

    output_dir = Path("results/tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "handcrafted_benchmark.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["sample_count", count])
        writer.writerow(["resolution", IMAGE_SIZE])
        writer.writerow(["avg_seconds_per_image", avg_time])
        writer.writerow(["feature_count", total_features])

    print("\nBenchmark saved successfully.")


if __name__ == "__main__":
    main()
