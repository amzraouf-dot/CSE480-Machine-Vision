
from pathlib import Path
import csv
import gc
import time

import joblib
import numpy as np
import psutil
import torch

from torch.utils.data import DataLoader, Subset

from src.dataset import load_dataset
from src.backbone import get_transform, load_backbone
from src.bovw import extract_sift, encode_bovw


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"
VOCAB_PATH = (
    PROJECT_ROOT
    / "features"
    / "vocabularies"
    / "kmeans_200.joblib"
)

NUM_IMAGES = 64
BATCH_SIZE = 8

process = psutil.Process()
results = []


def cpu_memory_mb():
    """Current Python process memory in MB."""
    return process.memory_info().rss / (1024 ** 2)


def synchronize(device):
    """Wait for GPU operations to finish."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_backbone():
    print("\n" + "=" * 55)
    print("BENCHMARK: SWIN-TINY")
    print("=" * 55)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    dataset = load_dataset(
        "train",
        transform=get_transform()
    )

    dataset = Subset(
        dataset,
        range(min(NUM_IMAGES, len(dataset)))
    )

    # Reuse our original model-loading function.
    model = load_backbone(device)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Warm up the model without including this
    # work in the measured extraction time.
    first_images, _ = next(iter(loader))

    with torch.inference_mode():
        warmup = model(first_images.to(device))
        del warmup

    synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    gc.collect()

    memory_before = cpu_memory_mb()
    memory_observed_peak = memory_before

    synchronize(device)
    start = time.perf_counter()

    total_images = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)

            features = model(images)

            # Include output transfer to CPU.
            features_numpy = features.cpu().numpy()

            total_images += len(features_numpy)

            memory_observed_peak = max(
                memory_observed_peak,
                cpu_memory_mb()
            )

            del images, features, features_numpy

    synchronize(device)
    elapsed = time.perf_counter() - start

    memory_after = cpu_memory_mb()

    gpu_peak = None

    if device.type == "cuda":
        gpu_peak = (
            torch.cuda.max_memory_allocated(device)
            / (1024 ** 2)
        )

    result = {
        "method": "Swin-Tiny",
        "images": total_images,
        "seconds_total": elapsed,
        "seconds_per_image": elapsed / total_images,
        "images_per_second": total_images / elapsed,
        "device": str(device),
        "cpu_rss_before_mb": memory_before,
        "cpu_rss_after_mb": memory_after,
        "cpu_rss_observed_max_mb": memory_observed_peak,
        "gpu_peak_allocated_mb": gpu_peak,
        "vocabulary_training_included": "N/A",
    }

    print_result(result)
    results.append(result)

    del model, loader, dataset
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()


def benchmark_bovw():
    print("\n" + "=" * 55)
    print("BENCHMARK: SIFT + BOVW K=200")
    print("=" * 55)

    if not VOCAB_PATH.exists():
        raise FileNotFoundError(VOCAB_PATH)

    # Only load the vocabulary we already trained.
    model = joblib.load(VOCAB_PATH)

    dataset = load_dataset("train")
    n_images = min(NUM_IMAGES, len(dataset))

    # Warm up SIFT and K-means prediction.
    warmup_image, _ = dataset[0]
    _, warmup_descriptors = extract_sift(warmup_image)
    encode_bovw(warmup_descriptors, model)

    gc.collect()

    memory_before = cpu_memory_mb()
    memory_observed_peak = memory_before

    start = time.perf_counter()

    for i in range(n_images):
        image, label = dataset[i]

        # Extract SIFT from original image.
        _, descriptors = extract_sift(image)

        # Assign descriptors to visual words
        # and L1-normalise histogram.
        histogram = encode_bovw(
            descriptors,
            model
        )

        assert histogram.shape == (200,)
        assert np.isfinite(histogram).all()

        memory_observed_peak = max(
            memory_observed_peak,
            cpu_memory_mb()
        )

    elapsed = time.perf_counter() - start

    memory_after = cpu_memory_mb()

    result = {
        "method": "SIFT+BoVW K=200",
        "images": n_images,
        "seconds_total": elapsed,
        "seconds_per_image": elapsed / n_images,
        "images_per_second": n_images / elapsed,
        "device": "CPU",
        "cpu_rss_before_mb": memory_before,
        "cpu_rss_after_mb": memory_after,
        "cpu_rss_observed_max_mb": memory_observed_peak,
        "gpu_peak_allocated_mb": None,
        "vocabulary_training_included": "No",
    }

    print_result(result)
    results.append(result)


def print_result(result):
    print("Images:", result["images"])
    print(
        "Total time:",
        f"{result['seconds_total']:.4f} seconds"
    )
    print(
        "Time per image:",
        f"{result['seconds_per_image']:.6f} seconds"
    )
    print(
        "Images per second:",
        f"{result['images_per_second']:.2f}"
    )
    print(
        "CPU RSS before:",
        f"{result['cpu_rss_before_mb']:.2f} MB"
    )
    print(
        "CPU RSS after:",
        f"{result['cpu_rss_after_mb']:.2f} MB"
    )
    print(
        "Maximum observed CPU RSS:",
        f"{result['cpu_rss_observed_max_mb']:.2f} MB"
    )

    if result["gpu_peak_allocated_mb"] is not None:
        print(
            "Peak GPU allocated memory:",
            f"{result['gpu_peak_allocated_mb']:.2f} MB"
        )


def save_results():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        RESULTS_DIR / "feature_extraction_costs.csv"
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved to:", output_path)


def main():
    benchmark_backbone()
    benchmark_bovw()
    save_results()

    print("\nBenchmark completed!")


if __name__ == "__main__":
    main()
