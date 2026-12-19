import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.semantic_model import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "semantic_segmentation"
)

CHECKPOINT_PATH = (
    RESULTS_DIR / "tune_lr_low" / "best_model.pth"
)

OUTPUT_DIR = RESULTS_DIR / "benchmark"

WARMUP_ITERATIONS = 50
BENCHMARK_ITERATIONS = 300
IMAGE_SIZE = 256


def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize()


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    gpu_name = (
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else "CPU"
    )

    print(f"Hardware: {gpu_name}")

    # Load selected model

    model = build_model(pretrained=False).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    assert checkpoint["epoch"] == 20

    # Model statistics

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    weights_size_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in model.state_dict().values()
    )

    weights_size_mb = weights_size_bytes / (1024 ** 2)

    checkpoint_size_mb = (
        CHECKPOINT_PATH.stat().st_size / (1024 ** 2)
    )

    # Preallocated synthetic input

    torch.manual_seed(42)

    dummy_input = torch.randn(
        1, 3, IMAGE_SIZE, IMAGE_SIZE,
        device=device
    )

    print("\nStarting warm-up...")

    with torch.inference_mode():

        with torch.autocast(
            device_type=device.type,
            enabled=device.type == "cuda"
        ):

            for _ in range(WARMUP_ITERATIONS):

                output = model(dummy_input)
                prediction = output.argmax(dim=1)

        synchronize(device)

    del output, prediction

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats()

    # Measure inference latency

    latencies = []

    print("Benchmarking inference...")

    with torch.inference_mode():

        with torch.autocast(
            device_type=device.type,
            enabled=device.type == "cuda"
        ):

            for _ in range(BENCHMARK_ITERATIONS):

                synchronize(device)

                start = time.perf_counter()

                output = model(dummy_input)

                prediction = output.argmax(dim=1)

                synchronize(device)

                elapsed = time.perf_counter() - start

                latencies.append(elapsed * 1000)

    latencies = np.array(latencies)

    mean_latency = float(latencies.mean())

    peak_memory_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if device.type == "cuda"
        else None
    )

    results = {
        "architecture": "U-Net ResNet-34",
        "checkpoint_epoch": checkpoint["epoch"],
        "device": str(device),
        "hardware": gpu_name,
        "precision": (
            "FP16 autocast"
            if device.type == "cuda"
            else "FP32"
        ),
        "input_resolution": "256x256",
        "batch_size": 1,
        "warmup_iterations": WARMUP_ITERATIONS,
        "benchmark_iterations": BENCHMARK_ITERATIONS,
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "model_state_size_mib": weights_size_mb,
        "checkpoint_size_mib": checkpoint_size_mb,
        "mean_latency_ms": mean_latency,
        "median_latency_ms": float(np.median(latencies)),
        "std_latency_ms": float(latencies.std()),
        "min_latency_ms": float(latencies.min()),
        "max_latency_ms": float(latencies.max()),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "fps": 1000 / mean_latency,
        "peak_allocated_gpu_memory_mib": peak_memory_mb
    }

    # Save benchmark results

    with open(
        OUTPUT_DIR / "benchmark_results.json",
        "w"
    ) as f:

        json.dump(results, f, indent=4)

    pd.DataFrame([results]).to_csv(
        OUTPUT_DIR / "benchmark_results.csv",
        index=False
    )

    pd.DataFrame({
        "iteration": np.arange(
            1, BENCHMARK_ITERATIONS + 1
        ),
        "latency_ms": latencies
    }).to_csv(
        OUTPUT_DIR / "inference_latencies.csv",
        index=False
    )

    # Display results

    print("\n" + "=" * 55)
    print("SEMANTIC SEGMENTATION INFERENCE BENCHMARK")
    print("=" * 55)

    print(f"Hardware: {gpu_name}")
    print(f"Total parameters: {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")
    print(f"Model state size: {weights_size_mb:.2f} MiB")
    print(f"Checkpoint size: {checkpoint_size_mb:.2f} MiB")

    print(f"\nMean latency: {mean_latency:.3f} ms")
    print(f"Median latency: {results['median_latency_ms']:.3f} ms")
    print(f"Latency std: {results['std_latency_ms']:.3f} ms")
    print(f"Minimum latency: {results['min_latency_ms']:.3f} ms")
    print(f"Maximum latency: {results['max_latency_ms']:.3f} ms")
    print(f"P95 latency: {results['p95_latency_ms']:.3f} ms")
    print(f"FPS: {results['fps']:.2f}")

    if peak_memory_mb is not None:

        print(
            f"Peak allocated GPU memory: "
            f"{peak_memory_mb:.2f} MiB"
        )

    print(f"\nResults saved to: {OUTPUT_DIR}")

    print("\nBenchmark completed successfully!")


if __name__ == "__main__":
    main()