import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "semantic_segmentation"
)

BENCHMARK_DIR = RESULTS_DIR / "benchmark"

FIGURES_DIR = BENCHMARK_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


def main():

    plt.style.use("seaborn-v0_8-whitegrid")

    latencies = pd.read_csv(
        BENCHMARK_DIR / "inference_latencies.csv"
    )

    with open(
        BENCHMARK_DIR / "benchmark_results.json"
    ) as f:

        results = json.load(f)

    mean = results["mean_latency_ms"]
    median = results["median_latency_ms"]
    p95 = results["p95_latency_ms"]

    # Figure 12: Latency across iterations

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(
        latencies["iteration"],
        latencies["latency_ms"],
        color="#3498db",
        linewidth=1,
        alpha=0.8,
        label="Inference latency"
    )

    ax.axhline(
        mean,
        color="#27ae60",
        linestyle="--",
        label=f"Mean: {mean:.3f} ms"
    )

    ax.axhline(
        p95,
        color="#e74c3c",
        linestyle="--",
        label=f"P95: {p95:.3f} ms"
    )

    ax.set_title(
        "U-Net Inference Latency Across 300 Iterations"
    )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Latency (ms)")
    ax.legend()

    save_figure(fig, "12_inference_latency.png")

    # Figure 13: Latency distribution

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        latencies["latency_ms"],
        bins=25,
        color="#3498db",
        edgecolor="white",
        alpha=0.85
    )

    ax.axvline(
        mean,
        color="#27ae60",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {mean:.3f} ms"
    )

    ax.axvline(
        median,
        color="#9b59b6",
        linestyle="--",
        linewidth=2,
        label=f"Median: {median:.3f} ms"
    )

    ax.axvline(
        p95,
        color="#e74c3c",
        linestyle="--",
        linewidth=2,
        label=f"P95: {p95:.3f} ms"
    )

    ax.set_title("U-Net Inference Latency Distribution")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Frequency")
    ax.legend()

    save_figure(fig, "13_latency_distribution.png")

    # Figure 14: Accuracy versus training cost

    comparison = pd.read_csv(
        RESULTS_DIR / "hyperparameter_comparison.csv"
    )

    training_times = {
        "baseline": 14.22,
        "tune_lr_low": 21.15,
        "tune_lr_high": 9.44,
        "tune_batch16": 13.79
    }

    labels = {
        "baseline": "Baseline",
        "tune_lr_low": "Lower LR",
        "tune_lr_high": "Higher LR",
        "tune_batch16": "Batch Size 16"
    }

    colors = {
        "baseline": "#3498db",
        "tune_lr_low": "#27ae60",
        "tune_lr_high": "#e74c3c",
        "tune_batch16": "#9b59b6"
    }

    offsets = {
        "baseline": (8, -15),
        "tune_lr_low": (-65, 10),
        "tune_lr_high": (8, 8),
        "tune_batch16": (8, 10)
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    for _, row in comparison.iterrows():

        run = row["experiment"]

        x = training_times[run]
        y = row["val_mean_iou"] * 100

        ax.scatter(
            x,
            y,
            s=150,
            color=colors[run],
            edgecolor="black",
            zorder=3
        )

        ax.annotate(
            f"{labels[run]} ({y:.2f}%)",
            (x, y),
            xytext=offsets[run],
            textcoords="offset points"
        )

    ax.set_title(
        "Segmentation Accuracy vs Training Cost"
    )

    ax.set_xlabel("Training Time (minutes)")
    ax.set_ylabel("Best Validation mIoU (%)")

    ax.set_xlim(7, 24)
    ax.set_ylim(77.5, 82.5)

    save_figure(fig, "14_accuracy_cost_tradeoff.png")

    print("\nAll benchmark figures generated successfully!")
    print(f"Figures directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()