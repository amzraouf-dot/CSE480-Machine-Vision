import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_DIR = (
    PROJECT_ROOT
    / "results/segmentation_comparison/same_gpu_benchmark"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results/segmentation_comparison/figures"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["U-Net", "Mask R-CNN"]

COLORS = ["#2563EB", "#EA580C"]

# Previously verified shared binary Pet IoU results.
FULL_TEST_IOU = [93.1620, 96.090910]
VALID_TEST_IOU = [93.4484, 96.422924]


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.titleweight": "bold",
})


def save_figure(fig, filename):

    fig.tight_layout()

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("Saved:", path.name)


def label_bars(ax, bars, decimals=2):

    ax.bar_label(
        bars,
        fmt=f"%.{decimals}f",
        padding=5,
        fontsize=10,
        fontweight="bold",
    )


def main():

    with (
        BENCHMARK_DIR / "benchmark_results.json"
    ).open("r", encoding="utf-8") as file:

        config = json.load(file)

    benchmark = pd.read_csv(
        BENCHMARK_DIR / "benchmark_results.csv"
    )

    latencies = pd.read_csv(
        BENCHMARK_DIR / "inference_latencies.csv"
    )

    benchmark = (
        benchmark.set_index("model").loc[MODELS]
    )

    assert config["num_unique_test_images"] == 32
    assert config["warmup_iterations"] == 50
    assert config["measured_iterations"] == 300
    assert len(latencies) == 600

    for model in MODELS:

        assert (
            latencies["model"] == model
        ).sum() == 300

    mean_latency = (
        benchmark["mean_latency_ms"].to_numpy()
    )

    p95_latency = (
        benchmark["p95_latency_ms"].to_numpy()
    )

    peak_memory = (
        benchmark["peak_gpu_allocated_mib"].to_numpy()
    )

    baseline_memory = (
        benchmark["baseline_gpu_allocated_mib"].to_numpy()
    )

    additional_memory = (
        benchmark["additional_peak_gpu_mib"].to_numpy()
    )

    parameters = (
        benchmark["total_parameters"].to_numpy()
        / 1_000_000
    )

    x = np.arange(len(MODELS))
    width = 0.32

    # ==================================================
    # FIGURE 15: Shared Pet IoU
    # ==================================================

    fig, ax = plt.subplots(figsize=(9, 6))

    bars1 = ax.bar(
        x - width / 2,
        FULL_TEST_IOU,
        width,
        label="Full TEST (3,669 images)",
        color="#2563EB",
    )

    bars2 = ax.bar(
        x + width / 2,
        VALID_TEST_IOU,
        width,
        label="Non-empty annotations (3,662 images)",
        color="#93C5FD",
        edgecolor="#2563EB",
    )

    label_bars(ax, bars1)
    label_bars(ax, bars2)

    ax.set_xticks(x, MODELS)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Global Pet IoU (%)")
    ax.set_title("Shared Binary Pet IoU Comparison")

    ax.legend(loc="lower center")

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "15_shared_pet_iou_comparison.png",
    )

    # ==================================================
    # FIGURE 16: Same-GPU inference latency
    # ==================================================

    fig, ax = plt.subplots(figsize=(9, 6))

    bars1 = ax.bar(
        x - width / 2,
        mean_latency,
        width,
        label="Mean latency",
        color="#2563EB",
    )

    bars2 = ax.bar(
        x + width / 2,
        p95_latency,
        width,
        label="P95 latency",
        color="#EA580C",
    )

    label_bars(ax, bars1)
    label_bars(ax, bars2)

    ax.set_xticks(x, MODELS)
    ax.set_ylim(0, max(p95_latency) * 1.25)
    ax.set_ylabel("Inference latency (ms)")

    ax.set_title(
        "Same-GPU Inference Latency\n"
        "RTX 4050 Laptop GPU | FP16 | Batch size 1"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "16_same_gpu_latency_comparison.png",
    )

    # ==================================================
    # FIGURE 17: Latency distributions
    # ==================================================

    fig, ax = plt.subplots(figsize=(9, 6))

    distributions = [
        latencies.loc[
            latencies["model"] == model,
            "latency_ms",
        ].to_numpy()
        for model in MODELS
    ]

    boxplot = ax.boxplot(
        distributions,
        patch_artist=True,
        widths=0.45,
        showmeans=True,
        medianprops={
            "color": "black",
            "linewidth": 2,
        },
    )

    for patch, color in zip(
        boxplot["boxes"],
        COLORS,
    ):

        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    ax.set_xticks([1, 2], MODELS)
    ax.set_ylabel("Inference latency (ms)")

    ax.set_title(
        "Inference Latency Distributions\n"
        "300 timed iterations per model"
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "17_latency_distributions.png",
    )

    # ==================================================
    # FIGURE 18: GPU memory
    # ==================================================

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(
        MODELS,
        baseline_memory,
        color="#64748B",
        width=0.5,
        label="Baseline allocated memory",
    )

    ax.bar(
        MODELS,
        additional_memory,
        bottom=baseline_memory,
        color="#38BDF8",
        width=0.5,
        label="Additional peak allocation",
    )

    for i, value in enumerate(peak_memory):

        ax.text(
            i,
            value + 8,
            f"{value:.2f} MiB",
            ha="center",
            fontweight="bold",
        )

    ax.set_ylim(0, max(peak_memory) * 1.25)
    ax.set_ylabel("GPU allocated memory (MiB)")

    ax.set_title(
        "GPU Memory Consumption\n"
        "Same-hardware inference benchmark"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "18_gpu_memory_comparison.png",
    )

    # ==================================================
    # FIGURE 19: Model parameters
    # ==================================================

    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(
        MODELS,
        parameters,
        color=COLORS,
        width=0.5,
    )

    label_bars(ax, bars)

    ax.set_ylim(0, max(parameters) * 1.25)
    ax.set_ylabel("Total parameters (millions)")
    ax.set_title("Model Parameter Comparison")

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "19_model_parameter_comparison.png",
    )

    # ==================================================
    # FIGURE 20: Accuracy-latency trade-off
    # ==================================================

    fig, ax = plt.subplots(figsize=(9, 6))

    for i, model in enumerate(MODELS):

        ax.scatter(
            mean_latency[i],
            FULL_TEST_IOU[i],
            s=220,
            color=COLORS[i],
            edgecolor="black",
            linewidth=0.8,
            zorder=3,
        )

        ax.annotate(
            f"{model}\n"
            f"{FULL_TEST_IOU[i]:.2f}% IoU\n"
            f"{mean_latency[i]:.2f} ms",
            (
                mean_latency[i],
                FULL_TEST_IOU[i],
            ),
            xytext=(10, -45 if i == 0 else 12),
            textcoords="offset points",
            fontsize=11,
        )

    ax.set_xlim(0, max(mean_latency) * 1.5)
    ax.set_ylim(91, 98)

    ax.set_xlabel("Mean inference latency (ms)")
    ax.set_ylabel("Full TEST Pet IoU (%)")

    ax.set_title(
        "Accuracy–Latency Trade-off\n"
        "Higher IoU and lower latency are preferable"
    )

    ax.grid(alpha=0.25)

    save_figure(
        fig,
        "20_accuracy_latency_tradeoff.png",
    )

    # ==================================================
    # FIGURE 21: Accuracy-memory trade-off
    # ==================================================

    fig, ax = plt.subplots(figsize=(9, 6))

    for i, model in enumerate(MODELS):

        ax.scatter(
            peak_memory[i],
            FULL_TEST_IOU[i],
            s=220,
            color=COLORS[i],
            edgecolor="black",
            linewidth=0.8,
            zorder=3,
        )

        ax.annotate(
            f"{model}\n"
            f"{FULL_TEST_IOU[i]:.2f}% IoU\n"
            f"{peak_memory[i]:.2f} MiB",
            (
                peak_memory[i],
                FULL_TEST_IOU[i],
            ),
            xytext=(10, -45 if i == 0 else 12),
            textcoords="offset points",
            fontsize=11,
        )

    ax.set_xlim(0, max(peak_memory) * 1.5)
    ax.set_ylim(91, 98)

    ax.set_xlabel("Peak allocated GPU memory (MiB)")
    ax.set_ylabel("Full TEST Pet IoU (%)")

    ax.set_title(
        "Accuracy–Memory Trade-off\n"
        "Higher IoU and lower memory are preferable"
    )

    ax.grid(alpha=0.25)

    save_figure(
        fig,
        "21_accuracy_memory_tradeoff.png",
    )

    print("\n" + "=" * 60)
    print("ALL SEVEN COMPARISON FIGURES GENERATED")
    print("=" * 60)

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":

    main()