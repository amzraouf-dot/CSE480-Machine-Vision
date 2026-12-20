from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "semantic_segmentation"
)

FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


RUNS = {
    "baseline": "Baseline",
    "tune_lr_low": "Lower LR",
    "tune_lr_high": "Higher LR",
    "tune_batch16": "Batch Size 16"
}

COLORS = {
    "baseline": "#3498db",
    "tune_lr_low": "#27ae60",
    "tune_lr_high": "#e74c3c",
    "tune_batch16": "#9b59b6"
}

WINNER = "tune_lr_low"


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

    histories = {
        run: pd.read_csv(
            RESULTS_DIR / run / "training_history.csv"
        )
        for run in RUNS
    }

    winner = histories[WINNER]

    best_row = winner.loc[
        winner["val_mean_iou"].idxmax()
    ]

    best_epoch = int(best_row["epoch"])

    comparison = pd.read_csv(
        RESULTS_DIR / "hyperparameter_comparison.csv"
    )

    comparison = (
        comparison
        .set_index("experiment")
        .loc[list(RUNS)]
        .reset_index()
    )

    labels = [
        RUNS[run]
        for run in comparison["experiment"]
    ]

    colors = [
        COLORS[run]
        for run in comparison["experiment"]
    ]

    # Figure 1: Training and validation loss

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        winner["epoch"],
        winner["train_loss"],
        label="Training Loss",
        linewidth=2
    )

    ax.plot(
        winner["epoch"],
        winner["val_loss"],
        label="Validation Loss",
        linewidth=2
    )

    ax.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        label=f"Best mIoU Epoch ({best_epoch})"
    )

    ax.set_title("Selected U-Net: Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()

    save_figure(fig, "01_loss_curves.png")

    # Figure 2: Training and validation mIoU

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        winner["epoch"],
        winner["train_mean_iou"] * 100,
        label="Training mIoU",
        linewidth=2
    )

    ax.plot(
        winner["epoch"],
        winner["val_mean_iou"] * 100,
        label="Validation mIoU",
        linewidth=2
    )

    ax.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        label=f"Best Epoch ({best_epoch})"
    )

    ax.scatter(
        best_epoch,
        best_row["val_mean_iou"] * 100,
        color="red",
        zorder=5
    )

    ax.set_title("Selected U-Net: Training and Validation mIoU")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean IoU (%)")
    ax.legend()

    save_figure(fig, "02_miou_curves.png")

    # Figure 3: Per-class validation IoU

    fig, ax = plt.subplots(figsize=(9, 5))

    class_metrics = {
        "val_pet_iou": "Pet",
        "val_background_iou": "Background",
        "val_border_iou": "Border"
    }

    for column, label in class_metrics.items():

        ax.plot(
            winner["epoch"],
            winner[column] * 100,
            label=label,
            linewidth=2
        )

    ax.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        label=f"Best Epoch ({best_epoch})"
    )

    ax.set_title("Selected U-Net: Per-Class Validation IoU")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("IoU (%)")
    ax.legend()

    save_figure(fig, "03_per_class_iou.png")

    # Figure 4: All configurations' validation curves

    fig, ax = plt.subplots(figsize=(10, 6))

    for run, history in histories.items():

        ax.plot(
            history["epoch"],
            history["val_mean_iou"] * 100,
            label=RUNS[run],
            color=COLORS[run],
            linewidth=2
        )

    ax.set_title("Hyperparameter Tuning: Validation mIoU")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation mIoU (%)")
    ax.legend()

    save_figure(fig, "04_tuning_curves.png")

    # Figure 5: Best validation mIoU comparison

    fig, ax = plt.subplots(figsize=(9, 5))

    values = comparison["val_mean_iou"] * 100

    bars = ax.bar(
        labels,
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    ax.set_ylim(0, 100)
    ax.set_title("Best Validation mIoU by Configuration")
    ax.set_ylabel("Mean IoU (%)")

    save_figure(fig, "05_tuning_comparison.png")

    # Figure 6: Per-class IoU comparison

    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(len(RUNS))
    width = 0.24

    metrics = [
        ("val_pet_iou", "Pet", "#2ecc71"),
        ("val_background_iou", "Background", "#3498db"),
        ("val_border_iou", "Border", "#e74c3c")
    ]

    for i, (column, label, color) in enumerate(metrics):

        bars = ax.bar(
            x + (i - 1) * width,
            comparison[column] * 100,
            width,
            label=label,
            color=color
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 110)
    ax.set_ylabel("IoU (%)")
    ax.set_title("Per-Class IoU Across Configurations")
    ax.legend()

    save_figure(fig, "06_class_iou_comparison.png")

    print("\nAll figures generated successfully!")
    print(f"Figures directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()