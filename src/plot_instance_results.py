
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# PATHS AND EXPERIMENT SETTINGS
# ============================================================

RESULTS_DIR = Path("results/instance_segmentation")
FIGURES_DIR = Path("results/figures/instance_segmentation")
TABLES_DIR = Path("results/tables")

EXPERIMENTS = [
    ("lr_0001", 0.0001),
    ("lr_0005", 0.0005),
    ("lr_001", 0.001),
]

COLORS = {
    "lr_0001": "#D97706",
    "lr_0005": "#2563EB",
    "lr_001": "#15803D",
}


# ============================================================
# DATA LOADING
# ============================================================

def load_experiment(run_name, learning_rate):
    run_dir = RESULTS_DIR / run_name
    history_path = run_dir / "history.csv"
    summary_path = run_dir / "summary.json"

    if not history_path.is_file():
        raise FileNotFoundError(history_path)

    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)

    with history_path.open("r", encoding="utf-8") as file:
        history = list(csv.DictReader(file))

    with summary_path.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    if len(history) != 10:
        raise RuntimeError(
            f"{run_name}: expected 10 epochs, "
            f"found {len(history)}."
        )

    if not np.isclose(
        float(summary["learning_rate"]),
        learning_rate,
    ):
        raise RuntimeError(
            f"{run_name}: learning rate mismatch."
        )

    best_epoch = int(summary["best_epoch"])

    best_row = next(
        (
            row
            for row in history
            if int(row["epoch"]) == best_epoch
        ),
        None,
    )

    if best_row is None:
        raise RuntimeError(
            f"{run_name}: best epoch not found in history."
        )

    best_ap = float(best_row["val_mask_ap50_95"])

    if not np.isclose(
        best_ap,
        float(summary["best_val_mask_ap50_95"]),
        atol=1e-6,
    ):
        raise RuntimeError(
            f"{run_name}: best validation AP mismatch."
        )

    return {
        "name": run_name,
        "lr": learning_rate,
        "history": history,
        "summary": summary,
        "best_epoch": best_epoch,
        "best_row": best_row,
    }


def values(experiment, field):
    return np.array(
        [
            float(row[field])
            for row in experiment["history"]
        ],
        dtype=float,
    )


def epochs(experiment):
    return values(experiment, "epoch").astype(int)


# ============================================================
# FIGURE SAVING
# ============================================================

def finish_plot(filename):
    plt.tight_layout()

    destination = FIGURES_DIR / filename

    plt.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print("Saved:", destination)


# ============================================================
# FIGURE 1: TRAINING AND VALIDATION LOSS
# ============================================================

def plot_loss_curves(experiments):
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 5),
        sharey=True,
    )

    for ax, exp in zip(axes, experiments):
        x = epochs(exp)

        ax.plot(
            x,
            values(exp, "train_loss"),
            marker="o",
            linewidth=2,
            label="TRAIN loss",
        )

        ax.plot(
            x,
            values(exp, "val_loss"),
            marker="s",
            linewidth=2,
            label="VAL loss",
        )

        ax.axvline(
            exp["best_epoch"],
            color="gray",
            linestyle="--",
            linewidth=1.5,
            alpha=0.7,
            label="Selected epoch",
        )

        ax.set_title(
            f"LR = {exp['lr']:g}\n"
            f"Selected epoch = {exp['best_epoch']}"
        )

        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, 11))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)

    axes[0].set_ylabel("Mean multi-task loss")

    fig.suptitle(
        "Mask R-CNN Training and Validation Loss",
        fontsize=15,
    )

    finish_plot("training_validation_loss.png")


# ============================================================
# FIGURE 2: VALIDATION MASK AP LEARNING CURVES
# ============================================================

def plot_mask_ap_curves(experiments):
    plt.figure(figsize=(10, 6))

    for exp in experiments:
        x = epochs(exp)

        y = 100 * values(
            exp,
            "val_mask_ap50_95",
        )

        plt.plot(
            x,
            y,
            marker="o",
            linewidth=2,
            color=COLORS[exp["name"]],
            label=f"LR = {exp['lr']:g}",
        )

        best_ap = (
            100
            * float(
                exp["best_row"]["val_mask_ap50_95"]
            )
        )

        plt.scatter(
            exp["best_epoch"],
            best_ap,
            s=180,
            marker="*",
            color=COLORS[exp["name"]],
            edgecolor="black",
            linewidth=0.6,
            zorder=5,
        )

    plt.xlabel("Epoch")
    plt.ylabel("VAL Mask AP50:95 (%)")
    plt.title("Validation Mask AP Across Learning Rates")
    plt.xticks(range(1, 11))
    plt.grid(alpha=0.25)
    plt.legend()

    finish_plot("validation_mask_ap_curves.png")


# ============================================================
# FIGURE 3: VALIDATION AP VS LEARNING RATE
# ============================================================

def plot_learning_rate_comparison(experiments):
    labels = [
        f"{exp['lr']:g}"
        for exp in experiments
    ]

    scores = [
        100
        * float(
            exp["best_row"]["val_mask_ap50_95"]
        )
        for exp in experiments
    ]

    winner_idx = int(np.argmax(scores))

    colors = [
        "#15803D"
        if i == winner_idx
        else "#94A3B8"
        for i in range(len(scores))
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bars = ax.bar(
        labels,
        scores,
        color=colors,
        width=0.55,
    )

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.2,
            f"{score:.3f}%",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Best VAL Mask AP50:95 (%)")
    ax.set_title(
        "Mask R-CNN Learning-Rate Hyperparameter Search"
    )

    ax.set_ylim(0, max(scores) + 6)
    ax.grid(axis="y", alpha=0.2)

    finish_plot("val_ap_vs_learning_rate.png")


# ============================================================
# FIGURE 4: ACCURACY VERSUS INFERENCE COST
# ============================================================

def plot_accuracy_vs_cost(experiments):
    fig, ax = plt.subplots(figsize=(10, 6))

    points = []

    for exp in experiments:
        row = exp["best_row"]

        latency = float(
            row["val_inference_ms_per_image"]
        )

        score = (
            100
            * float(
                row["val_mask_ap50_95"]
            )
        )

        points.append((latency, score))

        ax.scatter(
            latency,
            score,
            color=COLORS[exp["name"]],
            s=170,
            edgecolor="white",
            linewidth=1.2,
            label=f"LR = {exp['lr']:g}",
            zorder=5,
        )

        # UPDATED ANNOTATION POSITION:
        # LR = 0.0001 is the rightmost point.
        # Place its label to the LEFT of the point.
        if np.isclose(exp["lr"], 0.0001):
            offset = (-12, 12)
            alignment = "right"

        # Place the selected best configuration's
        # label above and to the RIGHT.
        elif np.isclose(exp["lr"], 0.001):
            offset = (10, 10)
            alignment = "left"

        else:
            offset = (10, 10)
            alignment = "left"

        ax.annotate(
            (
                f"LR={exp['lr']:g}\n"
                f"Epoch {exp['best_epoch']}"
            ),
            xy=(latency, score),
            xytext=offset,
            textcoords="offset points",
            ha=alignment,
            va="bottom",
            fontsize=10,
        )

    latencies = [point[0] for point in points]
    scores = [point[1] for point in points]

    # Add margins so point labels are not clipped.
    ax.set_xlim(
        min(latencies) - 0.6,
        max(latencies) + 0.6,
    )

    ax.set_ylim(
        min(scores) - 0.6,
        max(scores) + 0.6,
    )

    ax.set_xlabel(
        "VAL FP32 model inference (ms/image)"
    )

    ax.set_ylabel(
        "VAL Mask AP50:95 (%)"
    )

    ax.set_title(
        "Instance Segmentation: Accuracy vs Inference Cost"
    )

    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    finish_plot("accuracy_vs_inference_cost.png")


# ============================================================
# FIGURE 5: BOX AND MASK AP COMPARISON
# ============================================================

def plot_box_and_mask_ap(experiments):
    labels = [
        f"LR={exp['lr']:g}"
        for exp in experiments
    ]

    fields = [
        ("val_box_ap50", "Box AP50"),
        ("val_box_ap50_95", "Box AP50:95"),
        ("val_mask_ap50", "Mask AP50"),
        ("val_mask_ap50_95", "Mask AP50:95"),
    ]

    x = np.arange(len(experiments))
    width = 0.19

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (field, label) in enumerate(fields):
        scores = [
            100
            * float(
                exp["best_row"][field]
            )
            for exp in experiments
        ]

        ax.bar(
            x + (i - 1.5) * width,
            scores,
            width,
            label=label,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel(
        "Validation Average Precision (%)"
    )

    ax.set_title(
        "Table 2.3: Validation AP by Mask R-CNN Configuration"
    )

    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    finish_plot("val_box_mask_ap_comparison.png")


# ============================================================
# TABLE 2.3: REQUIRED INSTANCE SEGMENTATION RESULTS
# ============================================================

def write_results_table(experiments):
    output_path = (
        TABLES_DIR / "instance_table_2_3.csv"
    )

    fields = [
        "run_name",
        "learning_rate",
        "best_epoch",
        "val_box_ap50",
        "val_box_ap50_95",
        "val_mask_ap50",
        "val_mask_ap50_95",
        "val_inference_ms_per_image",
        "experiment_time_minutes",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for exp in experiments:
            row = exp["best_row"]

            writer.writerow({
                "run_name": exp["name"],
                "learning_rate": exp["lr"],
                "best_epoch": exp["best_epoch"],
                "val_box_ap50": row[
                    "val_box_ap50"
                ],
                "val_box_ap50_95": row[
                    "val_box_ap50_95"
                ],
                "val_mask_ap50": row[
                    "val_mask_ap50"
                ],
                "val_mask_ap50_95": row[
                    "val_mask_ap50_95"
                ],
                "val_inference_ms_per_image": row[
                    "val_inference_ms_per_image"
                ],
                "experiment_time_minutes": (
                    float(
                        exp["summary"]["experiment_time_seconds"]
                    ) / 60.0
                ),
            })

    print("Saved:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    experiments = [
        load_experiment(run_name, lr)
        for run_name, lr in EXPERIMENTS
    ]

    print("=" * 60)
    print("INSTANCE SEGMENTATION RESULTS")
    print("=" * 60)

    for exp in experiments:
        print(
            f"LR={exp['lr']:g}, "
            f"best epoch={exp['best_epoch']}, "
            "best VAL Mask AP50:95="
            f"{float(exp['best_row']['val_mask_ap50_95']):.6f}"
        )

    plot_loss_curves(experiments)
    plot_mask_ap_curves(experiments)
    plot_learning_rate_comparison(experiments)
    plot_accuracy_vs_cost(experiments)
    plot_box_and_mask_ap(experiments)

    write_results_table(experiments)

    print("\nAll figures and Table 2.3 generated.")


if __name__ == "__main__":
    main()
