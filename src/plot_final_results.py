from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


RESULTS = Path("results/classification")

NAMES = {
    "color": "Colour",
    "lbp": "LBP",
    "glcm": "GLCM",
    "hog": "HOG",
    "pooled_hog": "Pooled HOG",
    "handcrafted": "Handcrafted",
    "backbone": "Swin-Tiny",
    "bovw": "BoVW",
    "all": "ALL"
}


def plot_grid_search():

    df = pd.read_csv(RESULTS / "all_grid_search.csv")

    assert len(df) == 72

    fig, axes = plt.subplots(3, 3, figsize=(16, 12))

    for ax, feature in zip(axes.flatten(), NAMES):

        subset = df[df["Feature_Set"] == feature]

        for metric in ["euclidean", "cosine"]:

            data = subset[
                subset["Distance"] == metric
            ].sort_values("K")

            ax.plot(
                data["K"],
                data["VAL_Accuracy"] * 100,
                marker="o",
                label=metric.capitalize()
            )

        ax.set_title(NAMES[feature])
        ax.set_xlabel("K")
        ax.set_ylabel("VAL Accuracy (%)")
        ax.set_xticks([3, 5, 9, 15])
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(
        "K-NN Validation Accuracy vs K",
        fontsize=18
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "all_accuracy_vs_k.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_classifier_comparison():

    df = pd.read_csv(
        RESULTS / "final_test_summary.csv"
    )

    labels = df["Feature_Set"].map(NAMES)

    x = np.arange(len(df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 7))

    bars1 = ax.bar(
        x - width / 2,
        df["1NN_TEST_Accuracy"] * 100,
        width,
        label="1-NN"
    )

    bars2 = ax.bar(
        x + width / 2,
        df["KNN_TEST_Accuracy"] * 100,
        width,
        label="Best K-NN"
    )

    ax.bar_label(bars1, fmt="%.1f", fontsize=8)
    ax.bar_label(bars2, fmt="%.1f", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")

    ax.set_ylabel("TEST Accuracy (%)")
    ax.set_title("1-NN vs K-NN Classification Performance")
    ax.set_ylim(0, 100)

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        RESULTS / "final_classifier_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_mrmr():

    df = pd.read_csv(
        RESULTS / "mrmr_test_results.csv"
    ).sort_values("Selected_Features")

    summary = pd.read_csv(
        RESULTS / "final_test_summary.csv"
    )

    all_row = summary[
        summary["Feature_Set"] == "all"
    ].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        df["Selected_Features"],
        df["VAL_Accuracy"] * 100,
        marker="o",
        label="mRMR VAL"
    )

    ax.plot(
        df["Selected_Features"],
        df["TEST_Accuracy"] * 100,
        marker="s",
        label="mRMR TEST"
    )

    ax.axhline(
        all_row["KNN_VAL_Accuracy"] * 100,
        linestyle="--",
        color="blue",
        alpha=0.6,
        label="ALL VAL — 5766 features"
    )

    ax.axhline(
        all_row["KNN_TEST_Accuracy"] * 100,
        linestyle="--",
        color="orange",
        alpha=0.6,
        label="ALL TEST — 5766 features"
    )

    ax.set_xticks([20, 50, 100])

    ax.set_xlabel("Number of Selected Features")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Effect of mRMR Feature Selection")
    ax.set_ylim(0, 100)

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS / "mrmr_accuracy_vs_features.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    plot_grid_search()
    print("Grid search graph generated.")

    plot_classifier_comparison()
    print("Classifier comparison graph generated.")

    plot_mrmr()
    print("mRMR comparison graph generated.")

    print("\nAll final classification graphs generated.")


if __name__ == "__main__":
    main()