
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


INPUT_PATH = Path(
    "results/tables/preprocessing_comparison.csv"
)

OUTPUT_DIR = Path(
    "results/figures/preprocessing"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    df = pd.read_csv(INPUT_PATH)

    print("CSV columns:", df.columns.tolist())

    # Accept either fractional or percentage accuracy.
    accuracy_col = (
        "val_accuracy"
        if "val_accuracy" in df.columns
        else "accuracy"
    )

    values = df[accuracy_col].astype(float)

    if values.max() <= 1:
        values = values * 100

    labels = df["configuration"].astype(str) if (
        "configuration" in df.columns
    ) else df["config"].astype(str)

    fig, ax = plt.subplots(figsize=(11, 5))

    bars = ax.bar(
        labels,
        values,
        color="steelblue"
    )

    ax.set_title(
        "Preprocessing Comparison - Euclidean 1-NN"
    )
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_xlabel("Preprocessing Configuration")

    ax.set_ylim(0, max(values) * 1.2)

    ax.tick_params(axis="x", rotation=35)

    for bar, accuracy in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{accuracy:.2f}%",
            ha="center",
            fontsize=9
        )

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR / "preprocessing_accuracy.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


if __name__ == "__main__":
    main()
