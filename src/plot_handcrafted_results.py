import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def main():

    path = Path("results/classification")
    df = pd.read_csv(path / "handcrafted_grid_search.csv")

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for ax, name in zip(axes.flat, df["Feature_Set"].unique()):

        subset = df[df["Feature_Set"] == name]

        for metric in ["euclidean", "cosine"]:

            data = subset[
                subset["Distance"] == metric
            ].sort_values("K")

            ax.plot(
                data["K"],
                data["VAL_Accuracy"] * 100,
                marker="o",
                label=metric
            )

        ax.set_title(name.replace("_", " ").title())
        ax.set_xlabel("K")
        ax.set_ylabel("VAL Accuracy (%)")
        ax.set_xticks([3, 5, 9, 15])
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("K-NN Grid Search — Handcrafted Features")

    plt.tight_layout()

    plt.savefig(
        path / "handcrafted_accuracy_vs_k.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":
    main()