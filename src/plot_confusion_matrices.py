from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():

    input_folder = Path(
        "results/classification/confusion_matrices"
    )

    output_folder = Path(
        "results/classification/confusion_matrix_plots"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    files = sorted(input_folder.glob("*.csv"))

    assert len(files) == 21, "Expected 21 confusion matrices"

    for file in files:

        df = pd.read_csv(file, index_col=0)

        matrix = df.to_numpy(dtype=float)

        assert matrix.shape == (37, 37)
        assert matrix.sum() == 3669

        # Normalize each row to obtain percentages
        row_totals = matrix.sum(axis=1, keepdims=True)

        normalized = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix),
            where=row_totals != 0
        )

        accuracy = np.trace(matrix) / matrix.sum()

        fig, ax = plt.subplots(figsize=(13, 11))

        image = ax.imshow(
            normalized * 100,
            cmap="Blues",
            vmin=0,
            vmax=100
        )

        ax.set_xticks(np.arange(len(df.columns)))
        ax.set_yticks(np.arange(len(df.index)))

        ax.set_xticklabels(
            df.columns,
            rotation=90,
            fontsize=8
        )

        ax.set_yticklabels(
            df.index,
            fontsize=8
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        ax.set_title(
            f"{file.stem.upper()} — TEST Confusion Matrix\n"
            f"Accuracy: {accuracy:.2%}"
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Percentage of actual class (%)"
        )

        fig.tight_layout()

        fig.savefig(
            output_folder / f"{file.stem}.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Generated: {file.stem}.png")

    print("\nAll confusion matrix plots generated.")


if __name__ == "__main__":
    main()