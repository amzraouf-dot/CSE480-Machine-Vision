import numpy as np
import pandas as pd
from pathlib import Path

from src.evaluation import (
    evaluate_classifier,
    grid_search_knn
)


def main():

    feature_path = Path("features/handcrafted")
    results_path = Path("results/classification")

    results_path.mkdir(parents=True, exist_ok=True)

    feature_sets = [
        "color",
        "lbp",
        "glcm",
        "hog",
        "pooled_hog",
        "handcrafted"
    ]

    y_train = np.load(feature_path / "train_labels_full.npy")
    y_val = np.load(feature_path / "val_labels_full.npy")

    summary = []
    all_grid_results = []

    for name in feature_sets:

        print(f"\nEvaluating {name}...", flush=True)

        X_train = np.load(
            feature_path / f"train_{name}_full.npy"
        )

        X_val = np.load(
            feature_path / f"val_{name}_full.npy"
        )

        # Evaluate Euclidean 1-NN
        result_1nn = evaluate_classifier(
            X_train, y_train, X_val, y_val,
            classifier="1nn"
        )

        # Perform K-NN grid search
        grid_results, best = grid_search_knn(
            X_train, y_train, X_val, y_val
        )

        grid_results.insert(0, "Feature_Set", name)
        all_grid_results.append(grid_results)

        # Save the best results
        summary.append({
            "Feature_Set": name,
            "Feature_Count": X_train.shape[1],
            "1NN_VAL_Accuracy": result_1nn["accuracy"],
            "1NN_VAL_Macro_F1": result_1nn["macro_f1"],
            "Best_K": int(best["K"]),
            "Best_Distance": best["Distance"],
            "KNN_VAL_Accuracy": best["VAL_Accuracy"],
            "KNN_VAL_Macro_F1": best["VAL_Macro_F1"]
        })

        print(f"1-NN accuracy: {result_1nn['accuracy']:.2%}")
        print(f"Best K: {best['K']}")
        print(f"Best distance: {best['Distance']}")
        print(f"K-NN accuracy: {best['VAL_Accuracy']:.2%}")

    summary_df = pd.DataFrame(summary)
    grid_df = pd.concat(all_grid_results, ignore_index=True)

    summary_df.to_csv(
        results_path / "handcrafted_validation_summary.csv",
        index=False
    )

    grid_df.to_csv(
        results_path / "handcrafted_grid_search.csv",
        index=False
    )

    print("\nFINAL VALIDATION RESULTS")
    print(summary_df.to_string(index=False))

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()