import numpy as np
import pandas as pd
from pathlib import Path

from src.evaluation import (
    evaluate_classifier,
    grid_search_knn
)


def main():

    results_path = Path("results/classification")

    feature_sets = {
        "backbone": Path("features/backbone"),
        "bovw": Path("features/bovw/k200"),
        "all": Path("features/all")
    }

    summary = []
    all_grid_results = []

    for name, path in feature_sets.items():

        print(f"\nEvaluating {name}...", flush=True)

        X_train = np.load(path / "X_train.npy")
        y_train = np.load(path / "y_train.npy")

        X_val = np.load(path / "X_val.npy")
        y_val = np.load(path / "y_val.npy")

        # Euclidean 1-NN baseline
        result_1nn = evaluate_classifier(
            X_train, y_train, X_val, y_val,
            classifier="1nn"
        )

        # K-NN grid search
        grid_results, best = grid_search_knn(
            X_train, y_train, X_val, y_val
        )

        grid_results.insert(0, "Feature_Set", name)
        all_grid_results.append(grid_results)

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

        print(f"Feature count: {X_train.shape[1]}")
        print(f"1-NN accuracy: {result_1nn['accuracy']:.2%}")
        print(f"Best K: {best['K']}")
        print(f"Best distance: {best['Distance']}")
        print(f"K-NN accuracy: {best['VAL_Accuracy']:.2%}")

    remaining_summary = pd.DataFrame(summary)

    remaining_grid = pd.concat(
        all_grid_results, ignore_index=True
    )

    # Load previous handcrafted results
    handcrafted_summary = pd.read_csv(
        results_path / "handcrafted_validation_summary.csv"
    )

    handcrafted_grid = pd.read_csv(
        results_path / "handcrafted_grid_search.csv"
    )

    # Combine all nine feature sets
    final_summary = pd.concat(
        [handcrafted_summary, remaining_summary],
        ignore_index=True
    )

    final_grid = pd.concat(
        [handcrafted_grid, remaining_grid],
        ignore_index=True
    )

    final_summary.to_csv(
        results_path / "all_validation_summary.csv",
        index=False
    )

    final_grid.to_csv(
        results_path / "all_grid_search.csv",
        index=False
    )

    print("\nFINAL RESULTS — ALL NINE FEATURE SETS")
    print(final_summary.to_string(index=False))

    print(f"\nTotal grid search configurations: {len(final_grid)}")
    print("Results saved successfully.")


if __name__ == "__main__":
    main()