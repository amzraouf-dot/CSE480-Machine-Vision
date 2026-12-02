import numpy as np
import pandas as pd
import json
from pathlib import Path

from src.mrmr_selection import evaluate_mrmr


def main():

    feature_path = Path("features/all")
    results_path = Path("results/classification")

    # Load ALL features
    X_train = np.load(feature_path / "X_train.npy")
    y_train = np.load(feature_path / "y_train.npy")

    X_val = np.load(feature_path / "X_val.npy")
    y_val = np.load(feature_path / "y_val.npy")

    # Load the best K-NN settings for ALL
    summary = pd.read_csv(
        results_path / "all_validation_summary.csv"
    )

    best_all = summary[
        summary["Feature_Set"] == "all"
    ].iloc[0]

    best_k = int(best_all["Best_K"])
    best_metric = best_all["Best_Distance"]

    print("Running mRMR on ALL features...", flush=True)
    print(f"Original features: {X_train.shape[1]}")
    print(f"K-NN K: {best_k}")
    print(f"Distance: {best_metric}")

    # Run mRMR validation experiments
    results, selected_features = evaluate_mrmr(
        X_train, y_train,
        X_val, y_val,
        best_k, best_metric
    )

    # Load the feature dictionary
    with open(
        "features/feature_dictionary.json",
        encoding="utf-8"
    ) as f:
        dictionary = json.load(f)

    dictionary_by_index = {
        entry["index"]: entry
        for entry in dictionary
    }

    feature_details = []

    for count, indices in selected_features.items():

        # Save selected indices for final TEST evaluation
        np.save(
            results_path / f"mrmr_selected_{count}.npy",
            indices
        )

        for index in indices:

            entry = dictionary_by_index[int(index)]

            feature_details.append({
                "Selected_Count": count,
                "Feature_Index": int(index),
                "Feature_Name": entry["name"],
                "Method": entry["method"]
            })

    # Save results
    results.to_csv(
        results_path / "mrmr_validation_results.csv",
        index=False
    )

    details_df = pd.DataFrame(feature_details)

    details_df.to_csv(
        results_path / "mrmr_selected_features.csv",
        index=False
    )

    # Count selected features by method
    method_counts = pd.crosstab(
        details_df["Selected_Count"],
        details_df["Method"]
    )

    method_counts.to_csv(
        results_path / "mrmr_feature_method_counts.csv"
    )

    # Select the best number of features
    best = results.loc[
        results["VAL_Accuracy"].idxmax()
    ]

    print("\nMRMR VALIDATION RESULTS")
    print(results.to_string(index=False))

    print("\nSELECTED FEATURES BY METHOD")
    print(method_counts)

    print("\nBEST MRMR CONFIGURATION")
    print(best)

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()