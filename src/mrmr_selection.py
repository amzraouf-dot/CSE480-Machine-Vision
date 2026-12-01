import numpy as np
import pandas as pd
from src.evaluation import evaluate_classifier
from mrmr import mrmr_classif
from time import perf_counter


def select_features_mrmr(X_train, y_train, k):

    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)

    # Remove constant features from the selection candidates
    valid_indices = np.flatnonzero(
        np.std(X_train, axis=0) > 0
    )

    if not 1 <= k <= len(valid_indices):
        raise ValueError("Invalid number of selected features")

    # Convert to pandas format, preserving original indices
    X_df = pd.DataFrame(
        X_train[:, valid_indices],
        columns=[str(i) for i in valid_indices]
    )

    y_series = pd.Series(y_train)

    start = perf_counter()

    # Apply mRMR
    selected = mrmr_classif(
        X=X_df,
        y=y_series,
        K=k,
        relevance="f",
        redundancy="c",
        denominator="mean",
        n_jobs=1,
        show_progress=False
    )

    selection_time = perf_counter() - start

    selected_indices = np.array(selected, dtype=int)

    if len(selected_indices) != k:
        raise ValueError("mRMR returned fewer features than requested")

    return selected_indices, selection_time

def evaluate_mrmr(X_train, y_train, X_val, y_val,
                  best_k, best_metric):

    feature_counts = [20, 50, 100]

    results = []
    selected_features = {}

    for n_features in feature_counts:

        # Select features using TRAIN only
        indices, selection_time = select_features_mrmr(
            X_train, y_train, n_features
        )

        selected_features[n_features] = indices

        # Extract the selected columns
        X_train_reduced = X_train[:, indices]
        X_val_reduced = X_val[:, indices]

        # Evaluate using the previously selected K-NN settings
        evaluation = evaluate_classifier(
            X_train_reduced,
            y_train,
            X_val_reduced,
            y_val,
            classifier="knn",
            k=best_k,
            metric=best_metric
        )

        results.append({
            "Selected_Features": n_features,
            "KNN_K": best_k,
            "Distance": best_metric,
            "VAL_Accuracy": evaluation["accuracy"],
            "VAL_Macro_F1": evaluation["macro_f1"],
            "Selection_Time_s": selection_time,
            "Prediction_Time_ms": evaluation["time_per_image_ms"]
        })

    results = pd.DataFrame(results)

    return results, selected_features