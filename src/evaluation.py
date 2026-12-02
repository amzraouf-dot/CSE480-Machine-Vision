import numpy as np
import pandas as pd
from time import perf_counter
from sklearn.metrics import accuracy_score, f1_score

from src.nearest_neighbor import predict_knn
from sklearn.metrics import confusion_matrix
from src.nearest_neighbor import predict_1nn


def grid_search_knn(X_train, y_train, X_val, y_val):

    k_values = [3, 5, 9, 15]
    metrics = ["euclidean", "cosine"]

    results = []

    for k in k_values:

        for metric in metrics:

            start = perf_counter()

            predictions = predict_knn(
                X_train,
                y_train,
                X_val,
                k=k,
                metric=metric
            )

            elapsed = perf_counter() - start

            accuracy = accuracy_score(y_val, predictions)

            macro_f1 = f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            )

            results.append({
                "K": k,
                "Distance": metric,
                "Weighting": "uniform",
                "VAL_Accuracy": accuracy,
                "VAL_Macro_F1": macro_f1,
                "Time_Per_Image_ms": elapsed * 1000 / len(X_val)
            })

    results = pd.DataFrame(results)

    # Select the best configuration using VAL accuracy
    best = results.loc[results["VAL_Accuracy"].idxmax()]

    return results, best

def evaluate_classifier(
    X_train, y_train, X_eval, y_eval,
    classifier="knn", k=3, metric="euclidean"
):

    start = perf_counter()

    if classifier == "1nn":

        predictions = predict_1nn(
            X_train, y_train, X_eval,
            metric="euclidean"
        )

    elif classifier == "knn":

        predictions = predict_knn(
            X_train, y_train, X_eval,
            k=k, metric=metric
        )

    else:
        raise ValueError("Unsupported classifier")

    elapsed = perf_counter() - start

    class_labels = np.unique(y_train)

    accuracy = accuracy_score(y_eval, predictions)

    macro_f1 = f1_score(
        y_eval, predictions,
        labels=class_labels,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        y_eval, predictions,
        labels=class_labels
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": cm,
        "class_labels": class_labels,
        "predictions": predictions,
        "feature_count": X_train.shape[1],
        "time_per_image_ms": elapsed * 1000 / len(X_eval)
    }