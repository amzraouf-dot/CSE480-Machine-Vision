import numpy as np
import pandas as pd
from pathlib import Path

from src.evaluation import evaluate_classifier


FEATURES = Path("features")
RESULTS = Path("results/classification")

HANDCRAFTED = [
    "color",
    "lbp",
    "glcm",
    "hog",
    "pooled_hog",
    "handcrafted"
]


def load_features(feature_set):

    if feature_set in HANDCRAFTED:

        folder = FEATURES / "handcrafted"

        X_train = np.load(
            folder / f"train_{feature_set}_full.npy"
        )

        X_test = np.load(
            folder / f"test_{feature_set}_full.npy"
        )

        y_train = np.load(folder / "train_labels_full.npy")
        y_test = np.load(folder / "test_labels_full.npy")

    else:

        folders = {
            "backbone": FEATURES / "backbone",
            "bovw": FEATURES / "bovw" / "k200",
            "all": FEATURES / "all"
        }

        folder = folders[feature_set]

        X_train = np.load(folder / "X_train.npy")
        X_test = np.load(folder / "X_test.npy")

        y_train = np.load(folder / "y_train.npy")
        y_test = np.load(folder / "y_test.npy")

    y_train = y_train.ravel()
    y_test = y_test.ravel()

    assert X_train.shape[0] == len(y_train) == 2944
    assert X_test.shape[0] == len(y_test) == 3669
    assert X_train.shape[1] == X_test.shape[1]

    return X_train, y_train, X_test, y_test


def save_evaluation(name, evaluation, y_test):

    folder = RESULTS / "confusion_matrices"
    folder.mkdir(parents=True, exist_ok=True)

    labels = evaluation["class_labels"]

    matrix = pd.DataFrame(
        evaluation["confusion_matrix"],
        index=labels,
        columns=labels
    )

    matrix.to_csv(folder / f"{name}.csv")

    folder = RESULTS / "predictions"
    folder.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame({
        "Actual": y_test,
        "Predicted": evaluation["predictions"]
    })

    predictions.to_csv(
        folder / f"{name}.csv",
        index=False
    )


def main():

    validation = pd.read_csv(
        RESULTS / "all_validation_summary.csv"
    )

    final_results = []

    # Evaluate all nine feature representations
    for _, row in validation.iterrows():

        feature_set = row["Feature_Set"]

        print(f"\nEvaluating {feature_set} on TEST...",
              flush=True)

        X_train, y_train, X_test, y_test = load_features(
            feature_set
        )

        # 1-NN baseline: Euclidean distance
        result_1nn = evaluate_classifier(
            X_train, y_train,
            X_test, y_test,
            classifier="1nn",
            metric="euclidean"
        )

        # Best K-NN configuration selected using VAL
        result_knn = evaluate_classifier(
            X_train, y_train,
            X_test, y_test,
            classifier="knn",
            k=int(row["Best_K"]),
            metric=row["Best_Distance"]
        )

        save_evaluation(
            f"{feature_set}_1nn",
            result_1nn,
            y_test
        )

        save_evaluation(
            f"{feature_set}_knn",
            result_knn,
            y_test
        )

        final_row = row.to_dict()

        final_row.update({
            "1NN_TEST_Accuracy": result_1nn["accuracy"],
            "1NN_TEST_Macro_F1": result_1nn["macro_f1"],
            "KNN_TEST_Accuracy": result_knn["accuracy"],
            "KNN_TEST_Macro_F1": result_knn["macro_f1"],
            "KNN_TEST_Time_ms": result_knn["time_per_image_ms"]
        })

        final_results.append(final_row)

        print(f"1-NN TEST: {result_1nn['accuracy']:.2%}")
        print(f"K-NN TEST: {result_knn['accuracy']:.2%}")

    summary = pd.DataFrame(final_results)

    summary.to_csv(
        RESULTS / "final_test_summary.csv",
        index=False
    )

    # Evaluate the previously selected mRMR features
    print("\nEvaluating mRMR representations...")

    X_train, y_train, X_test, y_test = load_features("all")

    mrmr_validation = pd.read_csv(
        RESULTS / "mrmr_validation_results.csv"
    )

    selected = pd.read_csv(
        RESULTS / "mrmr_selected_features.csv"
    )

    mrmr_results = []

    for _, row in mrmr_validation.iterrows():

        count = int(row["Selected_Features"])

        indices = selected.loc[
            selected["Selected_Count"] == count,
            "Feature_Index"
        ].to_numpy(dtype=int)

        assert len(indices) == count
        assert len(np.unique(indices)) == count
        assert np.all(indices >= 0)
        assert np.all(indices < X_train.shape[1])

        evaluation = evaluate_classifier(
            X_train[:, indices],
            y_train,
            X_test[:, indices],
            y_test,
            classifier="knn",
            k=int(row["KNN_K"]),
            metric=row["Distance"]
        )

        save_evaluation(
            f"mrmr_{count}_knn",
            evaluation,
            y_test
        )

        final_row = row.to_dict()

        final_row.update({
            "TEST_Accuracy": evaluation["accuracy"],
            "TEST_Macro_F1": evaluation["macro_f1"],
            "TEST_Prediction_Time_ms":
                evaluation["time_per_image_ms"]
        })

        mrmr_results.append(final_row)

        print(
            f"mRMR-{count} TEST: "
            f"{evaluation['accuracy']:.2%}"
        )

    mrmr_summary = pd.DataFrame(mrmr_results)

    mrmr_summary.to_csv(
        RESULTS / "mrmr_test_results.csv",
        index=False
    )

    print("\nFINAL TEST RESULTS")
    print(summary.to_string(index=False))

    print("\nMRMR TEST RESULTS")
    print(mrmr_summary.to_string(index=False))

    print("\nAll 21 final experiments completed.")
    print("Results saved successfully.")


if __name__ == "__main__":
    main()