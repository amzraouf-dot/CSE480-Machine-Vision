
from pathlib import Path

import numpy as np

from src.nearest_neighbor import predict_1nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BOVW_DIR = PROJECT_ROOT / "features" / "bovw"
RESULTS_DIR = PROJECT_ROOT / "results" / "bovw_1nn"

VOCABULARY_SIZES = [100, 200, 500]
DISTANCE_METRICS = ["euclidean", "cosine"]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    best_result = None

    for k in VOCABULARY_SIZES:
        feature_dir = BOVW_DIR / f"k{k}"

        X_train = np.load(feature_dir / "X_train.npy")
        y_train = np.load(feature_dir / "y_train.npy")

        X_val = np.load(feature_dir / "X_val.npy")
        y_val = np.load(feature_dir / "y_val.npy")

        print(f"\n{'=' * 55}")
        print(f"BoVW VOCABULARY K = {k}")
        print(f"TRAIN images: {len(X_train)}")
        print(f"VAL images: {len(X_val)}")
        print(f"{'=' * 55}")

        for metric in DISTANCE_METRICS:
            # Student 3's complete 1-NN classifier
            predictions = predict_1nn(
                X_train,
                y_train,
                X_val,
                metric=metric
            )

            correct = np.sum(predictions == y_val)
            total = len(y_val)
            accuracy = correct / total * 100

            print(f"\nDistance: {metric}")
            print(f"Correct predictions: {correct}/{total}")
            print(f"Incorrect predictions: {total - correct}")
            print(f"Accuracy: {accuracy:.2f}%")

            output_path = (
                RESULTS_DIR /
                f"predictions_k{k}_{metric}.npz"
            )

            np.savez(
                output_path,
                y_true=y_val,
                y_pred=predictions
            )

            print(f"Predictions saved: {output_path}")

            result = {
                "k": k,
                "metric": metric,
                "accuracy": accuracy
            }

            if (
                best_result is None
                or accuracy > best_result["accuracy"]
            ):
                best_result = result

    print(f"\n{'=' * 55}")
    print("BEST VALIDATION RESULT")
    print(f"{'=' * 55}")
    print(f"Vocabulary: K = {best_result['k']}")
    print(f"Distance: {best_result['metric']}")
    print(f"Accuracy: {best_result['accuracy']:.2f}%")
    print("\nAll 736 VAL images were classified in every run.")


if __name__ == "__main__":
    main()
