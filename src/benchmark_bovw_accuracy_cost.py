from pathlib import Path
from time import perf_counter
import csv
import joblib
import numpy as np
import matplotlib.pyplot as plt

from src.bovw import encode_bovw
from src.nearest_neighbor import predict_1nn

ROOT = Path(".")
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

EXPECTED = {
    (100, "euclidean"): 8.56,
    (100, "cosine"): 10.05,
    (200, "euclidean"): 9.92,
    (200, "cosine"): 9.10,
    (500, "euclidean"): 8.15,
    (500, "cosine"): 10.87,
}

# Exactly the same 64 TRAIN images for all vocabularies.
descriptors = [
    np.load(ROOT / "features" / "sift" / "train" / f"{i:05d}.npy")
    for i in range(64)
]

rows = []

for vocab_size in [100, 200, 500]:
    print(f"\nBenchmarking BoVW K={vocab_size}", flush=True)

    model = joblib.load(
        ROOT / "features" / "vocabularies" / f"kmeans_{vocab_size}.joblib"
    )

    # Warm up encoding, then time repeated full 64-image passes.
    encode_bovw(descriptors[0], model)
    encoding_passes = []

    for _ in range(3):
        start = perf_counter()
        for desc in descriptors:
            encode_bovw(desc, model)
        encoding_passes.append((perf_counter() - start) * 1000 / 64)

    encoding_ms = float(np.median(encoding_passes))

    folder = ROOT / "features" / "bovw" / f"k{vocab_size}"
    X_train = np.load(folder / "X_train.npy")
    X_val = np.load(folder / "X_val.npy")
    y_train = np.load(folder / "y_train.npy")
    y_val = np.load(folder / "y_val.npy")

    for metric in ["euclidean", "cosine"]:
        # Reuse the project's actual nearest-neighbour implementation.
        def predict():
            return predict_1nn(
                X_train,
                y_train,
                X_val,
                metric=metric,
            )

        predictions = predict()  # Warm-up.
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        accuracy = float(
            np.mean(np.asarray(predictions).reshape(-1) == y_val) * 100
        )

        prediction_passes = []
        for _ in range(3):
            start = perf_counter()
            predict()
            prediction_passes.append(
                (perf_counter() - start) * 1000 / len(y_val)
            )

        prediction_ms = float(np.median(prediction_passes))

        print(
            f"  {metric:9s} accuracy={accuracy:.2f}% | "
            f"encoding={encoding_ms:.3f} ms/image | "
            f"1-NN={prediction_ms:.3f} ms/image",
            flush=True,
        )

        expected = EXPECTED[(vocab_size, metric)]
        if abs(accuracy - expected) > 0.02:
            print(
                f"  WARNING: expected {expected:.2f}% from previous results"
            )

        rows.append({
            "vocabulary_size": vocab_size,
            "distance": metric,
            "val_images": len(y_val),
            "val_accuracy_percent": round(accuracy, 4),
            "bovw_encoding_ms_per_image": round(encoding_ms, 5),
            "prediction_ms_per_image": round(prediction_ms, 5),
            "encoding_sample_images": 64,
            "timing_repeats": 3,
        })

csv_path = TABLES / "bovw_accuracy_vs_cost.csv"

with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for metric, marker in [("euclidean", "o"), ("cosine", "s")]:
    subset = [r for r in rows if r["distance"] == metric]

    for ax, cost_key in [
        (axes[0], "bovw_encoding_ms_per_image"),
        (axes[1], "prediction_ms_per_image"),
    ]:
        ax.plot(
            [r[cost_key] for r in subset],
            [r["val_accuracy_percent"] for r in subset],
            marker=marker,
            label=metric.capitalize(),
        )

        for r in subset:
            ax.annotate(
                f"K={r['vocabulary_size']}",
                (
                    r[cost_key],
                    r["val_accuracy_percent"],
                ),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

axes[0].set_xlabel("BoVW encoding time (ms/image)")
axes[0].set_title("Accuracy vs BoVW encoding cost")

axes[1].set_xlabel("1-NN prediction time (ms/VAL image)")
axes[1].set_title("Accuracy vs classification cost")

for ax in axes:
    ax.set_ylabel("1-NN validation accuracy (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle("BoVW vocabulary accuracy-versus-cost comparison")
fig.tight_layout()

png_path = FIGURES / "bovw_accuracy_vs_cost.png"
fig.savefig(png_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print("\nSAVED:")
print(csv_path)
print(png_path)
