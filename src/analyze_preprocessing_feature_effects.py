
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.dataset import load_dataset

from src.preprocessing import (
    resize_image,
    mean_filter,
    gaussian_filter,
    median_filter,
    histogram_equalization,
    contrast_stretching,
    intensity_normalization,
)

from src.color_features import extract_color_features
from src.lbp import extract_lbp_features
from src.glcm import extract_glcm_features
from src.hog import extract_pooled_hog_features


# ==========================================
# 1. EXPERIMENT SETTINGS
# ==========================================

SEED = 42
SAMPLE_COUNT = 100
BASELINE_SIZE = 128

TABLE_DIR = Path("results/tables")
FIGURE_DIR = Path("results/figures/preprocessing")

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

DESCRIPTORS = {
    "color": extract_color_features,
    "lbp": extract_lbp_features,
    "glcm": extract_glcm_features,
    "pooled_hog": extract_pooled_hog_features,
}

EXPECTED_COUNTS = {
    "color": 88,
    "lbp": 170,
    "glcm": 40,
    "pooled_hog": 144,
}


# ==========================================
# 2. CONTROLLED PREPROCESSING CONFIGURATIONS
# ==========================================

OPERATIONS = {
    "baseline_128": lambda img: resize_image(
        img, 128
    ),

    "mean": lambda img: mean_filter(
        resize_image(img, 128),
        kernel_size=3
    ),

    "gaussian": lambda img: gaussian_filter(
        resize_image(img, 128),
        kernel_size=3,
        sigma=1.0
    ),

    "median": lambda img: median_filter(
        resize_image(img, 128),
        kernel_size=3
    ),

    "equalization": lambda img:
        histogram_equalization(
            resize_image(img, 128)
        ),

    "stretching": lambda img:
        contrast_stretching(
            resize_image(img, 128)
        ),

    "normalization": lambda img:
        intensity_normalization(
            resize_image(img, 128)
        ),

    "resize_96": lambda img:
        resize_image(img, 96),

    "resize_64": lambda img:
        resize_image(img, 64),
}


# ==========================================
# 3. LOAD A FIXED TRAIN SUBSET
# ==========================================

def load_train_subset():

    dataset = load_dataset("train")

    rng = np.random.default_rng(SEED)

    indices = np.sort(
        rng.choice(
            len(dataset),
            size=min(SAMPLE_COUNT, len(dataset)),
            replace=False,
        )
    )

    images = []

    for index in indices:

        pil_image, _ = dataset[int(index)]

        image = np.asarray(
            pil_image.convert("RGB"),
            dtype=np.uint8
        )

        images.append(image)

    index_path = (
        TABLE_DIR /
        "preprocessing_feature_effects_indices.csv"
    )

    np.savetxt(
        index_path,
        indices,
        fmt="%d",
        delimiter=",",
        header="train_subset_index",
        comments=""
    )

    print("Dataset: Oxford-IIIT Pet")
    print("Split: TRAIN only")
    print("Seed:", SEED)
    print("Selected images:", len(images))

    return images


# ==========================================
# 4. EXTRACT FIXED-DIMENSION DESCRIPTORS
# ==========================================

def extract_descriptor_matrices(images, operation):

    collected = {
        name: []
        for name in DESCRIPTORS
    }

    for image in images:

        processed = operation(image.copy())

        for name, extractor in DESCRIPTORS.items():

            vector = np.asarray(
                extractor(processed),
                dtype=np.float64
            )

            assert vector.shape == (
                EXPECTED_COUNTS[name],
            ), f"Unexpected dimensions: {name}"

            assert np.all(np.isfinite(vector)), (
                f"Invalid values: {name}"
            )

            collected[name].append(vector)

    matrices = {
        name: np.stack(vectors, axis=0)
        for name, vectors in collected.items()
    }

    return matrices


# ==========================================
# 5. FIT BASELINE SCALING STATISTICS
# ==========================================

def fit_baseline_scaler(baseline):

    scaler = {}

    for name, matrix in baseline.items():

        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)

        # Match the zero-variance handling
        # used by the classifier.
        std = np.where(
            std == 0.0,
            1.0,
            std
        )

        scaler[name] = {
            "mean": mean,
            "std": std
        }

    return scaler


# ==========================================
# 6. MEASURE DESCRIPTOR CHANGES
# ==========================================

def measure_change(
    baseline,
    transformed,
    scaler
):

    # Standardized paired differences.
    # Baseline means cancel when subtracting
    # two standardized feature vectors.
    difference = (
        transformed - baseline
    ) / scaler["std"]

    # RMS difference per image.
    per_image_rms = np.sqrt(
        np.mean(
            difference ** 2,
            axis=1
        )
    )

    return {
        "mean_rms": float(
            per_image_rms.mean()
        ),

        "std_rms": float(
            per_image_rms.std()
        ),

        "median_rms": float(
            np.median(per_image_rms)
        ),
    }


# ==========================================
# 7. SAVE NUMERICAL RESULTS
# ==========================================

def save_results(rows):

    path = (
        TABLE_DIR /
        "preprocessing_feature_effects.csv"
    )

    fieldnames = [
        "configuration",
        "descriptor",
        "feature_count",
        "sample_count",
        "mean_rms_change",
        "std_rms_change",
        "median_rms_change",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


# ==========================================
# 8. GENERATE FEATURE-EFFECT HEATMAP
# ==========================================

def plot_results(rows):

    names = list(OPERATIONS.keys())
    descriptors = list(DESCRIPTORS.keys())

    lookup = {
        (
            row["configuration"],
            row["descriptor"]
        ): row["mean_rms_change"]
        for row in rows
    }

    matrix = np.array([
        [
            lookup[(name, descriptor)]
            for descriptor in descriptors
        ]
        for name in names
    ])

    fig, ax = plt.subplots(
        figsize=(10, 7),
        constrained_layout=True
    )

    heatmap = ax.imshow(
        matrix,
        cmap="viridis",
        aspect="auto",
        vmin=0
    )

    ax.set_xticks(
        np.arange(len(descriptors))
    )

    ax.set_xticklabels([
        "Colour (88)",
        "LBP (170)",
        "GLCM (40)",
        "Pooled HOG (144)"
    ])

    ax.set_yticks(
        np.arange(len(names))
    )

    ax.set_yticklabels([
        "128x128 baseline",
        "Mean filtering",
        "Gaussian filtering",
        "Median filtering",
        "Histogram equalisation",
        "Contrast stretching",
        "Intensity normalisation",
        "Resize 96x96",
        "Resize 64x64",
    ])

    threshold = matrix.max() / 2

    for row in range(matrix.shape[0]):

        for col in range(matrix.shape[1]):

            value = matrix[row, col]

            ax.text(
                col,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=(
                    "black"
                    if value > threshold
                    else "white"
                ),
                fontsize=10
            )

    colorbar = fig.colorbar(
        heatmap,
        ax=ax
    )

    colorbar.set_label(
        "Mean standardized RMS change"
    )

    ax.set_title(
        "Effect of Preprocessing on Handcrafted Features\n"
        "100 TRAIN images | Fixed 442-feature representation"
    )

    path = (
        FIGURE_DIR /
        "preprocessing_feature_effects.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path)


# ==========================================
# 9. MAIN EXPERIMENT
# ==========================================

def main():

    print("=" * 65)
    print("PREPROCESSING FEATURE-EFFECT ANALYSIS")
    print("=" * 65)

    images = load_train_subset()

    print("\nExtracting baseline features...")

    baseline = extract_descriptor_matrices(
        images,
        OPERATIONS["baseline_128"]
    )

    scaler = fit_baseline_scaler(baseline)

    rows = []

    for index, (name, operation) in enumerate(
        OPERATIONS.items(),
        start=1
    ):

        print(
            f"\n[{index}/{len(OPERATIONS)}] "
            f"{name}"
        )

        if name == "baseline_128":

            transformed = baseline

        else:

            transformed = extract_descriptor_matrices(
                images,
                operation
            )

        for descriptor in DESCRIPTORS:

            metrics = measure_change(
                baseline[descriptor],
                transformed[descriptor],
                scaler[descriptor]
            )

            row = {
                "configuration": name,
                "descriptor": descriptor,
                "feature_count":
                    EXPECTED_COUNTS[descriptor],
                "sample_count": len(images),
                "mean_rms_change":
                    metrics["mean_rms"],
                "std_rms_change":
                    metrics["std_rms"],
                "median_rms_change":
                    metrics["median_rms"],
            }

            rows.append(row)

            print(
                f"  {descriptor:12s}: "
                f"{metrics['mean_rms']:.6f}"
            )

            assert np.all(
                np.isfinite(
                    list(metrics.values())
                )
            )

            if name == "baseline_128":

                assert metrics["mean_rms"] == 0.0

    assert len(rows) == 36

    save_results(rows)
    plot_results(rows)

    print("\n" + "=" * 65)
    print("All 9 configurations analysed.")
    print("All 36 descriptor comparisons completed.")
    print("No VAL or TEST images used.")
    print("Existing feature caches unchanged.")
    print("=" * 65)


if __name__ == "__main__":
    main()
