
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

from src.dataset import load_dataset

from src.preprocessing import (
    mean_filter,
    gaussian_filter,
    median_filter,
    histogram_equalization,
    contrast_stretching,
    intensity_normalization,
    resize_image,
    compute_histogram,
)


# ==========================================
# 1. OUTPUT DIRECTORY
# ==========================================

OUTPUT_DIR = Path("results/figures/preprocessing")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SELECTED_RESOLUTION = 96


# ==========================================
# 2. HISTOGRAM HELPER FUNCTION
# ==========================================

def intensity_histogram(image):

    # Convert RGB to HSV using allowed library
    # colour conversion.
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    # Extract the HSV value channel.
    intensity = hsv[:, :, 2]

    # Use our own histogram implementation.
    histogram = compute_histogram(intensity)

    histogram = histogram.astype(np.float64)

    # L1 normalisation for fair comparison
    # between images of different resolutions.
    histogram /= max(histogram.sum(), 1)

    return histogram


# ==========================================
# 3. LOAD AN OFFICIAL TRAIN IMAGE
# ==========================================

def load_example_image():

    dataset = load_dataset("train")

    pil_image, label = dataset[0]

    image = np.asarray(
        pil_image.convert("RGB"),
        dtype=np.uint8
    )

    print("Dataset: Oxford-IIIT Pet")
    print("Split: TRAIN")
    print("Image index: 0")
    print("Class label:", label)
    print("Original image shape:", image.shape)

    return image


# ==========================================
# 4. PREPROCESSING OPERATIONS
# ==========================================

def generate_preprocessing_comparison(image):

    # Keep the resolution fixed when comparing
    # individual preprocessing operations.
    original = resize_image(image, 128)

    operations = {
        "Original (128x128)": lambda img: img.copy(),

        "Mean Filter": lambda img: mean_filter(
            img, kernel_size=3
        ),

        "Gaussian Filter": lambda img: gaussian_filter(
            img, kernel_size=3, sigma=1.0
        ),

        "Median Filter": lambda img: median_filter(
            img, kernel_size=3
        ),

        "Histogram Equalisation":
            histogram_equalization,

        "Contrast Stretching":
            contrast_stretching,

        "Intensity Normalisation":
            intensity_normalization,
    }

    processed_images = {}
    histograms = {}

    # Apply every operation independently
    # to the same resized image.
    for name, operation in operations.items():

        start = perf_counter()

        processed = operation(original.copy())

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        print(f"{name}: {elapsed_ms:.3f} ms")

        processed_images[name] = processed

        histograms[name] = intensity_histogram(
            processed
        )

    # Shared vertical scale for every histogram.
    y_max = max(
        histogram.max()
        for histogram in histograms.values()
    ) * 1.10

    fig, axes = plt.subplots(
        len(operations),
        2,
        figsize=(12, 21),
        constrained_layout=True,
        gridspec_kw={
            "width_ratios": [1, 2]
        }
    )

    for row, name in enumerate(operations):

        processed = processed_images[name]

        # Display the processed image.
        axes[row, 0].imshow(
            processed,
            interpolation="nearest"
        )

        axes[row, 0].set_title(
            name,
            fontsize=12
        )

        axes[row, 0].axis("off")

        # Display the custom intensity histogram.
        axes[row, 1].plot(
            np.arange(256),
            histograms[name],
            color="black",
            linewidth=1.3
        )

        axes[row, 1].set_title(
            f"{name} - Intensity Histogram",
            fontsize=11
        )

        axes[row, 1].set_ylabel(
            "Normalised Frequency"
        )

        axes[row, 1].set_xlim(0, 255)
        axes[row, 1].set_ylim(0, y_max)

        axes[row, 1].grid(
            alpha=0.2,
            linestyle="--"
        )

        if row == len(operations) - 1:

            axes[row, 1].set_xlabel(
                "HSV Value Intensity (0-255)"
            )

    fig.suptitle(
        "Oxford-IIIT Pet - Preprocessing Comparison",
        fontsize=16,
        fontweight="bold"
    )

    figure_path = (
        OUTPUT_DIR / "preprocessing_comparison.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", figure_path)


# ==========================================
# 5. RESOLUTION COMPARISON WITH HISTOGRAMS
# ==========================================

def generate_resolution_comparison(image):

    height, width = image.shape[:2]

    resolutions = {
        f"Original ({width}x{height})":
            image.copy(),

        "128x128":
            resize_image(image, 128),

        "96x96 (Selected)":
            resize_image(image, 96),

        "64x64":
            resize_image(image, 64),
    }

    histograms = {}

    # Calculate the histogram directly
    # from each image's actual pixel values.
    for name, resized in resolutions.items():

        histograms[name] = intensity_histogram(
            resized
        )

    # Shared vertical scale for comparison.
    y_max = max(
        histogram.max()
        for histogram in histograms.values()
    ) * 1.10

    fig, axes = plt.subplots(
        len(resolutions),
        2,
        figsize=(12, 12),
        constrained_layout=True,
        gridspec_kw={
            "width_ratios": [1, 2]
        }
    )

    for row, (name, resized) in enumerate(
        resolutions.items()
    ):

        selected = "Selected" in name

        title_color = (
            "darkgreen"
            if selected
            else "black"
        )

        # Display original or resized image.
        axes[row, 0].imshow(
            resized,
            interpolation="nearest"
        )

        axes[row, 0].set_title(
            name,
            fontsize=12,
            color=title_color,
            fontweight=(
                "bold" if selected else "normal"
            )
        )

        axes[row, 0].axis("off")

        # Display normalised histogram.
        axes[row, 1].plot(
            np.arange(256),
            histograms[name],
            color=title_color,
            linewidth=1.3
        )

        axes[row, 1].set_title(
            f"{name} - Intensity Histogram",
            fontsize=11,
            color=title_color
        )

        axes[row, 1].set_ylabel(
            "Normalised Frequency"
        )

        axes[row, 1].set_xlim(0, 255)
        axes[row, 1].set_ylim(0, y_max)

        axes[row, 1].grid(
            alpha=0.2,
            linestyle="--"
        )

        if row == len(resolutions) - 1:

            axes[row, 1].set_xlabel(
                "HSV Value Intensity (0-255)"
            )

        print(
            f"{name}: "
            f"shape={resized.shape}, "
            f"histogram sum="
            f"{histograms[name].sum():.6f}"
        )

    fig.suptitle(
        "Oxford-IIIT Pet - Resolution and "
        "Intensity Histogram Comparison",
        fontsize=15,
        fontweight="bold"
    )

    figure_path = (
        OUTPUT_DIR /
        "resolution_histogram_comparison.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", figure_path)


# ==========================================
# 6. VERIFY GENERATED HISTOGRAMS
# ==========================================

def verify_histograms(image):

    for size in (128, 96, 64):

        resized = resize_image(image, size)

        histogram = intensity_histogram(resized)

        assert resized.shape == (size, size, 3)

        assert histogram.shape == (256,)

        assert np.all(np.isfinite(histogram))

        assert np.all(histogram >= 0)

        assert np.isclose(histogram.sum(), 1.0)

        print(
            f"Verification passed: "
            f"{size}x{size}, "
            f"256 histogram bins, "
            f"normalised sum=1"
        )


# ==========================================
# 7. MAIN
# ==========================================

def main():

    print("=" * 60)
    print("OXFORD-IIIT PET PREPROCESSING VISUALISATION")
    print("=" * 60)

    image = load_example_image()

    print("\n--- Histogram Verification ---")

    verify_histograms(image)

    print("\n--- Preprocessing Comparison ---")

    generate_preprocessing_comparison(image)

    print("\n--- Resolution Comparison ---")

    generate_resolution_comparison(image)

    print("\n" + "=" * 60)

    print("All preprocessing figures generated!")

    print(
        f"Selected preprocessing: "
        f"{SELECTED_RESOLUTION}x"
        f"{SELECTED_RESOLUTION}, resize only"
    )

    print(f"Output directory: {OUTPUT_DIR}")

    print("=" * 60)


if __name__ == "__main__":
    main()
