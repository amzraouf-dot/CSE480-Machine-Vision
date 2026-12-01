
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
    compute_histogram
)


# ==========================================
# 1. OUTPUT DIRECTORY
# ==========================================

OUTPUT_DIR = Path("results/figures/preprocessing")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD AN OFFICIAL TRAIN IMAGE
# ==========================================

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

original = resize_image(image, 128)


# ==========================================
# 3. PREPROCESSING OPERATIONS
# ==========================================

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

    "Histogram Equalisation": histogram_equalization,

    "Contrast Stretching": contrast_stretching,

    "Intensity Normalisation": intensity_normalization
}


# ==========================================
# 4. PREPROCESSING COMPARISON FIGURE
# ==========================================

fig, axes = plt.subplots(
    len(operations),
    2,
    figsize=(11, 20),
    constrained_layout=True,
    gridspec_kw={"width_ratios": [1, 2]}
)

for row, (name, operation) in enumerate(
    operations.items()
):

    start = perf_counter()

    processed = operation(original)

    elapsed_ms = (
        perf_counter() - start
    ) * 1000

    print(f"{name}: {elapsed_ms:.3f} ms")

    # Display image
    axes[row, 0].imshow(processed)
    axes[row, 0].set_title(name)
    axes[row, 0].axis("off")

    # Calculate HSV value-channel histogram
    hsv = cv2.cvtColor(
        processed,
        cv2.COLOR_RGB2HSV
    )

    intensity = hsv[:, :, 2]

    histogram = compute_histogram(intensity)
    histogram = histogram / max(
        histogram.sum(), 1
    )

    axes[row, 1].plot(
        np.arange(256),
        histogram,
        color="black",
        linewidth=1.5
    )

    axes[row, 1].set_title(
        f"{name} - Intensity Histogram"
    )

    axes[row, 1].set_ylabel(
        "Normalised Frequency"
    )

    axes[row, 1].set_xlim(0, 255)

    if row == len(operations) - 1:
        axes[row, 1].set_xlabel(
            "Intensity (0-255)"
        )


fig.suptitle(
    "Oxford-IIIT Pet - Preprocessing Comparison",
    fontsize=15
)

figure_path = (
    OUTPUT_DIR / "preprocessing_comparison.png"
)

fig.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved:", figure_path)


# ==========================================
# 5. RESOLUTION COMPARISON
# ==========================================

sizes = [128, 96, 64]

fig, axes = plt.subplots(
    1,
    3,
    figsize=(12, 4),
    constrained_layout=True
)

for ax, size in zip(axes, sizes):

    resized = resize_image(image, size)

    ax.imshow(
        resized,
        interpolation="nearest"
    )

    ax.set_title(f"{size}x{size}")
    ax.axis("off")


fig.suptitle(
    "Oxford-IIIT Pet - Resolution Comparison",
    fontsize=14
)

figure_path = (
    OUTPUT_DIR / "resolution_comparison.png"
)

fig.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved:", figure_path)

print("\nAll preprocessing figures generated!")
