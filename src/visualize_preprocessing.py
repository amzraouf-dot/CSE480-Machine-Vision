
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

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
# 1. FILE PATHS
# ==========================================

IMAGE_PATH = Path("data/sample_pet.jpg")
OUTPUT_DIR = Path("results/figures/preprocessing")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD THE IMAGE
# ==========================================

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Cannot load image: {IMAGE_PATH}"
    )

image = cv2.cvtColor(
    image, cv2.COLOR_BGR2RGB
)

print("Original image shape:", image.shape)

original = resize_image(image, 128)


# ==========================================
# 3. DEFINE PREPROCESSING OPERATIONS
# ==========================================

operations = {
    "Original": lambda img: img.copy(),
    "Mean Filter": mean_filter,
    "Gaussian Filter": gaussian_filter,
    "Median Filter": median_filter,
    "Histogram Equalisation": histogram_equalization,
    "Contrast Stretching": contrast_stretching,
    "Intensity Normalisation": intensity_normalization
}


# ==========================================
# 4. APPLY OPERATIONS AND PLOT RESULTS
# ==========================================

fig, axes = plt.subplots(
    len(operations), 2,
    figsize=(10, 22),
    gridspec_kw={"width_ratios": [1, 2]},
    constrained_layout=True
)

for row, (name, operation) in enumerate(
    operations.items()
):

    start = perf_counter()

    processed = operation(original)

    elapsed_ms = (perf_counter() - start) * 1000

    print(f"{name}: {elapsed_ms:.3f} ms")

    # Display processed RGB image

    axes[row, 0].imshow(processed)

    axes[row, 0].set_title(name)

    axes[row, 0].axis("off")

    # Convert RGB to HSV

    hsv = cv2.cvtColor(
        processed, cv2.COLOR_RGB2HSV
    )

    intensity = hsv[:, :, 2]

    # Calculate intensity histogram

    histogram = compute_histogram(intensity)

    histogram = histogram / histogram.sum()

    axes[row, 1].plot(
        np.arange(256),
        histogram,
        color="black"
    )

    axes[row, 1].set_title(
        f"{name} - Intensity Histogram"
    )

    if row == len(operations) - 1:
     axes[row, 1].set_xlabel("Intensity")

    axes[row, 1].set_ylabel("Frequency")

    axes[row, 1].set_xlim(0, 255)


plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "preprocessing_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 5. RESOLUTION COMPARISON
# ==========================================

sizes = [128, 96, 64]

fig, axes = plt.subplots(
    1, 3,
    figsize=(12, 4)
)

for ax, size in zip(axes, sizes):

    resized = resize_image(image, size)

    ax.imshow(resized, interpolation="nearest")

    ax.set_title(f"{size} x {size}")

    ax.axis("off")


plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "resolution_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("Figures saved to:", OUTPUT_DIR)
