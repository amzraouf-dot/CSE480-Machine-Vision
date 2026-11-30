
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path
from time import perf_counter

from src.preprocessing import resize_image

from src.color_features import (
    extract_color_features,
    normalized_histogram,
    get_color_feature_names
)


# Load image
image = cv2.imread("data/sample_pet.jpg")

if image is None:
    raise FileNotFoundError("Sample image not found.")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

image = resize_image(image, 128)

hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)


# Extract features and measure time
start = perf_counter()

features = extract_color_features(image)

elapsed = (perf_counter() - start) * 1000

names = get_color_feature_names()

print("Feature vector shape:", features.shape)

print("Extraction time:", elapsed, "ms")


# Output directories
output_dir = Path("results/figures/color")

output_dir.mkdir(parents=True, exist_ok=True)

table_dir = Path("results/tables")

table_dir.mkdir(parents=True, exist_ok=True)


# Save feature values
table = pd.DataFrame({
    "index": np.arange(len(features)),
    "feature": names,
    "value": features
})

table.to_csv(
    table_dir / "sample_color_features.csv",
    index=False
)

print(table.head(24).to_string(index=False))


# Generate colour histogram figure
fig, axes = plt.subplots(
    2, 3,
    figsize=(13, 8),
    constrained_layout=True
)

axes[0, 0].imshow(image)

axes[0, 0].set_title("Original RGB Image")

axes[0, 0].axis("off")

positions = [
    (0, 1),
    (0, 2),
    (1, 0)
]

for i, (name, color) in enumerate(
    zip(
        ["Red", "Green", "Blue"],
        ["red", "green", "blue"]
    )
):

    histogram = normalized_histogram(
        image[:, :, i]
    )

    ax = axes[positions[i]]

    ax.bar(
        np.arange(16),
        histogram,
        color=color
    )

    ax.set_title(f"{name} Histogram")

    ax.set_xlabel("Bin")

    ax.set_ylabel("Relative Frequency")

    ax.set_xlim(-0.5, 15.5)


# Hue histogram
hue_histogram = normalized_histogram(
    hsv[:, :, 0],
    bins=16,
    levels=180
)

hue_colors = plt.cm.hsv(
    (np.arange(16) + 0.5) / 16
)

axes[1, 1].bar(
    np.arange(16),
    hue_histogram,
    color=hue_colors
)

axes[1, 1].set_title("Hue Histogram")

axes[1, 1].set_xlabel("Bin")

axes[1, 1].set_ylabel("Relative Frequency")

axes[1, 1].set_xlim(-0.5, 15.5)


# Display extraction summary
axes[1, 2].axis("off")

axes[1, 2].text(
    0.05, 0.85,
    "Colour Feature Summary\n\n"
    "RGB Statistics: 12\n"
    "HSV Statistics: 12\n"
    "RGB Histograms: 48\n"
    "Hue Histogram: 16\n\n"
    f"Total Features: {len(features)}\n"
    f"Extraction Time: {elapsed:.3f} ms",
    fontsize=12,
    va="top"
)

plt.savefig(
    output_dir / "color_histograms.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
