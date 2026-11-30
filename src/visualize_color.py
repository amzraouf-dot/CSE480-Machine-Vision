
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path
from time import perf_counter

from src.visualization_utils import load_visualization_image
from src.color_features import (
    extract_color_features,
    normalized_histogram,
    get_color_feature_names
)


# ==========================================
# 1. LOAD TRAIN IMAGE
# ==========================================

image, label = load_visualization_image(
    index=0,
    size=96
)

hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

print("Dataset: Oxford-IIIT Pet")
print("Split: TRAIN")
print("Image resolution:", image.shape)
print("Class label:", label)


# ==========================================
# 2. EXTRACT COLOUR FEATURES
# ==========================================

start = perf_counter()

features = extract_color_features(image)

elapsed_ms = (perf_counter() - start) * 1000

names = get_color_feature_names()

assert len(features) == len(names) == 88

print("Colour feature shape:", features.shape)
print(f"Extraction time: {elapsed_ms:.3f} ms")


# ==========================================
# 3. SAVE FEATURE VALUES
# ==========================================

output_dir = Path("results/figures/color")
table_dir = Path("results/tables")

output_dir.mkdir(parents=True, exist_ok=True)
table_dir.mkdir(parents=True, exist_ok=True)

table = pd.DataFrame({
    "index": np.arange(len(features)),
    "feature": names,
    "value": features
})

table_path = table_dir / "sample_color_features.csv"

table.to_csv(table_path, index=False)

print(table.head(24).to_string(index=False))
print("Saved:", table_path)


# ==========================================
# 4. GENERATE COLOUR HISTOGRAM FIGURE
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(13, 8),
    constrained_layout=True
)

axes[0, 0].imshow(image)
axes[0, 0].set_title("TRAIN Image - 96x96")
axes[0, 0].axis("off")

positions = [
    (0, 1),
    (0, 2),
    (1, 0)
]

channel_info = [
    ("Red", "red"),
    ("Green", "green"),
    ("Blue", "blue")
]

for i, ((name, color), position) in enumerate(
    zip(channel_info, positions)
):

    histogram = normalized_histogram(
        image[:, :, i],
        bins=16,
        levels=256
    )

    ax = axes[position]

    ax.bar(
        np.arange(16),
        histogram,
        color=color
    )

    ax.set_title(f"{name} Histogram")
    ax.set_xlabel("Histogram Bin")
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
axes[1, 1].set_xlabel("Histogram Bin")
axes[1, 1].set_ylabel("Relative Frequency")
axes[1, 1].set_xlim(-0.5, 15.5)


# Feature summary
axes[1, 2].axis("off")

summary = (
    "Colour Feature Summary\n\n"
    "RGB Statistics: 12\n"
    "HSV Statistics: 12\n"
    "RGB Histograms: 48\n"
    "Hue Histogram: 16\n\n"
    f"Total Features: {len(features)}\n"
    f"Resolution: 96x96\n"
    f"Extraction Time: {elapsed_ms:.3f} ms"
)

axes[1, 2].text(
    0.05,
    0.95,
    summary,
    fontsize=12,
    va="top"
)

fig.suptitle(
    "Oxford-IIIT Pet - Colour Features",
    fontsize=15
)

output_path = output_dir / "color_histograms.png"

fig.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved:", output_path)
