
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter
from matplotlib.collections import LineCollection

from src.visualization_utils import load_visualization_image
from src.hog import (
    compute_gradients,
    compute_cell_histograms,
    extract_hog_features,
    extract_pooled_hog_features
)


# ==========================================
# 1. LOAD TRAIN IMAGE
# ==========================================

image, label = load_visualization_image(
    index=0,
    size=96
)

print("Dataset: Oxford-IIIT Pet")
print("Split: TRAIN")
print("Image resolution:", image.shape)
print("Class label:", label)


# ==========================================
# 2. EXTRACT HOG FEATURES
# ==========================================

start = perf_counter()

hog_features = extract_hog_features(
    image,
    cell_size=8,
    block_size=2,
    bins=9
)

hog_time = (perf_counter() - start) * 1000

start = perf_counter()

pooled_features = extract_pooled_hog_features(
    image,
    cell_size=8,
    bins=9,
    pool_grid=(4, 4)
)

pooled_time = (perf_counter() - start) * 1000

magnitude, orientation = compute_gradients(image)

cell_hist = compute_cell_histograms(
    image,
    cell_size=8,
    bins=9
)

assert hog_features.shape == (4356,)
assert pooled_features.shape == (144,)

print("Full HOG shape:", hog_features.shape)
print("Pooled HOG shape:", pooled_features.shape)
print(f"Full HOG time: {hog_time:.3f} ms")
print(f"Pooled HOG time: {pooled_time:.3f} ms")


# ==========================================
# 3. BUILD HOG ORIENTATION LINES
# ==========================================

cell_size = 8
bins = 9

segments = []
strengths = []

max_strength = float(cell_hist.max()) + 1e-8

for cy in range(cell_hist.shape[0]):
    for cx in range(cell_hist.shape[1]):

        center_x = cx * cell_size + cell_size / 2
        center_y = cy * cell_size + cell_size / 2

        for b in range(bins):

            angle = np.deg2rad(
                (b + 0.5) * 180 / bins
            )

            strength = (
                cell_hist[cy, cx, b] / max_strength
            )

            length = (
                0.45 * cell_size * strength
            )

            dx = length * np.cos(angle)
            dy = length * np.sin(angle)

            segments.append([
                (center_x - dx, center_y - dy),
                (center_x + dx, center_y + dy)
            ])

            strengths.append(strength)


# ==========================================
# 4. GENERATE HOG FIGURE
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 5),
    constrained_layout=True
)

axes[0].imshow(image)
axes[0].set_title("TRAIN Image - 96x96")
axes[0].axis("off")

axes[1].imshow(
    magnitude,
    cmap="gray"
)

axes[1].set_title("Gradient Magnitude")
axes[1].axis("off")

axes[2].imshow(
    np.zeros(image.shape[:2]),
    cmap="gray",
    vmin=0,
    vmax=1
)

lines = LineCollection(
    segments,
    colors="white",
    linewidths=1.1
)

lines.set_alpha(0.9)

axes[2].add_collection(lines)

axes[2].set_xlim(0, image.shape[1])
axes[2].set_ylim(image.shape[0], 0)
axes[2].set_aspect("equal")
axes[2].set_title("HOG Orientation Visualisation")
axes[2].axis("off")

fig.suptitle(
    "Oxford-IIIT Pet - HOG Features",
    fontsize=14
)


# ==========================================
# 5. SAVE FIGURE
# ==========================================

output_dir = Path("results/figures/hog")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = (
    output_dir / "hog_visualization.png"
)

fig.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved:", output_path)
