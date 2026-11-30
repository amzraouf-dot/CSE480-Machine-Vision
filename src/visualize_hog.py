
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter
from matplotlib.collections import LineCollection

from src.preprocessing import resize_image
from src.hog import (
    compute_gradients,
    compute_cell_histograms,
    extract_hog_features,
    extract_pooled_hog_features
)


# ==========================================
# 1. LOAD IMAGE
# ==========================================

image = cv2.imread("data/sample_pet.jpg")

if image is None:
    raise FileNotFoundError("Sample image not found.")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = resize_image(image, 128)


# ==========================================
# 2. EXTRACT HOG FEATURES
# ==========================================

start = perf_counter()

hog_features = extract_hog_features(image)

hog_time = (perf_counter() - start) * 1000

start = perf_counter()

pooled_features = extract_pooled_hog_features(image)

pooled_time = (perf_counter() - start) * 1000

magnitude, orientation = compute_gradients(image)

cell_hist = compute_cell_histograms(image)

print("Full HOG shape:", hog_features.shape)
print("Pooled HOG shape:", pooled_features.shape)
print(f"Full HOG time: {hog_time:.3f} ms")
print(f"Pooled HOG time: {pooled_time:.3f} ms")


# ==========================================
# 3. BUILD HOG LINE VISUALISATION
# ==========================================

cell_size = 8
bins = 9

segments = []
strengths = []

max_strength = cell_hist.max() + 1e-8

for cy in range(cell_hist.shape[0]):
    for cx in range(cell_hist.shape[1]):

        center_x = cx * cell_size + cell_size / 2
        center_y = cy * cell_size + cell_size / 2

        for b in range(bins):

            angle = np.deg2rad((b + 0.5) * 180 / bins)

            strength = cell_hist[cy, cx, b] / max_strength

            length = 0.45 * cell_size * strength

            dx = length * np.cos(angle)
            dy = length * np.sin(angle)

            segments.append([
                (center_x - dx, center_y - dy),
                (center_x + dx, center_y + dy)
            ])

            strengths.append(strength)


# ==========================================
# 4. GENERATE FIGURE
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 5),
    constrained_layout=True
)

axes[0].imshow(image)
axes[0].set_title("Original RGB")
axes[0].axis("off")

axes[1].imshow(magnitude, cmap="gray")
axes[1].set_title("Gradient Magnitude")
axes[1].axis("off")

# Draw an explicit black background
axes[2].imshow(
    np.zeros(image.shape[:2]),
    cmap="gray",
    vmin=0,
    vmax=1
)

# Draw gradient orientation lines
lines = LineCollection(
    segments,
    colors="white",
    linewidths=1.2
)

lines.set_alpha(0.9)
axes[2].add_collection(lines)
axes[2].set_xlim(0, image.shape[1])
axes[2].set_ylim(image.shape[0], 0)
axes[2].set_aspect("equal")
axes[2].set_title("HOG Orientation Visualisation")
axes[2].axis("off")


# ==========================================
# 5. SAVE FIGURE
# ==========================================

output = Path("results/figures/hog")
output.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output / "hog_visualization.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
