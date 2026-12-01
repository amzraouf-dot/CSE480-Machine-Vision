
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path

from src.visualization_utils import load_visualization_image
from src.glcm import (
    compute_glcm,
    extract_glcm_features,
    get_glcm_feature_names,
    glcm_statistics
)


# ==========================================
# 1. LOAD TRAIN IMAGE
# ==========================================

image, label = load_visualization_image(
    index=0,
    size=96
)

gray = cv2.cvtColor(
    image,
    cv2.COLOR_RGB2GRAY
)

print("Dataset: Oxford-IIIT Pet")
print("Split: TRAIN")
print("Image resolution:", image.shape)
print("Class label:", label)


# ==========================================
# 2. EXTRACT GLCM FEATURES
# ==========================================

features = extract_glcm_features(
    image,
    distances=(1, 2),
    angles=(0, 45, 90, 135),
    levels=16
)

names = get_glcm_feature_names()

assert len(features) == len(names) == 40

print("GLCM feature shape:", features.shape)


# ==========================================
# 3. SAVE FEATURE STATISTICS
# ==========================================

output_dir = Path("results/figures/glcm")
table_dir = Path("results/tables")

output_dir.mkdir(parents=True, exist_ok=True)
table_dir.mkdir(parents=True, exist_ok=True)

table = pd.DataFrame({
    "index": np.arange(40),
    "feature": names,
    "value": features
})

table_path = table_dir / "sample_glcm_features.csv"

table.to_csv(table_path, index=False)

print("Saved:", table_path)


# ==========================================
# 4. GENERATE GLCM FIGURE
# ==========================================

angles = [0, 45, 90, 135]

fig, axes = plt.subplots(
    2, 3,
    figsize=(12, 8),
    constrained_layout=True
)

axes[0, 0].imshow(image)
axes[0, 0].set_title("TRAIN Image - 96x96")
axes[0, 0].axis("off")

axes[0, 1].imshow(
    gray,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0, 1].set_title("Grayscale Image")
axes[0, 1].axis("off")

positions = [
    (0, 2),
    (1, 0),
    (1, 1),
    (1, 2)
]

for angle, position in zip(angles, positions):

    matrix = compute_glcm(
        image,
        distance=1,
        angle=angle,
        levels=16
    )

    ax = axes[position]

    ax.imshow(
        matrix,
        cmap="viridis",
        interpolation="nearest"
    )

    ax.set_title(
        f"GLCM: d=1, angle={angle} degrees"
    )

    ax.set_xlabel("Neighbour Grey Level")
    ax.set_ylabel("Centre Grey Level")

    # Print statistics for each displayed GLCM
    statistics = glcm_statistics(matrix)

    print(
        f"Angle {angle}: "
        f"contrast={statistics[0]:.4f}, "
        f"homogeneity={statistics[1]:.4f}, "
        f"energy={statistics[2]:.4f}, "
        f"correlation={statistics[3]:.4f}, "
        f"entropy={statistics[4]:.4f}"
    )

fig.suptitle(
    "Oxford-IIIT Pet - GLCM Texture Analysis",
    fontsize=14
)


# ==========================================
# 5. SAVE FIGURE
# ==========================================

output_path = (
    output_dir / "glcm_visualization.png"
)

fig.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved:", output_path)
