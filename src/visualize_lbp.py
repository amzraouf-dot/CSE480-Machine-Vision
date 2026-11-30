
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

from src.visualization_utils import load_visualization_image
from src.lbp import (
    uniform_lbp_map,
    extract_lbp_features,
    lbp_histogram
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
# 2. COMPUTE LBP
# ==========================================

start = perf_counter()

lbp_map = uniform_lbp_map(
    image,
    radius=1,
    neighbors=8
)

features = extract_lbp_features(
    image,
    radius=1,
    neighbors=8,
    grid=(4, 4)
)

elapsed_ms = (perf_counter() - start) * 1000

histogram = lbp_histogram(
    lbp_map,
    neighbors=8
)

assert features.shape == (170,)

print("LBP map shape:", lbp_map.shape)
print("LBP feature shape:", features.shape)
print(f"Execution time: {elapsed_ms:.3f} ms")


# ==========================================
# 3. OUTPUT DIRECTORY
# ==========================================

output_dir = Path("results/figures/lbp")
output_dir.mkdir(parents=True, exist_ok=True)


# ==========================================
# 4. GENERATE VISUALISATION
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 4.5),
    constrained_layout=True
)

axes[0].imshow(image)
axes[0].set_title("TRAIN Image - 96x96")
axes[0].axis("off")

axes[1].imshow(
    lbp_map,
    cmap="gray",
    vmin=0,
    vmax=9,
    interpolation="nearest"
)

axes[1].set_title("Uniform LBP Map")
axes[1].axis("off")

axes[2].bar(
    np.arange(10),
    histogram,
    color="steelblue"
)

axes[2].set_title("Global LBP Histogram")
axes[2].set_xlabel("LBP Pattern Bin")
axes[2].set_ylabel("Relative Frequency")
axes[2].set_xticks(np.arange(10))
axes[2].set_xlim(-0.5, 9.5)

fig.suptitle(
    "Oxford-IIIT Pet - Local Binary Patterns",
    fontsize=14
)


# ==========================================
# 5. SAVE FIGURE
# ==========================================

output_path = (
    output_dir / "lbp_visualization.png"
)

fig.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved:", output_path)
