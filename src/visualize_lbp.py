
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

from src.preprocessing import resize_image
from src.lbp import (
    uniform_lbp_map,
    extract_lbp_features,
    lbp_histogram
)


image = cv2.imread("data/sample_pet.jpg")

if image is None:
    raise FileNotFoundError("Sample image not found.")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = resize_image(image, 128)

start = perf_counter()

lbp_map = uniform_lbp_map(image)
features = extract_lbp_features(image)

elapsed_ms = (perf_counter() - start) * 1000

histogram = lbp_histogram(lbp_map)

output_dir = Path("results/figures/lbp")
output_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 4),
    constrained_layout=True
)

axes[0].imshow(image)
axes[0].set_title("Original RGB Image")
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
    histogram
)
axes[2].set_title("Global LBP Histogram")
axes[2].set_xlabel("LBP Code")
axes[2].set_ylabel("Relative Frequency")
axes[2].set_xticks(np.arange(10))

plt.savefig(
    output_dir / "lbp_visualization.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("LBP map shape:", lbp_map.shape)
print("LBP feature vector:", features.shape)
print(f"Preliminary execution time: {elapsed_ms:.3f} ms")
