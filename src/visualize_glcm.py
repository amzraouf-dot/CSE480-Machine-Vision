
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from src.preprocessing import resize_image
from src.glcm import compute_glcm, extract_glcm_features


image = cv2.imread("data/sample_pet.jpg")

if image is None:
    raise FileNotFoundError("Sample image not found.")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = resize_image(image, 128)

gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

angles = [0, 45, 90, 135]

fig, axes = plt.subplots(
    2, 3, figsize=(12, 8), constrained_layout=True
)

axes[0, 0].imshow(image)
axes[0, 0].set_title("Original RGB")
axes[0, 0].axis("off")

axes[0, 1].imshow(gray, cmap="gray")
axes[0, 1].set_title("Grayscale")
axes[0, 1].axis("off")

positions = [(0, 2), (1, 0), (1, 1), (1, 2)]

for angle, pos in zip(angles, positions):
    matrix = compute_glcm(image, distance=1, angle=angle)

    axes[pos].imshow(matrix, cmap="viridis")
    axes[pos].set_title(f"GLCM: d=1, angle={angle}°")
    axes[pos].set_xlabel("Neighbour intensity level")
    axes[pos].set_ylabel("Centre intensity level")

output = Path("results/figures/glcm")
output.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output / "glcm_visualization.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

features = extract_glcm_features(image)

print("GLCM feature vector:", features.shape)
print("Feature values:", features)
