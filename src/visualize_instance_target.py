
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from torchvision.datasets import OxfordIIITPet

# 1. Load the official dataset with segmentation annotations
dataset = OxfordIIITPet(
    root="data",
    split="trainval",
    target_types="segmentation",
    download=False
)

# 2. Use the original Milestone 1 TRAIN indices
train_indices = np.load("splits/train_indices.npy")

# 3. Load the first training image and trimap
image, trimap = dataset[int(train_indices[0])]

image = np.array(image)
trimap = np.array(trimap)

# 4. Convert the trimap to a binary instance mask
binary_mask = (trimap == 1).astype(np.uint8)

# 5. Find the foreground pixel coordinates
ys, xs = np.where(binary_mask == 1)

if len(xs) == 0:
    raise ValueError("The mask contains no foreground pixels.")

# 6. Calculate the bounding box
xmin = int(xs.min())
ymin = int(ys.min())
xmax = int(xs.max()) + 1
ymax = int(ys.max()) + 1

width = xmax - xmin
height = ymax - ymin

# 7. Print information about the target
print("Image shape:", image.shape)
print("Trimap shape:", trimap.shape)
print("Trimap values:", np.unique(trimap))
print("Binary mask values:", np.unique(binary_mask))
print("Foreground pixels:", binary_mask.sum())
print("Bounding box:", [xmin, ymin, xmax, ymax])
print("Box width:", width)
print("Box height:", height)

# 8. Visualize all four stages
fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(image)
axes[0].set_title("Original RGB Image")

axes[1].imshow(trimap, cmap="viridis", vmin=1, vmax=3)
axes[1].set_title("Ground Truth Trimap")

axes[2].imshow(binary_mask, cmap="gray", vmin=0, vmax=1)
axes[2].set_title("Binary Instance Mask")

axes[3].imshow(image)

rectangle = patches.Rectangle(
    (xmin, ymin),
    width,
    height,
    linewidth=2,
    edgecolor="lime",
    facecolor="none"
)

axes[3].add_patch(rectangle)
axes[3].set_title("Ground Truth Bounding Box")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
