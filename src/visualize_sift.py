
from pathlib import Path

import cv2
import numpy as np

from src.dataset import load_dataset


def main():
    # Use the first image from the official TRAIN split.
    dataset = load_dataset("train")
    image, _ = dataset[0]

    # Our dataset returns a PIL image by default.
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Detect and visualize SIFT keypoints.
    sift = cv2.SIFT_create(nfeatures=200)
    keypoints = sift.detect(gray, None)

    visual = cv2.drawKeypoints(
        rgb,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )

    # OpenCV saves images in BGR order.
    visual_bgr = cv2.cvtColor(visual, cv2.COLOR_RGB2BGR)

    output = Path("results/sift_keypoints.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output), visual_bgr):
        raise RuntimeError(f"Failed to save {output}")

    print(f"Detected {len(keypoints)} SIFT keypoints")
    print(f"Saved visualization: {output.resolve()}")


if __name__ == "__main__":
    main()
