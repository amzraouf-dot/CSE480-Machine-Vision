
import cv2
import numpy as np


# ==========================================
# 1. CONVERT IMAGE TO GRAYSCALE
# ==========================================

def to_grayscale(image):
    if image.ndim == 2:
        return image.astype(np.float32)

    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(
            image, cv2.COLOR_RGB2GRAY
        )
        return gray.astype(np.float32)

    raise ValueError("Expected grayscale or RGB image.")


# ==========================================
# 2. COMPUTE UNIFORM LBP MAP
# ==========================================

def uniform_lbp_map(image, radius=1, neighbors=8):

    if radius <= 0:
        raise ValueError("Radius must be positive.")

    if neighbors < 2:
        raise ValueError("At least 2 neighbors required.")

    gray = to_grayscale(image)

    height, width = gray.shape
    margin = int(np.ceil(radius))

    if height <= 2 * margin or width <= 2 * margin:
        raise ValueError("Image too small for LBP radius.")

    # Valid centre pixels: avoid crossing image borders
    yy, xx = np.mgrid[
        margin:height-margin,
        margin:width-margin
    ]

    center = gray[yy, xx]

    binary_patterns = []

    for p in range(neighbors):

        angle = 2 * np.pi * p / neighbors

        # Circular sampling
        sample_x = xx + radius * np.cos(angle)
        sample_y = yy - radius * np.sin(angle)

        # Coordinates for bilinear interpolation
        x0 = np.floor(sample_x).astype(int)
        y0 = np.floor(sample_y).astype(int)

        x1 = np.minimum(x0 + 1, width - 1)
        y1 = np.minimum(y0 + 1, height - 1)

        dx = sample_x - x0
        dy = sample_y - y0

        # Bilinear interpolation
        sampled = (
            (1-dx) * (1-dy) * gray[y0, x0]
            + dx * (1-dy) * gray[y0, x1]
            + (1-dx) * dy * gray[y1, x0]
            + dx * dy * gray[y1, x1]
        )

        bit = (sampled >= center).astype(np.uint8)

        binary_patterns.append(bit)

    bits = np.stack(binary_patterns, axis=0)

    # Number of circular 0-to-1 or 1-to-0 changes
    transitions = np.sum(
        bits != np.roll(bits, shift=1, axis=0),
        axis=0
    )

    ones = np.sum(bits, axis=0)

    # Uniform: number of ones (0 to P)
    # Non-uniform: special bin P+1
    lbp = np.where(
        transitions <= 2,
        ones,
        neighbors + 1
    )

    return lbp.astype(np.uint8)


# ==========================================
# 3. NORMALIZED LBP HISTOGRAM
# ==========================================

def lbp_histogram(lbp_map, neighbors=8):

    histogram = np.bincount(
        lbp_map.ravel(),
        minlength=neighbors + 2
    ).astype(np.float32)

    total = histogram.sum()

    if total > 0:
        histogram /= total

    return histogram


# ==========================================
# 4. COMPLETE LBP DESCRIPTOR
# ==========================================

def extract_lbp_features(
    image,
    radius=1,
    neighbors=8,
    grid=(4, 4)
):

    rows, cols = grid

    if rows < 1 or cols < 1:
        raise ValueError("Grid dimensions must be positive.")

    lbp_map = uniform_lbp_map(
        image,
        radius=radius,
        neighbors=neighbors
    )

    # Full-image histogram
    features = [
        lbp_histogram(lbp_map, neighbors)
    ]

    # Split LBP map into spatial cells
    row_cells = np.array_split(
        lbp_map, rows, axis=0
    )

    for row_cell in row_cells:

        column_cells = np.array_split(
            row_cell, cols, axis=1
        )

        for cell in column_cells:

            histogram = lbp_histogram(
                cell, neighbors
            )

            features.append(histogram)

    return np.concatenate(features).astype(np.float32)


# ==========================================
# 5. FEATURE NAMES
# ==========================================

def get_lbp_feature_names(
    neighbors=8,
    grid=(4, 4)
):

    rows, cols = grid

    names = []

    for bin_id in range(neighbors + 2):
        names.append(f"lbp_global_bin_{bin_id}")

    for row in range(rows):
        for col in range(cols):
            for bin_id in range(neighbors + 2):

                names.append(
                    f"lbp_cell_{row}_{col}_bin_{bin_id}"
                )

    return names
