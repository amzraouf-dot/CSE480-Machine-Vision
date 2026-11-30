
import cv2
import numpy as np


def quantize_grayscale(image, levels=16):
    """Convert an RGB or grayscale uint8 image to discrete levels."""

    if not 2 <= levels <= 256:
        raise ValueError("Levels must be between 2 and 256.")

    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("Expected RGB or grayscale image.")

    if gray.dtype != np.uint8:
        raise ValueError("Expected uint8 image.")

    return (gray.astype(np.int32) * levels) // 256


def compute_glcm(image, distance=1, angle=0, levels=16):
    """Calculate a symmetric normalized GLCM from scratch."""

    if distance < 1 or not isinstance(distance, int):
        raise ValueError("Distance must be a positive integer.")

    gray = quantize_grayscale(image, levels)
    height, width = gray.shape

    # Angles are measured counterclockwise in image coordinates.
    dx = int(round(distance * np.cos(np.deg2rad(angle))))
    dy = -int(round(distance * np.sin(np.deg2rad(angle))))

    if dx == 0 and dy == 0:
        raise ValueError("Invalid offset.")

    y0 = max(0, -dy)
    y1 = min(height, height - dy)
    x0 = max(0, -dx)
    x1 = min(width, width - dx)

    if y0 >= y1 or x0 >= x1:
        raise ValueError("Distance exceeds image dimensions.")

    source = gray[y0:y1, x0:x1]
    neighbor = gray[y0+dy:y1+dy, x0+dx:x1+dx]

    matrix = np.zeros((levels, levels), dtype=np.float64)

    np.add.at(
        matrix,
        (source.ravel(), neighbor.ravel()),
        1
    )

    # Symmetric co-occurrence
    matrix = matrix + matrix.T

    # Convert counts to probabilities
    matrix /= matrix.sum()

    return matrix


def glcm_statistics(matrix):
    """Extract five GLCM statistics."""

    levels = matrix.shape[0]

    i, j = np.meshgrid(
        np.arange(levels),
        np.arange(levels),
        indexing="ij"
    )

    contrast = np.sum(matrix * (i - j) ** 2)

    homogeneity = np.sum(
        matrix / (1 + (i - j) ** 2)
    )

    energy = np.sqrt(np.sum(matrix ** 2))

    probabilities_i = matrix.sum(axis=1)
    probabilities_j = matrix.sum(axis=0)

    mu_i = np.sum(np.arange(levels) * probabilities_i)
    mu_j = np.sum(np.arange(levels) * probabilities_j)

    sigma_i = np.sqrt(
        np.sum((np.arange(levels) - mu_i) ** 2 * probabilities_i)
    )
    sigma_j = np.sqrt(
        np.sum((np.arange(levels) - mu_j) ** 2 * probabilities_j)
    )

    if sigma_i < 1e-10 or sigma_j < 1e-10:
        correlation = 1.0
    else:
        correlation = np.sum(
            (i - mu_i) * (j - mu_j) * matrix
        ) / (sigma_i * sigma_j)

    nonzero = matrix[matrix > 0]
    entropy = -np.sum(nonzero * np.log2(nonzero))

    return np.array([
        contrast,
        homogeneity,
        energy,
        correlation,
        entropy
    ], dtype=np.float32)


def extract_glcm_features(
    image,
    distances=(1, 2),
    angles=(0, 45, 90, 135),
    levels=16
):
    """Return one feature vector containing all GLCM statistics."""

    features = []

    for distance in distances:
        for angle in angles:
            matrix = compute_glcm(
                image,
                distance=distance,
                angle=angle,
                levels=levels
            )

            features.extend(glcm_statistics(matrix))

    return np.asarray(features, dtype=np.float32)


def get_glcm_feature_names(
    distances=(1, 2),
    angles=(0, 45, 90, 135)
):
    names = []
    statistics = [
        "contrast", "homogeneity", "energy",
        "correlation", "entropy"
    ]

    for distance in distances:
        for angle in angles:
            for statistic in statistics:
                names.append(
                    f"glcm_d{distance}_a{angle}_{statistic}"
                )

    return names
