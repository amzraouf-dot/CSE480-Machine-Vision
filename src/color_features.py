
import numpy as np
import cv2


# ==========================================
# 1. STATISTICAL FEATURES
# ==========================================

def channel_statistics(channel):

    values = channel.astype(np.float64).ravel()

    mean = np.mean(values)

    std = np.std(values)

    # Avoid division by zero for constant images.
    if std < 1e-8:

        skewness = 0.0
        kurtosis = 0.0

    else:

        standardized = (values - mean) / std

        skewness = np.mean(standardized ** 3)

        kurtosis = np.mean(standardized ** 4) - 3

    return np.array([
        mean,
        std,
        skewness,
        kurtosis
    ], dtype=np.float32)


# ==========================================
# 2. NORMALIZED HISTOGRAM
# ==========================================

def normalized_histogram(channel, bins=16, levels=256):

    if bins <= 0:
        raise ValueError("Number of bins must be positive.")

    values = channel.astype(np.int32).ravel()

    indices = (values * bins) // levels

    indices = np.clip(indices, 0, bins - 1)

    histogram = np.zeros(bins, dtype=np.float64)

    np.add.at(histogram, indices, 1)

    total = histogram.sum()

    if total > 0:

        histogram /= total

    return histogram.astype(np.float32)


# ==========================================
# 3. COMPLETE COLOUR FEATURE EXTRACTOR
# ==========================================

def extract_color_features(image, bins=16):

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 pixel values.")

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    features = []

    # RGB statistics
    for channel in range(3):

        features.extend(
            channel_statistics(image[:, :, channel])
        )

    # HSV statistics
    for channel in range(3):

        features.extend(
            channel_statistics(hsv[:, :, channel])
        )

    # RGB histograms
    for channel in range(3):

        features.extend(
            normalized_histogram(
                image[:, :, channel],
                bins=bins,
                levels=256
            )
        )

    # Hue histogram
    features.extend(
        normalized_histogram(
            hsv[:, :, 0],
            bins=bins,
            levels=180
        )
    )

    return np.array(features, dtype=np.float32)


# ==========================================
# 4. FEATURE NAMES
# ==========================================

def get_color_feature_names(bins=16):

    names = []

    statistics = [
        "mean",
        "std",
        "skewness",
        "kurtosis"
    ]

    channels = [
        "R", "G", "B",
        "H", "S", "V"
    ]

    for channel in channels:

        for statistic in statistics:

            names.append(
                f"color_{channel}_{statistic}"
            )

    for channel in ["R", "G", "B", "H"]:

        for i in range(bins):

            names.append(
                f"color_{channel}_hist_bin_{i}"
            )

    return names
