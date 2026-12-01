
import numpy as np
import cv2


# ==========================================
# 1. SHARED FILTERING FUNCTION
# ==========================================

def _apply_kernel(image, kernel):

    image_float = image.astype(np.float32)

    kernel_size = kernel.shape[0]
    pad = kernel_size // 2

    height, width = image.shape[:2]

    if image.ndim == 2:
        padding = ((pad, pad), (pad, pad))
    else:
        padding = ((pad, pad), (pad, pad), (0, 0))

    padded = np.pad(
        image_float,
        padding,
        mode="reflect"
    )

    output = np.zeros_like(image_float)

    for i in range(kernel_size):
        for j in range(kernel_size):

            output += kernel[i, j] * padded[
                i:i + height,
                j:j + width
            ]

    return np.clip(
        np.rint(output), 0, 255
    ).astype(np.uint8)


def _validate_kernel_size(kernel_size):

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(
            "Kernel size must be a positive odd number."
        )


# ==========================================
# 2. MEAN FILTER
# ==========================================

def mean_filter(image, kernel_size=3):

    _validate_kernel_size(kernel_size)

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.float32
    )

    kernel /= kernel_size ** 2

    return _apply_kernel(image, kernel)


# ==========================================
# 3. GAUSSIAN FILTER
# ==========================================

def gaussian_filter(image, kernel_size=3, sigma=1.0):

    _validate_kernel_size(kernel_size)

    if sigma <= 0:
        raise ValueError("Sigma must be positive.")

    radius = kernel_size // 2

    coordinates = np.arange(-radius, radius + 1)

    x, y = np.meshgrid(coordinates, coordinates)

    kernel = np.exp(
        -(x**2 + y**2) / (2 * sigma**2)
    )

    kernel /= np.sum(kernel)

    return _apply_kernel(image, kernel)


# ==========================================
# 4. MEDIAN FILTER
# ==========================================

def median_filter(image, kernel_size=3):

    _validate_kernel_size(kernel_size)

    pad = kernel_size // 2

    height, width = image.shape[:2]

    if image.ndim == 2:
        padding = ((pad, pad), (pad, pad))
    else:
        padding = ((pad, pad), (pad, pad), (0, 0))

    padded = np.pad(
        image,
        padding,
        mode="reflect"
    )

    neighbours = []

    for i in range(kernel_size):
        for j in range(kernel_size):

            neighbours.append(
                padded[
                    i:i + height,
                    j:j + width
                ]
            )

    neighbours = np.stack(neighbours, axis=0)

    output = np.median(neighbours, axis=0)

    return output.astype(np.uint8)


# ==========================================
# 5. HISTOGRAM FROM SCRATCH
# ==========================================

def compute_histogram(image):

    histogram = np.zeros(256, dtype=np.int64)

    # Count every intensity value.
    np.add.at(histogram, image.ravel(), 1)

    return histogram


# ==========================================
# 6. BRIGHTNESS CHANNEL HELPERS
# ==========================================

def _get_intensity(image):

    if image.ndim == 2:
        return image, None

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    return hsv[:, :, 2].copy(), hsv


def _restore_image(intensity, hsv):

    if hsv is None:
        return intensity

    hsv[:, :, 2] = intensity

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


# ==========================================
# 7. HISTOGRAM EQUALISATION
# ==========================================

def histogram_equalization(image):

    intensity, hsv = _get_intensity(image)

    histogram = compute_histogram(intensity)

    cdf = np.cumsum(histogram)

    nonzero = cdf[cdf > 0]

    cdf_min = nonzero[0]

    total_pixels = intensity.size

    if total_pixels == cdf_min:
        return image.copy()

    mapping = (
        (cdf - cdf_min)
        / (total_pixels - cdf_min)
    ) * 255

    mapping = np.clip(
        np.rint(mapping), 0, 255
    ).astype(np.uint8)

    equalized = mapping[intensity]

    return _restore_image(equalized, hsv)


# ==========================================
# 8. CONTRAST STRETCHING
# ==========================================

def contrast_stretching(image):

    intensity, hsv = _get_intensity(image)

    intensity = intensity.astype(np.float32)

    minimum = np.min(intensity)
    maximum = np.max(intensity)

    if maximum == minimum:
        return image.copy()

    stretched = (
        (intensity - minimum)
        / (maximum - minimum)
    ) * 255

    stretched = np.clip(
        np.rint(stretched), 0, 255
    ).astype(np.uint8)

    return _restore_image(stretched, hsv)


# ==========================================
# 9. INTENSITY NORMALISATION
# ==========================================

def intensity_normalization(image, clip_sigma=3.0):

    if clip_sigma <= 0:
        raise ValueError("clip_sigma must be positive.")

    intensity, hsv = _get_intensity(image)

    intensity = intensity.astype(np.float32)

    mean = np.mean(intensity)
    std = np.std(intensity)

    if std < 1e-8:
        return image.copy()

    normalized = (intensity - mean) / std

    normalized = np.clip(
        normalized,
        -clip_sigma,
        clip_sigma
    )

    normalized = (
        (normalized + clip_sigma)
        / (2 * clip_sigma)
    ) * 255

    normalized = np.clip(
        np.rint(normalized), 0, 255
    ).astype(np.uint8)

    return _restore_image(normalized, hsv)


# ==========================================
# 10. IMAGE RESIZING
# ==========================================

def resize_image(image, size=128):

    if size <= 0:
        raise ValueError("Image size must be positive.")

    height, width = image.shape[:2]

    if size <= min(height, width):
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR

    return cv2.resize(
        image,
        (size, size),
        interpolation=interpolation
    )
