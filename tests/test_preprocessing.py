
import numpy as np
import pytest

from src.preprocessing import (
    mean_filter,
    gaussian_filter,
    median_filter,
    compute_histogram,
    histogram_equalization,
    contrast_stretching,
    intensity_normalization,
    resize_image
)


def test_mean_filter():

    image = np.array([
        [100, 102, 98],
        [101, 255, 103],
        [99, 100, 97]
    ], dtype=np.uint8)

    result = mean_filter(image)

    assert result[1, 1] == 117


def test_gaussian_filter():

    image = np.zeros((9, 9), dtype=np.uint8)

    image[4, 4] = 255

    result = gaussian_filter(image)

    assert 0 < result[4, 4] < 255
    assert result[4, 4] > result[4, 5]
    assert result[4, 5] > result[4, 6]
    assert result[4, 3] == result[4, 5]


def test_median_filter():

    image = np.full((5, 5), 100, dtype=np.uint8)

    image[2, 2] = 255

    result = median_filter(image)

    assert result[2, 2] == 100


def test_histogram():

    image = np.array([
        [0, 0],
        [128, 255]
    ], dtype=np.uint8)

    histogram = compute_histogram(image)

    assert histogram[0] == 2
    assert histogram[128] == 1
    assert histogram[255] == 1
    assert histogram.sum() == 4


def test_histogram_equalization():

    image = np.array([
        [50, 50],
        [100, 150]
    ], dtype=np.uint8)

    result = histogram_equalization(image)

    expected = np.array([
        [0, 0],
        [128, 255]
    ], dtype=np.uint8)

    assert np.array_equal(result, expected)


def test_contrast_stretching():

    image = np.array([
        [50, 100],
        [150, 200]
    ], dtype=np.uint8)

    result = contrast_stretching(image)

    assert result.min() == 0
    assert result.max() == 255


def test_intensity_normalization():

    image = np.array([
        [50, 100],
        [150, 200]
    ], dtype=np.uint8)

    result = intensity_normalization(image)

    assert abs(float(result.mean()) - 127.5) <= 1
    assert result.dtype == np.uint8


@pytest.mark.parametrize("size", [128, 96, 64])
def test_resize(size):

    image = np.zeros((200, 300, 3), dtype=np.uint8)

    result = resize_image(image, size)

    assert result.shape == (size, size, 3)


@pytest.mark.parametrize("operation", [
    mean_filter,
    gaussian_filter,
    median_filter,
    histogram_equalization,
    contrast_stretching,
    intensity_normalization
])
def test_rgb_compatibility(operation):

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(32, 32, 3),
        dtype=np.uint8
    )

    result = operation(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("operation", [
    mean_filter,
    gaussian_filter,
    median_filter,
    histogram_equalization,
    contrast_stretching,
    intensity_normalization
])
def test_constant_image(operation):

    image = np.full((10, 10), 100, dtype=np.uint8)

    result = operation(image)

    assert np.array_equal(result, image)
