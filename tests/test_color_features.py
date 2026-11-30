
import numpy as np

from src.color_features import (
    channel_statistics,
    normalized_histogram,
    extract_color_features,
    get_color_feature_names
)


def test_channel_mean():

    channel = np.array([
        [10, 20],
        [30, 40]
    ], dtype=np.uint8)

    result = channel_statistics(channel)

    assert np.isclose(result[0], 25)


def test_channel_std():

    channel = np.array([
        [10, 20],
        [30, 40]
    ], dtype=np.uint8)

    result = channel_statistics(channel)

    assert np.isclose(result[1], np.sqrt(125))


def test_constant_channel():

    channel = np.full(
        (10, 10), 100, dtype=np.uint8
    )

    result = channel_statistics(channel)

    assert np.allclose(
        result, [100, 0, 0, 0]
    )


def test_symmetric_distribution():

    channel = np.array(
        [0, 2], dtype=np.uint8
    )

    result = channel_statistics(channel)

    assert np.isclose(result[2], 0)
    assert np.isclose(result[3], -2)


def test_histogram_bins():

    channel = np.array([
        [0, 0],
        [128, 255]
    ], dtype=np.uint8)

    histogram = normalized_histogram(
        channel, bins=16
    )

    assert np.isclose(histogram[0], 0.5)
    assert np.isclose(histogram[8], 0.25)
    assert np.isclose(histogram[15], 0.25)


def test_histogram_normalization():

    channel = np.arange(
        256, dtype=np.uint8
    )

    histogram = normalized_histogram(channel)

    assert np.isclose(histogram.sum(), 1)


def test_hue_histogram():

    channel = np.array(
        [0, 179], dtype=np.uint8
    )

    histogram = normalized_histogram(
        channel, bins=16, levels=180
    )

    assert np.isclose(histogram[0], 0.5)
    assert np.isclose(histogram[-1], 0.5)


def test_feature_length():

    image = np.zeros(
        (128, 128, 3),
        dtype=np.uint8
    )

    features = extract_color_features(image)

    assert features.shape == (88,)


def test_feature_values():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(128, 128, 3),
        dtype=np.uint8
    )

    features = extract_color_features(image)

    assert np.all(np.isfinite(features))
    assert features.dtype == np.float32


def test_resolution_independence():

    for size in [128, 96, 64]:

        image = np.zeros(
            (size, size, 3),
            dtype=np.uint8
        )

        features = extract_color_features(image)

        assert features.shape == (88,)


def test_feature_names():

    names = get_color_feature_names()

    assert len(names) == 88
    assert len(set(names)) == 88
