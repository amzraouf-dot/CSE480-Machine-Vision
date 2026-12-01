
import numpy as np

from src.lbp import (
    uniform_lbp_map,
    lbp_histogram,
    extract_lbp_features,
    get_lbp_feature_names
)


def test_constant_image():
    image = np.full((10, 10), 100, dtype=np.uint8)
    lbp = uniform_lbp_map(image)

    # All 8 neighbours equal the centre
    assert np.all(lbp == 8)


def test_bright_center():
    image = np.zeros((3, 3), dtype=np.uint8)
    image[1, 1] = 255

    lbp = uniform_lbp_map(image)

    assert lbp.shape == (1, 1)
    assert lbp[0, 0] == 0


def test_histogram_normalization():
    lbp = np.array([
        [0, 1, 2],
        [3, 8, 9]
    ], dtype=np.uint8)

    hist = lbp_histogram(lbp)

    assert hist.shape == (10,)
    assert np.isclose(hist.sum(), 1)


def test_feature_length():
    image = np.full(
        (128, 128, 3), 100, dtype=np.uint8
    )

    features = extract_lbp_features(image)

    assert features.shape == (170,)


def test_feature_values():
    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256, (128, 128, 3),
        dtype=np.uint8
    )

    features = extract_lbp_features(image)

    assert np.all(np.isfinite(features))
    assert features.dtype == np.float32


def test_all_histograms_normalized():
    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256, (128, 128),
        dtype=np.uint8
    )

    features = extract_lbp_features(image)

    # 17 histograms of 10 bins each
    histograms = features.reshape(17, 10)

    assert np.allclose(
        histograms.sum(axis=1), 1
    )


def test_resolution_independence():
    for size in [128, 96, 64]:

        image = np.full(
            (size, size, 3), 100,
            dtype=np.uint8
        )

        features = extract_lbp_features(image)

        assert features.shape == (170,)


def test_feature_names():
    names = get_lbp_feature_names()

    assert len(names) == 170
    assert len(set(names)) == 170
