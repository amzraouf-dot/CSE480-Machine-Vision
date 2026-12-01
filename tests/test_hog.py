
import numpy as np

from src.hog import (
    compute_gradients,
    compute_cell_histograms,
    normalize_block,
    extract_hog_features,
    extract_pooled_hog_features,
    get_hog_feature_names,
    get_pooled_hog_feature_names
)


def test_constant_gradient():
    image = np.full((16, 16), 100, dtype=np.uint8)

    magnitude, orientation = compute_gradients(image)

    assert np.allclose(magnitude, 0)
    assert magnitude.shape == image.shape
    assert orientation.shape == image.shape


def test_vertical_edge():
    image = np.zeros((16, 16), dtype=np.uint8)
    image[:, 8:] = 255

    magnitude, orientation = compute_gradients(image)

    assert magnitude[:, 7:9].max() > 0
    assert np.allclose(orientation[:, 7:9], 0)


def test_cell_histogram_shape():
    image = np.zeros((128, 128), dtype=np.uint8)

    cells = compute_cell_histograms(image)

    assert cells.shape == (16, 16, 9)


def test_orientation_vote():
    image = np.zeros((16, 16), dtype=np.uint8)

    image[:, 8:] = 255

    cells = compute_cell_histograms(image)

    # Horizontal gradients vote near unsigned 0 degrees
    # With bin-centred interpolation, bins 0 and 8 share votes
    assert cells[:, :, 0].sum() > 0
    assert np.isclose(
        cells[:, :, 0].sum(),
        cells[:, :, 8].sum()
    )


def test_block_normalization():
    block = np.array([1, 2, 3, 4], dtype=np.float32)

    result = normalize_block(block)

    assert np.isclose(np.linalg.norm(result), 1, atol=1e-4)
    assert np.all(np.isfinite(result))


def test_hog_feature_length():
    for size, expected in [
        (128, 8100),
        (96, 4356),
        (64, 1764)
    ]:
        image = np.zeros(
            (size, size, 3), dtype=np.uint8
        )

        result = extract_hog_features(image)

        assert result.shape == (expected,)


def test_pooled_hog_length():
    for size in [128, 96, 64]:
        image = np.zeros(
            (size, size, 3), dtype=np.uint8
        )

        result = extract_pooled_hog_features(image)

        assert result.shape == (144,)


def test_hog_finite_values():
    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256, (128, 128, 3),
        dtype=np.uint8
    )

    hog = extract_hog_features(image)
    pooled = extract_pooled_hog_features(image)

    assert hog.dtype == np.float32
    assert pooled.dtype == np.float32
    assert np.all(np.isfinite(hog))
    assert np.all(np.isfinite(pooled))


def test_constant_image():
    image = np.full(
        (128, 128, 3), 100, dtype=np.uint8
    )

    hog = extract_hog_features(image)
    pooled = extract_pooled_hog_features(image)

    assert np.allclose(hog, 0)
    assert np.allclose(pooled, 0)


def test_feature_names():
    hog_names = get_hog_feature_names()
    pooled_names = get_pooled_hog_feature_names()

    assert len(hog_names) == 8100
    assert len(pooled_names) == 144

    assert len(set(hog_names)) == 8100
    assert len(set(pooled_names)) == 144
