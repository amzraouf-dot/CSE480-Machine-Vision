
import numpy as np

from src.glcm import (
    compute_glcm,
    glcm_statistics,
    extract_glcm_features,
    get_glcm_feature_names
)


def test_glcm_shape():
    image = np.zeros((10, 10), dtype=np.uint8)
    matrix = compute_glcm(image)

    assert matrix.shape == (16, 16)


def test_glcm_normalization():
    image = np.arange(100, dtype=np.uint8).reshape(10, 10)
    matrix = compute_glcm(image)

    assert np.isclose(matrix.sum(), 1)


def test_glcm_symmetry():
    image = np.arange(100, dtype=np.uint8).reshape(10, 10)
    matrix = compute_glcm(image)

    assert np.allclose(matrix, matrix.T)


def test_constant_image():
    image = np.full((16, 16), 100, dtype=np.uint8)

    matrix = compute_glcm(image)
    stats = glcm_statistics(matrix)

    assert np.isclose(stats[0], 0)  # Contrast
    assert np.isclose(stats[1], 1)  # Homogeneity
    assert np.isclose(stats[2], 1)  # Energy
    assert np.isclose(stats[3], 1)  # Correlation convention
    assert np.isclose(stats[4], 0)  # Entropy


def test_feature_length():
    image = np.zeros((128, 128, 3), dtype=np.uint8)

    features = extract_glcm_features(image)

    assert features.shape == (40,)


def test_feature_values():
    rng = np.random.default_rng(42)
    image = rng.integers(
        0, 256, (128, 128, 3), dtype=np.uint8
    )

    features = extract_glcm_features(image)

    assert np.all(np.isfinite(features))
    assert features.dtype == np.float32


def test_feature_names():
    names = get_glcm_feature_names()

    assert len(names) == 40
    assert len(set(names)) == 40
