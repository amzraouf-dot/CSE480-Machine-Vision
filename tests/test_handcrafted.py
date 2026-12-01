
import numpy as np
import pytest

from src.handcrafted import (
    extract_handcrafted_sets,
    extract_handcrafted_features,
    get_handcrafted_feature_names
)


@pytest.mark.parametrize(
    "size,expected",
    [(128, 8542), (96, 4798), (64, 2206)]
)
def test_combined_feature_length(size, expected):

    image = np.full(
        (160, 180, 3), 100, dtype=np.uint8
    )

    features = extract_handcrafted_features(
        image, size=size
    )

    assert features.shape == (expected,)
    assert features.dtype == np.float32


def test_individual_feature_lengths():

    image = np.full(
        (128, 128, 3), 100, dtype=np.uint8
    )

    sets = extract_handcrafted_sets(image)

    expected = {
        "color": 88,
        "lbp": 170,
        "glcm": 40,
        "hog": 8100,
        "pooled_hog": 144
    }

    for name, count in expected.items():
        assert sets[name].shape == (count,)


def test_feature_names():

    names = get_handcrafted_feature_names(128)

    assert len(names) == 8542
    assert len(set(names)) == len(names)


def test_feature_values():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(128, 128, 3),
        dtype=np.uint8
    )

    features = extract_handcrafted_features(image)

    assert np.all(np.isfinite(features))


def test_repeatability():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(128, 128, 3),
        dtype=np.uint8
    )

    a = extract_handcrafted_features(image)
    b = extract_handcrafted_features(image)

    assert np.array_equal(a, b)
