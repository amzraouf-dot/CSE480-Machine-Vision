
import numpy as np
import pytest

from src.preprocessing import resize_image

from src.color_features import (
    extract_color_features
)

from src.lbp import (
    extract_lbp_features
)

from src.glcm import (
    extract_glcm_features
)

from src.hog import (
    extract_hog_features,
    extract_pooled_hog_features
)

from src.handcrafted import (
    extract_handcrafted_sets,
    extract_handcrafted_features,
    extract_handcrafted_families,
    extract_color_family,
    extract_texture_family,
    extract_gradient_family,
    get_handcrafted_feature_names
)


# ==========================================
# 1. ORIGINAL HANDCRAFTED TESTS
# ==========================================

@pytest.mark.parametrize(
    "size,expected",
    [(128, 8542), (96, 4798), (64, 2206)]
)
def test_combined_feature_length(size, expected):

    image = np.full(
        (160, 180, 3),
        100,
        dtype=np.uint8
    )

    features = extract_handcrafted_features(
        image,
        size=size
    )

    assert features.shape == (expected,)
    assert features.dtype == np.float32


def test_individual_feature_lengths():

    image = np.full(
        (128, 128, 3),
        100,
        dtype=np.uint8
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

    features = extract_handcrafted_features(
        image
    )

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


# ==========================================
# 2. FAMILY A - COLOUR TESTS
# ==========================================

def test_color_family_length():

    image = np.full(
        (96, 96, 3),
        100,
        dtype=np.uint8
    )

    features = extract_color_family(image)

    assert features.shape == (88,)
    assert np.all(np.isfinite(features))


# ==========================================
# 3. FAMILY B - TEXTURE TESTS
# ==========================================

def test_texture_family_length():

    image = np.full(
        (96, 96, 3),
        100,
        dtype=np.uint8
    )

    features = extract_texture_family(image)

    assert features.shape == (210,)
    assert np.all(np.isfinite(features))


# ==========================================
# 4. FAMILY C - GRADIENT TESTS
# ==========================================

@pytest.mark.parametrize(
    "size,expected",
    [
        (64, 1908),
        (96, 4500),
        (128, 8244)
    ]
)
def test_gradient_family_length(size, expected):

    image = np.full(
        (size, size, 3),
        100,
        dtype=np.uint8
    )

    features = extract_gradient_family(image)

    assert features.shape == (expected,)
    assert np.all(np.isfinite(features))


# ==========================================
# 5. VERIFY ORIGINAL DESCRIPTOR VALUES
# ==========================================

def test_family_component_equality():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(96, 96, 3),
        dtype=np.uint8
    )

    expected_color = extract_color_features(
        image
    )

    expected_texture = np.concatenate([
        extract_lbp_features(image),
        extract_glcm_features(image)
    ])

    expected_gradient = np.concatenate([
        extract_hog_features(image),
        extract_pooled_hog_features(image)
    ])

    assert np.array_equal(
        extract_color_family(image),
        expected_color
    )

    assert np.array_equal(
        extract_texture_family(image),
        expected_texture
    )

    assert np.array_equal(
        extract_gradient_family(image),
        expected_gradient
    )


# ==========================================
# 6. VERIFY ALL THREE FAMILIES
# ==========================================

@pytest.mark.parametrize(
    "size,gradient_count,total_count",
    [
        (64, 1908, 2206),
        (96, 4500, 4798),
        (128, 8244, 8542)
    ]
)
def test_all_family_dimensions(
    size,
    gradient_count,
    total_count
):

    image = np.full(
        (160, 180, 3),
        100,
        dtype=np.uint8
    )

    families = extract_handcrafted_families(
        image,
        size=size
    )

    assert list(families.keys()) == [
        "color",
        "texture",
        "gradient"
    ]

    assert families["color"].shape == (88,)

    assert families["texture"].shape == (210,)

    assert families["gradient"].shape == (
        gradient_count,
    )

    combined = np.concatenate(
        list(families.values())
    )

    assert combined.shape == (total_count,)

    assert np.all(np.isfinite(combined))


# ==========================================
# 7. BACKWARD COMPATIBILITY TEST
# ==========================================

@pytest.mark.parametrize("size", [64, 96, 128])
def test_backward_compatibility(size):

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(160, 180, 3),
        dtype=np.uint8
    )

    # Reconstruct the original extraction pipeline.
    resized = resize_image(image, size)

    original = np.concatenate([
        extract_color_features(resized),
        extract_lbp_features(resized),
        extract_glcm_features(resized),
        extract_hog_features(resized),
        extract_pooled_hog_features(resized)
    ]).astype(np.float32)

    # Current extraction pipeline.
    current = extract_handcrafted_features(
        image,
        size=size
    )

    # New family-based representation.
    families = extract_handcrafted_families(
        image,
        size=size
    )

    family_combined = np.concatenate(
        list(families.values())
    ).astype(np.float32)

    assert np.array_equal(original, current)

    assert np.array_equal(
        original,
        family_combined
    )


# ==========================================
# 8. FAMILY REPEATABILITY
# ==========================================

@pytest.mark.parametrize(
    "family_function",
    [
        extract_color_family,
        extract_texture_family,
        extract_gradient_family
    ]
)
def test_family_repeatability(family_function):

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(96, 96, 3),
        dtype=np.uint8
    )

    a = family_function(image)
    b = family_function(image)

    assert np.array_equal(a, b)


# ==========================================
# 9. INVALID INPUT TESTS
# ==========================================

@pytest.mark.parametrize(
    "family_function",
    [
        extract_color_family,
        extract_texture_family,
        extract_gradient_family
    ]
)
def test_family_invalid_input(family_function):

    grayscale = np.zeros(
        (96, 96),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        family_function(grayscale)

    float_image = np.zeros(
        (96, 96, 3),
        dtype=np.float32
    )

    with pytest.raises(ValueError):

        family_function(float_image)
