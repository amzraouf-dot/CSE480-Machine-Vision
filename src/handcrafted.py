
import numpy as np

from src.preprocessing import resize_image

from src.color_features import (
    extract_color_features,
    get_color_feature_names
)

from src.lbp import (
    extract_lbp_features,
    get_lbp_feature_names
)

from src.glcm import (
    extract_glcm_features,
    get_glcm_feature_names
)

from src.hog import (
    extract_hog_features,
    extract_pooled_hog_features,
    get_hog_feature_names,
    get_pooled_hog_feature_names
)


# ==========================================
# 1. VALIDATE IMAGE AND FEATURE VECTORS
# ==========================================

def validate_image(image):

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image.")


def validate_feature_vector(name, vector):

    if vector.ndim != 1:
        raise ValueError(
            f"{name}: expected 1D vector"
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(
            f"{name}: invalid feature values"
        )

    return vector


# ==========================================
# 2. FAMILY A - COLOUR STATISTICS
# ==========================================

def extract_color_family(image):
    """
    Extract Family A from a preprocessed RGB image.

    RGB and HSV statistics: 24 features.
    RGB histograms: 48 features.
    Hue histogram: 16 features.

    Total: 88 features.
    """

    validate_image(image)

    features = extract_color_features(image)

    return validate_feature_vector(
        "color_family",
        features
    )


# ==========================================
# 3. FAMILY B - TEXTURE
# ==========================================

def extract_texture_family(image):
    """
    Extract Family B from a preprocessed RGB image.

    Uniform LBP: 170 features.
    GLCM statistics: 40 features.

    Total: 210 features.
    """

    validate_image(image)

    lbp = extract_lbp_features(image)
    glcm = extract_glcm_features(image)

    features = np.concatenate(
        [lbp, glcm],
        axis=0
    )

    return validate_feature_vector(
        "texture_family",
        features
    )


# ==========================================
# 4. FAMILY C - GRADIENTS
# ==========================================

def extract_gradient_family(image):
    """
    Extract Family C from a preprocessed RGB image.

    Full HOG:
        Resolution-dependent feature count.

    Pooled HOG:
        Fixed 144 features.

    Total at 96x96: 4500 features.
    Total at 128x128: 8244 features.
    Total at 64x64: 1908 features.
    """

    validate_image(image)

    hog = extract_hog_features(image)

    pooled_hog = extract_pooled_hog_features(
        image
    )

    features = np.concatenate(
        [hog, pooled_hog],
        axis=0
    )

    return validate_feature_vector(
        "gradient_family",
        features
    )


# ==========================================
# 5. EXTRACT INDIVIDUAL HANDCRAFTED SETS
# ==========================================

def extract_handcrafted_sets(image, size=128):

    validate_image(image)

    if size not in (128, 96, 64):
        raise ValueError(
            "Size must be 128, 96 or 64."
        )

    # Original preprocessing remains unchanged:
    # resizing only.
    image = resize_image(image, size)

    feature_sets = {
        "color": extract_color_family(image),
        "lbp": extract_lbp_features(image),
        "glcm": extract_glcm_features(image),
        "hog": extract_hog_features(image),
        "pooled_hog": extract_pooled_hog_features(
            image
        )
    }

    for name, vector in feature_sets.items():

        validate_feature_vector(
            name,
            vector
        )

    return feature_sets


# ==========================================
# 6. EXTRACT THREE HANDCRAFTED FAMILIES
# ==========================================

def extract_handcrafted_families(image, size=128):
    """
    Return the three required descriptor families
    as separate feature vectors.
    """

    validate_image(image)

    if size not in (128, 96, 64):
        raise ValueError(
            "Size must be 128, 96 or 64."
        )

    image = resize_image(image, size)

    return {
        "color": extract_color_family(image),
        "texture": extract_texture_family(image),
        "gradient": extract_gradient_family(image)
    }


# ==========================================
# 7. COMBINE ALL HANDCRAFTED FEATURES
# ==========================================

def extract_handcrafted_features(image, size=128):

    feature_sets = extract_handcrafted_sets(
        image,
        size
    )

    combined = np.concatenate(
        list(feature_sets.values()),
        axis=0
    )

    return combined.astype(np.float32)


# ==========================================
# 8. GENERATE FEATURE NAMES
# ==========================================

def get_handcrafted_feature_names(size=128):

    names = []

    names.extend(get_color_feature_names())
    names.extend(get_lbp_feature_names())
    names.extend(get_glcm_feature_names())

    names.extend(
        get_hog_feature_names(image_size=size)
    )

    names.extend(
        get_pooled_hog_feature_names()
    )

    return names


# ==========================================
# 9. FEATURE EXTRACTION SUMMARY
# ==========================================

def get_handcrafted_summary(size=128):

    names = get_handcrafted_feature_names(size)

    return {
        "resolution": size,
        "feature_count": len(names),
        "dtype": "float32",
        "feature_names": names
    }
