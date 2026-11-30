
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
# 1. EXTRACT EACH HANDCRAFTED FEATURE SET
# ==========================================

def extract_handcrafted_sets(image, size=128):

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image.")

    if size not in (128, 96, 64):
        raise ValueError("Size must be 128, 96 or 64.")

    # Common baseline preprocessing: resizing only.
    image = resize_image(image, size)

    feature_sets = {
        "color": extract_color_features(image),
        "lbp": extract_lbp_features(image),
        "glcm": extract_glcm_features(image),
        "hog": extract_hog_features(image),
        "pooled_hog": extract_pooled_hog_features(image)
    }

    for name, vector in feature_sets.items():
        if vector.ndim != 1:
            raise ValueError(f"{name}: expected 1D vector")

        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name}: invalid feature values")

    return feature_sets


# ==========================================
# 2. COMBINE ALL HANDCRAFTED FEATURES
# ==========================================

def extract_handcrafted_features(image, size=128):

    feature_sets = extract_handcrafted_sets(image, size)

    combined = np.concatenate(
        list(feature_sets.values()),
        axis=0
    )

    return combined.astype(np.float32)


# ==========================================
# 3. GENERATE FEATURE NAMES
# ==========================================

def get_handcrafted_feature_names(size=128):

    names = []

    names.extend(get_color_feature_names())
    names.extend(get_lbp_feature_names())
    names.extend(get_glcm_feature_names())

    names.extend(
        get_hog_feature_names(image_size=size)
    )

    names.extend(get_pooled_hog_feature_names())

    return names


# ==========================================
# 4. FEATURE EXTRACTION SUMMARY
# ==========================================

def get_handcrafted_summary(size=128):

    names = get_handcrafted_feature_names(size)

    return {
        "resolution": size,
        "feature_count": len(names),
        "dtype": "float32",
        "feature_names": names
    }
