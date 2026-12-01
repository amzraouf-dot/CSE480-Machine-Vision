
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    PROJECT_ROOT
    / "features"
    / "handcrafted"
    / "handcrafted_dictionary_96.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "features"
    / "feature_dictionary.json"
)

HANDCRAFTED_DIM = 4798
BACKBONE_DIM = 768
BOVW_DIM = 200

features = []


# ==========================================
# 1. Load Student 1's dictionary
# ==========================================

with open(SOURCE_PATH, "r", encoding="utf-8") as f:
    handcrafted_features = json.load(f)

assert isinstance(handcrafted_features, list)
assert len(handcrafted_features) == HANDCRAFTED_DIM

for i, feature in enumerate(handcrafted_features):
    if feature["index"] != i:
        raise ValueError(
            f"Handcrafted index mismatch at {i}"
        )

    features.append(feature.copy())


# ==========================================
# 2. Add Swin-Tiny features
# ==========================================

for i in range(BACKBONE_DIM):
    features.append({
        "index": HANDCRAFTED_DIM + i,
        "name": f"swin_tiny_feature_{i}",
        "method": "backbone",
        "how_computed": (
            "Dimension of the image embedding extracted "
            "from frozen ImageNet-pretrained Swin-Tiny "
            "(swin_tiny_patch4_window7_224.ms_in1k), "
            "with the classification head removed."
        ),
        "preprocessing": (
            "Resize to 224x224, convert to tensor, "
            "normalise with ImageNet mean and standard deviation."
        ),
        "resolution": [224, 224]
    })


# ==========================================
# 3. Add BoVW K=200 features
# ==========================================

for i in range(BOVW_DIM):
    features.append({
        "index": HANDCRAFTED_DIM + BACKBONE_DIM + i,
        "name": f"bovw_k200_word_{i}",
        "method": "bovw",
        "how_computed": (
            f"L1-normalised frequency of SIFT descriptors "
            f"assigned to visual word {i} of the K=200 "
            f"MiniBatchKMeans vocabulary trained on "
            f"TRAIN descriptors only."
        ),
        "preprocessing": (
            "Convert original RGB image to grayscale "
            "for SIFT descriptor extraction. "
            "Assign descriptors to TRAIN-fitted visual words "
            "and L1-normalise histogram."
        ),
        "resolution": "original image resolution"
    })


# ==========================================
# 4. Validate and save
# ==========================================

assert len(features) == 5766

required_fields = {
    "index",
    "name",
    "method",
    "how_computed",
    "preprocessing",
    "resolution"
}

for i, feature in enumerate(features):
    if feature["index"] != i:
        raise ValueError(f"Invalid index at position {i}")

    missing = required_fields - set(feature.keys())

    if missing:
        raise ValueError(
            f"Feature {i} is missing fields: {missing}"
        )

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(features, f, indent=2, ensure_ascii=False)

print("Feature dictionary created successfully!")
print("Total entries:", len(features))
print("Handcrafted:", HANDCRAFTED_DIM)
print("Swin-Tiny:", BACKBONE_DIM)
print("BoVW:", BOVW_DIM)
print("Saved to:", OUTPUT_PATH)
