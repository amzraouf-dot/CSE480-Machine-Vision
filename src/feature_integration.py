
from pathlib import Path

import numpy as np


# ==========================================
# Project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

HANDCRAFTED_DIR = PROJECT_ROOT / "features" / "handcrafted"
BACKBONE_DIR = PROJECT_ROOT / "features" / "backbone"
BOVW_DIR = PROJECT_ROOT / "features" / "bovw" / "k200"
ALL_DIR = PROJECT_ROOT / "features" / "all"

EXPECTED_ROWS = {
    "train": 2944,
    "val": 736,
    "test": 3669,
}

EXPECTED_DIMENSIONS = {
    "handcrafted": 4798,
    "backbone": 768,
    "bovw": 200,
}


# ==========================================
# Load and verify one split
# ==========================================

def integrate_split(split):
    print(f"\nIntegrating {split.upper()} features...")

    # Student 1: handcrafted features
    X_handcrafted = np.load(
        HANDCRAFTED_DIR / f"{split}_handcrafted_full.npy",
        allow_pickle=False
    )

    y_handcrafted = np.load(
        HANDCRAFTED_DIR / f"{split}_labels_full.npy",
        allow_pickle=False
    )

    # Student 2: Swin-Tiny features
    X_backbone = np.load(
        BACKBONE_DIR / f"X_{split}.npy",
        allow_pickle=False
    )

    y_backbone = np.load(
        BACKBONE_DIR / f"y_{split}.npy",
        allow_pickle=False
    )

    # Student 2: BoVW K=200 features
    X_bovw = np.load(
        BOVW_DIR / f"X_{split}.npy",
        allow_pickle=False
    )

    y_bovw = np.load(
        BOVW_DIR / f"y_{split}.npy",
        allow_pickle=False
    )

    expected_rows = EXPECTED_ROWS[split]

    # Check the expected shapes
    assert X_handcrafted.shape == (
        expected_rows,
        EXPECTED_DIMENSIONS["handcrafted"]
    ), f"Incorrect handcrafted shape: {X_handcrafted.shape}"

    assert X_backbone.shape == (
        expected_rows,
        EXPECTED_DIMENSIONS["backbone"]
    ), f"Incorrect backbone shape: {X_backbone.shape}"

    assert X_bovw.shape == (
        expected_rows,
        EXPECTED_DIMENSIONS["bovw"]
    ), f"Incorrect BoVW shape: {X_bovw.shape}"

    # Check feature values
    for name, X in [
        ("handcrafted", X_handcrafted),
        ("backbone", X_backbone),
        ("bovw", X_bovw),
    ]:
        if not np.isfinite(X).all():
            raise ValueError(
                f"{split.upper()} {name} contains NaN or infinity."
            )

    # Verify labels and row alignment
    if not np.array_equal(y_handcrafted, y_backbone):
        raise ValueError(
            f"{split.upper()}: handcrafted and backbone labels differ."
        )

    if not np.array_equal(y_backbone, y_bovw):
        raise ValueError(
            f"{split.upper()}: backbone and BoVW labels differ."
        )

    # Combine three feature groups horizontally
    X_all = np.concatenate(
        [X_handcrafted, X_backbone, X_bovw],
        axis=1
    )

    y_all = y_backbone.copy()

    expected_columns = sum(EXPECTED_DIMENSIONS.values())

    assert X_all.shape == (
        expected_rows,
        expected_columns
    )

    # Save final feature matrix and labels
    ALL_DIR.mkdir(parents=True, exist_ok=True)

    np.save(ALL_DIR / f"X_{split}.npy", X_all)
    np.save(ALL_DIR / f"y_{split}.npy", y_all)

    print("Handcrafted:", X_handcrafted.shape)
    print("Backbone:   ", X_backbone.shape)
    print("BoVW:       ", X_bovw.shape)
    print("ALL:        ", X_all.shape)
    print("Labels:     ", y_all.shape)
    print("All values finite:", np.isfinite(X_all).all())
    print("Labels matched successfully.")

    return X_all, y_all


# ==========================================
# Main
# ==========================================

def main():
    for split in ["train", "val", "test"]:
        integrate_split(split)

    print("\nFeature integration completed successfully!")
    print("Saved to:", ALL_DIR)


if __name__ == "__main__":
    main()
