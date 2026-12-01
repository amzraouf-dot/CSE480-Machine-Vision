
import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = PROJECT_ROOT / "features"
HANDCRAFTED_DIR = FEATURE_DIR / "handcrafted"

METHODS = {
    "color": 88,
    "lbp": 170,
    "glcm": 40,
    "hog": 4356,
    "pooled_hog": 144,
}

EXPECTED_ROWS = {
    "train": 2944,
    "val": 736,
    "test": 3669,
}


def main():
    dictionary_path = (
        HANDCRAFTED_DIR / "handcrafted_dictionary_96.json"
    )

    with open(dictionary_path, encoding="utf-8") as f:
        dictionary = json.load(f)

    assert len(dictionary) == 4798

    # Find the columns belonging to each descriptor family.
    method_columns = {}

    for method, expected_count in METHODS.items():
        columns = [
            item["index"]
            for item in dictionary
            if item["method"] == method
        ]

        assert len(columns) == expected_count
        assert len(set(columns)) == len(columns)

        method_columns[method] = columns

    for split, expected_rows in EXPECTED_ROWS.items():
        print(f"\nExporting {split.upper()}...")

        X = np.load(
            HANDCRAFTED_DIR /
            f"{split}_handcrafted_full.npy",
            allow_pickle=False
        )

        y = np.load(
            HANDCRAFTED_DIR /
            f"{split}_labels_full.npy",
            allow_pickle=False
        )

        assert X.shape == (expected_rows, 4798)
        assert y.shape == (expected_rows,)

        for method, columns in method_columns.items():
            X_method = X[:, columns]

            assert X_method.shape == (
                expected_rows,
                METHODS[method]
            )

            assert np.isfinite(X_method).all()

            output_dir = FEATURE_DIR / method
            output_dir.mkdir(parents=True, exist_ok=True)

            np.save(output_dir / f"X_{split}.npy", X_method)
            np.save(output_dir / f"y_{split}.npy", y)

            print(
                f"{method:12s}: "
                f"{X_method.shape}"
            )

    print("\nAll individual feature sets exported!")


if __name__ == "__main__":
    main()
