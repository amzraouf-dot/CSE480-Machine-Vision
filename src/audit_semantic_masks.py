from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.semantic_dataset import SemanticPetDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "semantic_segmentation"
    / "test_evaluation"
)


def main():

    dataset = SemanticPetDataset("test")

    subset = dataset.dataset
    original_dataset = subset.dataset

    rows = []

    print(f"Auditing {len(dataset)} TEST masks...\n")

    for index in tqdm(range(len(dataset))):

        original_index = int(subset.indices[index])

        _, original_mask = original_dataset[original_index]

        mask = np.array(original_mask)

        values = np.unique(mask)

        rows.append({
            "test_subset_index": index,
            "original_index": original_index,
            "mask_width": mask.shape[1],
            "mask_height": mask.shape[0],
            "unique_values": str(values.tolist()),
            "pet_pixels": int((mask == 1).sum()),
            "background_pixels": int((mask == 2).sum()),
            "border_pixels": int((mask == 3).sum()),
            "invalid_pixels": int(
                (~np.isin(mask, [1, 2, 3])).sum()
            )
        })

    df = pd.DataFrame(rows)

    empty_pet = df[df["pet_pixels"] == 0]

    background_only = df[
        (df["pet_pixels"] == 0)
        & (df["border_pixels"] == 0)
        & (df["invalid_pixels"] == 0)
    ]

    invalid = df[df["invalid_pixels"] > 0]

    print("\n" + "=" * 50)
    print("GROUND-TRUTH MASK AUDIT")
    print("=" * 50)

    print(f"Total TEST masks: {len(df)}")

    print(f"Masks without pet pixels: {len(empty_pet)}")

    print(f"Background-only masks: {len(background_only)}")

    print(f"Masks with invalid labels: {len(invalid)}")

    suspicious_indices = [
        2837, 2292, 1858, 1690, 1093, 2005
    ]

    print("\nSuspicious samples:")

    print(
        df.loc[
            df["test_subset_index"].isin(suspicious_indices),
            [
                "test_subset_index",
                "unique_values",
                "pet_pixels",
                "background_pixels",
                "border_pixels"
            ]
        ].to_string(index=False)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        OUTPUT_DIR / "mask_integrity_audit.csv",
        index=False
    )

    background_only.to_csv(
        OUTPUT_DIR / "background_only_masks.csv",
        index=False
    )

    print("\nAudit completed successfully!")


if __name__ == "__main__":
    main()