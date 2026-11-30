
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from src.dataset import load_dataset
from src.handcrafted import extract_handcrafted_sets


FEATURE_GROUPS = (
    "color",
    "lbp",
    "glcm",
    "hog",
    "pooled_hog",
)


def extract_split(split, size=128, limit=None):
    dataset = load_dataset(split)

    total = len(dataset)
    count = total if limit is None else min(limit, total)

    # Keep test files separate from complete matrices.
    suffix = "full" if limit is None else f"sample_{count}"

    output_dir = Path("features") / f"baseline_{size}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nExtracting {split.upper()} features")
    print(f"Images: {count} / {total}")
    print(f"Resolution: {size}x{size}")

    feature_lists = {name: [] for name in FEATURE_GROUPS}
    labels = []

    start = perf_counter()

    for i in range(count):
        pil_image, label = dataset[i]

        image = np.asarray(
            pil_image.convert("RGB"),
            dtype=np.uint8
        )

        features = extract_handcrafted_sets(
            image,
            size=size
        )

        for name in FEATURE_GROUPS:
            vector = np.asarray(features[name], dtype=np.float32)

            if not np.all(np.isfinite(vector)):
                raise ValueError(
                    f"Invalid values in {split} image {i}, "
                    f"descriptor {name}"
                )

            feature_lists[name].append(vector)

        labels.append(int(label))

        if (i + 1) % 100 == 0 or (i + 1) == count:
            print(f"Processed {i + 1}/{count}")

    matrices = {}

    for name in FEATURE_GROUPS:
        matrices[name] = np.stack(feature_lists[name])

        path = output_dir / f"{split}_{name}_{suffix}.npy"
        np.save(path, matrices[name])

        print(f"Saved {path}: {matrices[name].shape}")

    # Combined features retain the same descriptor ordering
    # used in src.handcrafted.
    combined = np.concatenate(
        [matrices[name] for name in FEATURE_GROUPS],
        axis=1
    )

    labels = np.asarray(labels, dtype=np.int64)

    np.save(
        output_dir / f"{split}_handcrafted_{suffix}.npy",
        combined
    )

    np.save(
        output_dir / f"{split}_labels_{suffix}.npy",
        labels
    )

    elapsed = perf_counter() - start

    print(f"\nCombined shape: {combined.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Total time: {elapsed:.2f} seconds")
    print(f"Average time: {elapsed / count:.4f} s/image")

    return combined, labels


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        required=True
    )

    parser.add_argument(
        "--size",
        type=int,
        choices=[64, 96, 128],
        default=128
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of images for a small test"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    extract_split(
        split=args.split,
        size=args.size,
        limit=args.limit
    )


if __name__ == "__main__":
    main()
