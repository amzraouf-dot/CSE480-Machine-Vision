
import numpy as np
import torch
from tqdm import tqdm

from src.instance_dataset import PetInstanceDataset


def verify_splits():

    original_counts = {
        "train": 2944,
        "val": 736,
        "test": 3669
    }

    expected_valid_counts = {
        "train": 2937,
        "val": 736,
        "test": 3662
    }

    train = np.load("splits/train_indices.npy")
    val = np.load("splits/val_indices.npy")
    test = np.load("splits/test_indices.npy")

    # Verify original split separation
    assert set(train).isdisjoint(set(val))

    assert set(train) | set(val) == set(range(3680))

    assert set(test) == set(range(3669))

    for split in ("train", "val", "test"):

        original = np.load(
            f"splits/{split}_indices.npy"
        )

        filtered = np.load(
            f"splits/segmentation_{split}_indices.npy"
        )

        # Verify sample counts
        assert len(original) == original_counts[split]

        assert len(filtered) == expected_valid_counts[split]

        # Check for duplicate indices
        assert len(np.unique(original)) == len(original)

        assert len(np.unique(filtered)) == len(filtered)

        # Ensure no new samples were introduced
        assert set(filtered).issubset(set(original))

        # Verify original ordering
        expected_order = original[
            np.isin(original, filtered)
        ]

        assert np.array_equal(filtered, expected_order)

        excluded = set(original) - set(filtered)

        print(f"\n{split.upper()} split verified.")
        print("Original:", len(original))
        print("Valid:", len(filtered))
        print("Excluded:", len(excluded))

    print("\nOriginal and segmentation splits verified.")


def verify_sample(image, target):

    # Check image dimensions
    assert image.ndim == 3
    assert image.shape[0] == 3

    # Check image data type
    assert image.dtype == torch.float32

    # Verify intensity range
    assert torch.isfinite(image).all()
    assert image.min() >= 0
    assert image.max() <= 1

    height, width = image.shape[-2:]

    # Check target shapes
    assert target["boxes"].shape == (1, 4)
    assert target["labels"].shape == (1,)
    assert target["masks"].shape == (1, height, width)

    # Check target data types
    assert target["boxes"].dtype == torch.float32
    assert target["labels"].dtype == torch.int64
    assert target["masks"].dtype == torch.uint8

    # Check foreground class
    assert target["labels"][0].item() == 1

    # Verify binary mask
    mask = target["masks"][0]

    assert torch.all((mask == 0) | (mask == 1))

    assert mask.sum().item() > 0

    # Verify bounding box coordinates
    xmin, ymin, xmax, ymax = (
        target["boxes"][0].tolist()
    )

    assert 0 <= xmin < xmax <= width

    assert 0 <= ymin < ymax <= height

    # Recalculate bounding box from the mask
    ys, xs = torch.where(mask == 1)

    expected_box = torch.tensor(
        [
            xs.min().item(),
            ys.min().item(),
            xs.max().item() + 1,
            ys.max().item() + 1
        ],
        dtype=torch.float32
    )

    assert torch.equal(
        target["boxes"][0],
        expected_box
    )

    # Verify foreground area
    assert target["area"][0].item() == mask.sum().item()

    # Verify crowd annotation
    assert target["iscrowd"][0].item() == 0


def main():

    verify_splits()

    total_valid = 0
    total_errors = 0

    for split in ("train", "val", "test"):

        dataset = PetInstanceDataset(
            split=split,
            include_border=False,
            valid_only=True
        )

        errors = []

        for index in tqdm(
            range(len(dataset)),
            desc=f"Checking {split.upper()}"
        ):

            try:

                image, target = dataset[index]

                verify_sample(image, target)

            except Exception as error:

                errors.append(
                    (
                        index,
                        int(dataset.indices[index]),
                        repr(error)
                    )
                )

        valid = len(dataset) - len(errors)

        total_valid += valid
        total_errors += len(errors)

        print(f"\n{split.upper()} results:")
        print("Total samples:", len(dataset))
        print("Valid samples:", valid)
        print("Invalid samples:", len(errors))

        for error in errors[:10]:
            print("Error:", error)

    print("\nFINAL DATASET VERIFICATION")
    print("Total valid samples:", total_valid)
    print("Total invalid samples:", total_errors)

    if total_errors == 0:

        print("All dataset integrity checks passed!")

    else:

        raise RuntimeError(
            "Dataset integrity check failed."
        )


if __name__ == "__main__":
    main()
