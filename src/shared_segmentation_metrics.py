import numpy as np


class BinaryPetIoU:

    def __init__(self):

        self.intersection = 0
        self.union = 0
        self.num_images = 0

    def update(self, prediction, trimap):

        prediction = np.asarray(prediction)
        trimap = np.asarray(trimap)

        if prediction.shape != trimap.shape:
            raise ValueError(
                "Prediction and trimap shapes must match."
            )

        if prediction.ndim != 2:
            raise ValueError("Expected two-dimensional masks.")

        if not np.isin(trimap, [1, 2, 3]).all():
            raise ValueError("Invalid trimap labels.")

        if not np.isin(prediction, [0, 1]).all():
            raise ValueError("Prediction must be binary.")

        prediction = prediction.astype(bool)

        ground_truth = trimap == 1

        valid_pixels = trimap != 3

        intersection = (
            prediction
            & ground_truth
            & valid_pixels
        ).sum()

        union = (
            (prediction | ground_truth)
            & valid_pixels
        ).sum()

        self.intersection += int(intersection)
        self.union += int(union)
        self.num_images += 1

    def compute(self):

        return {
            "num_images": self.num_images,
            "intersection": self.intersection,
            "union": self.union,
            "pet_iou": (
                self.intersection / self.union
                if self.union > 0
                else None
            )
        }


def main():

    trimap = np.array([
        [1, 1, 3],
        [2, 2, 3]
    ])

    prediction = np.array([
        [1, 1, 1],
        [0, 0, 1]
    ])

    metric = BinaryPetIoU()
    metric.update(prediction, trimap)

    result = metric.compute()

    print("TEST 1: Perfect prediction with ignored borders")
    print(result)

    assert result["pet_iou"] == 1.0

    prediction = np.array([
        [1, 0, 1],
        [1, 0, 1]
    ])

    metric = BinaryPetIoU()
    metric.update(prediction, trimap)

    result = metric.compute()

    print("\nTEST 2: Imperfect prediction")
    print(result)

    assert np.isclose(result["pet_iou"], 1 / 3)

    # Verify global accumulation instead of image averaging.

    metric.update(
        np.ones((2, 2), dtype=int),
        np.ones((2, 2), dtype=int)
    )

    result = metric.compute()

    print("\nTEST 3: Global accumulation")
    print(result)

    assert result["intersection"] == 5
    assert result["union"] == 7
    assert np.isclose(result["pet_iou"], 5 / 7)

    # Background-only annotation with false positives.

    metric = BinaryPetIoU()

    metric.update(
        np.array([[1, 0], [0, 0]]),
        np.full((2, 2), 2)
    )

    result = metric.compute()

    print("\nTEST 4: Background-only annotation")
    print(result)

    assert result["pet_iou"] == 0.0

    print("\nAll shared metric checks passed successfully!")


if __name__ == "__main__":
    main()