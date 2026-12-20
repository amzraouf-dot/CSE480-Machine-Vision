import torch


class SegmentationMetrics:

    def __init__(self, num_classes=3):

        self.num_classes = num_classes
        self.reset()

    def reset(self):

        self.confusion_matrix = torch.zeros(
            (self.num_classes, self.num_classes),
            dtype=torch.int64
        )

    @torch.no_grad()
    def update(self, predictions, targets):

        # Convert logits to predicted class IDs
        if predictions.ndim == targets.ndim + 1:
            predictions = predictions.argmax(dim=1)

        predictions = predictions.detach().cpu().long().flatten()
        targets = targets.detach().cpu().long().flatten()

        if predictions.shape != targets.shape:
            raise ValueError("Prediction and target shapes differ.")

        if not torch.all(
            (targets >= 0) & (targets < self.num_classes)
        ):
            raise ValueError("Invalid target class IDs.")

        if not torch.all(
            (predictions >= 0) &
            (predictions < self.num_classes)
        ):
            raise ValueError("Invalid predicted class IDs.")

        indices = (
            targets * self.num_classes + predictions
        )

        matrix = torch.bincount(
            indices,
            minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

        self.confusion_matrix += matrix

    def compute(self):

        matrix = self.confusion_matrix.double()

        true_positive = matrix.diag()

        false_positive = (
            matrix.sum(dim=0) - true_positive
        )

        false_negative = (
            matrix.sum(dim=1) - true_positive
        )

        union = (
            true_positive + false_positive + false_negative
        )

        iou = torch.full(
            (self.num_classes,),
            float("nan"),
            dtype=torch.float64
        )

        valid = union > 0

        iou[valid] = (
            true_positive[valid] / union[valid]
        )

        mean_iou = torch.nanmean(iou).item()

        pixel_accuracy = (
            true_positive.sum() /
            matrix.sum().clamp(min=1)
        ).item()

        return {
            "pixel_accuracy": pixel_accuracy,
            "mean_iou": mean_iou,
            "pet_iou": iou[0].item(),
            "background_iou": iou[1].item(),
            "border_iou": iou[2].item()
        }


def main():

    metrics = SegmentationMetrics()

    targets = torch.tensor([
        [0, 0, 1],
        [1, 2, 2]
    ])

    # Test 1: Perfect predictions
    predictions = targets.clone()

    metrics.update(predictions, targets)

    results = metrics.compute()

    print("TEST 1: Perfect predictions")

    for name, value in results.items():
        print(f"{name}: {value:.4f}")

    assert all(
        abs(value - 1.0) < 1e-6
        for value in results.values()
    )

    # Test 2: Imperfect predictions
    metrics.reset()

    predictions = torch.tensor([
        [0, 1, 1],
        [1, 2, 0]
    ])

    metrics.update(predictions, targets)

    results = metrics.compute()

    print("\nTEST 2: Imperfect predictions")

    for name, value in results.items():
        print(f"{name}: {value:.4f}")

    assert abs(results["pixel_accuracy"] - 4 / 6) < 1e-6
    assert abs(results["pet_iou"] - 1 / 3) < 1e-6
    assert abs(results["background_iou"] - 2 / 3) < 1e-6
    assert abs(results["border_iou"] - 1 / 2) < 1e-6
    assert abs(results["mean_iou"] - 0.5) < 1e-6

    print("\nAll metric checks passed successfully!")


if __name__ == "__main__":
    main()