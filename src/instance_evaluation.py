
import time

import torch
import torch.nn.functional as F

from torchmetrics.detection.mean_ap import (
    MeanAveragePrecision
)

from tqdm import tqdm

from src.instance_dataset import (
    PetInstanceDataset,
    collate_fn
)

from src.instance_model import build_instance_model

from torch.utils.data import DataLoader, Subset


def prepare_evaluation_sample(
    image,
    target,
    max_side=512
):
    """
    Limit the external evaluation image size
    to prevent excessive full-resolution mask
    allocations on the GPU.
    """

    height, width = image.shape[-2:]

    scale = min(
        1.0,
        max_side / max(height, width)
    )

    new_height = max(1, round(height * scale))
    new_width = max(1, round(width * scale))

    if (new_height, new_width) == (height, width):
        return image, target

    # Resize RGB intensities using bilinear interpolation
    image = F.interpolate(
        image.unsqueeze(0),
        size=(new_height, new_width),
        mode="bilinear",
        align_corners=False,
        antialias=True
    ).squeeze(0)

    target = {
        key: value.clone()
        for key, value in target.items()
    }

    # Preserve discrete mask labels
    masks = F.interpolate(
        target["masks"].unsqueeze(1).float(),
        size=(new_height, new_width),
        mode="nearest"
    ).squeeze(1).to(torch.uint8)

    target["masks"] = masks

    # Recalculate bounding boxes from resized masks
    boxes = []

    for mask in masks:

        ys, xs = torch.where(mask > 0)

        if xs.numel() == 0:
            raise ValueError(
                "Foreground disappeared during resizing."
            )

        boxes.append([
            xs.min().item(),
            ys.min().item(),
            xs.max().item() + 1,
            ys.max().item() + 1
        ])

    target["boxes"] = torch.tensor(
        boxes,
        dtype=torch.float32
    ).reshape(-1, 4)

    target["area"] = masks.sum(
        dim=(1, 2)
    ).float()

    return image, target


def evaluate_instance(
    model,
    loader,
    device,
    mask_threshold=0.5,
    max_side=512
):

    model.eval()

    # Separate evaluators for boxes and masks
    box_metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        backend="pycocotools"
    )

    mask_metric = MeanAveragePrecision(
        iou_type="segm",
        backend="pycocotools"
    )

    inference_times = []

    is_cuda = device.type == "cuda"

    if is_cuda:
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():

        for images, targets in tqdm(
            loader,
            desc="Evaluating"
        ):

            prepared = [
                prepare_evaluation_sample(
                    image,
                    target,
                    max_side=max_side
                )
                for image, target in zip(
                    images, targets
                )
            ]

            images = [
                image.to(device)
                for image, _ in prepared
            ]

            targets = [
                target
                for _, target in prepared
            ]

            if is_cuda:
                torch.cuda.synchronize()

            start = time.perf_counter()

            predictions = model(images)

            if is_cuda:
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            inference_times.append(
                (elapsed, len(images))
            )

            for prediction, target in zip(
                predictions, targets
            ):

                # Transfer relevant outputs to CPU
                boxes = prediction["boxes"].cpu()
                scores = prediction["scores"].cpu()
                labels = prediction["labels"].cpu()

                # Convert probabilities to binary masks
                predicted_masks = (
                    prediction["masks"][:, 0]
                    >= mask_threshold
                ).cpu()

                # Do not apply the visualization
                # confidence threshold to AP evaluation.

                box_metric.update(
                    [{
                        "boxes": boxes,
                        "scores": scores,
                        "labels": labels
                    }],
                    [{
                        "boxes": target["boxes"],
                        "labels": target["labels"]
                    }]
                )

                mask_metric.update(
                    [{
                        "masks": predicted_masks,
                        "scores": scores,
                        "labels": labels
                    }],
                    [{
                        "masks": target["masks"].bool(),
                        "labels": target["labels"]
                    }]
                )

            del predictions, images

    # Dataset-level COCO AP
    box_results = box_metric.compute()
    mask_results = mask_metric.compute()

    total_time = sum(
        elapsed
        for elapsed, count in inference_times
    )

    total_images = sum(
        count
        for elapsed, count in inference_times
    )

    results = {
        "box_ap50": box_results["map_50"].item(),
        "box_ap50_95": box_results["map"].item(),
        "mask_ap50": mask_results["map_50"].item(),
        "mask_ap50_95": mask_results["map"].item(),
        "inference_ms_per_image": (
            1000 * total_time / total_images
        ),
        "images_evaluated": total_images
    }

    if is_cuda:
        results["peak_gpu_mib"] = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

    return results


def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("INSTANCE EVALUATION SMOKE TEST")
    print("Device:", device)

    # Use only VAL samples for this diagnostic.
    dataset = PetInstanceDataset(
        split="val",
        include_border=False,
        valid_only=True
    )

    subset = Subset(
        dataset,
        list(range(16))
    )

    loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    model = build_instance_model().to(device)

    # Warm up the GPU before timing inference
    warmup_image, warmup_target = subset[0]

    warmup_image, _ = prepare_evaluation_sample(
        warmup_image,
        warmup_target
    )

    model.eval()

    with torch.inference_mode():
        model([warmup_image.to(device)])

    if device.type == "cuda":
        torch.cuda.synchronize()

    results = evaluate_instance(
        model,
        loader,
        device
    )

    print("\nEVALUATION RESULTS")

    for name, value in results.items():
        print(f"{name}: {value:.6f}")

    print("\nEvaluation smoke test completed.")


if __name__ == "__main__":
    main()
