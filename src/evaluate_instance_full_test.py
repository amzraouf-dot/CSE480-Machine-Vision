
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms.functional import to_tensor

from src.instance_model import build_instance_model


CHECKPOINT_PATH = Path(
    "results/instance_segmentation/lr_001/best_model.pth"
)

TEST_INDICES_PATH = Path("splits/test_indices.npy")

OUTPUT_DIR = Path("results/instance_segmentation/lr_001")

MAX_SIDE = 512
MASK_THRESHOLD = 0.5
SEED = 42

KNOWN_EMPTY_INDICES = {
    1093, 1690, 1858, 2292, 2837, 2856, 3473
}


def prepare_sample(image, trimap_image):
    """
    Match the existing AP evaluation preprocessing.

    - Convert RGB to float tensor [0, 1].
    - Limit the external longest image side to 512.
    - Resize the trimap with nearest-neighbor.
    - Create one pet target if foreground exists.
    - Create an empty target if no pet is annotated.
    """

    image_tensor = to_tensor(image.convert("RGB"))

    original_height, original_width = image_tensor.shape[-2:]

    longest_side = max(original_height, original_width)

    if longest_side > MAX_SIDE:
        scale = MAX_SIDE / longest_side

        new_height = max(1, round(original_height * scale))
        new_width = max(1, round(original_width * scale))

        image_tensor = F.interpolate(
            image_tensor.unsqueeze(0),
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0]

    height, width = image_tensor.shape[-2:]

    trimap_original = torch.from_numpy(
        np.asarray(trimap_image, dtype=np.uint8).copy()
    )

    has_original_pet = bool(
        (trimap_original == 1).any().item()
    )

    resized_trimap = F.interpolate(
        trimap_original[None, None].float(),
        size=(height, width),
        mode="nearest",
    )[0, 0].to(torch.uint8)

    pet_mask = resized_trimap == 1

    if has_original_pet and not pet_mask.any().item():
        raise RuntimeError(
            "A valid pet mask disappeared during resizing."
        )

    if pet_mask.any().item():
        ys, xs = torch.where(pet_mask)

        xmin = xs.min().item()
        ymin = ys.min().item()
        xmax = xs.max().item() + 1
        ymax = ys.max().item() + 1

        boxes = torch.tensor(
            [[xmin, ymin, xmax, ymax]],
            dtype=torch.float32,
        )

        labels = torch.tensor([1], dtype=torch.int64)

        masks = pet_mask.unsqueeze(0).to(torch.uint8)

    else:
        # Genuine empty-target representation.
        # Do not create a dummy bounding box or fake pet mask.
        boxes = torch.zeros((0, 4), dtype=torch.float32)
        labels = torch.zeros((0,), dtype=torch.int64)

        masks = torch.zeros(
            (0, height, width),
            dtype=torch.uint8,
        )

    target = {
        "boxes": boxes,
        "labels": labels,
        "masks": masks,
    }

    return image_tensor, target, has_original_pet


def load_model(device):
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    model = build_instance_model(
        num_classes=2,
        min_size=320,
        max_size=512,
        trainable_backbone_layers=2,
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    epoch = int(checkpoint["epoch"])

    if epoch != 7:
        raise ValueError(
            f"Expected selected epoch 7; found epoch {epoch}."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model, epoch


def create_metrics():
    box_metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        backend="pycocotools",
    )

    mask_metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="segm",
        backend="pycocotools",
    )

    return box_metric, mask_metric


def prepare_predictions(output):
    """
    Keep all confidence-ranked detections for AP.

    The shared Pet IoU score threshold of 0.9
    must NOT be applied here.
    """

    boxes = output["boxes"].detach().cpu().float()
    scores = output["scores"].detach().cpu().float()
    labels = output["labels"].detach().cpu().long()

    masks = (
        output["masks"][:, 0] >= MASK_THRESHOLD
    ).detach().cpu().to(torch.uint8)

    return {
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
        "masks": masks,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use a small number of samples for a smoke test.",
    )

    parser.add_argument(
        "--valid-only",
        action="store_true",
        help="Cross-check against the previous 3662-image AP run.",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this evaluation."
        )

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda")

    print("=" * 60)
    print("FULL TEST INSTANCE SEGMENTATION AP")
    print("=" * 60)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Maximum external input side:", MAX_SIDE)
    print("Mask probability threshold:", MASK_THRESHOLD)
    print("Confidence ranking: enabled")
    print("Valid annotations only:", args.valid_only)
    print("Sample limit:", args.limit)

    dataset = OxfordIIITPet(
        root="data",
        split="test",
        target_types="segmentation",
        download=False,
    )

    indices = np.load(TEST_INDICES_PATH)

    if len(indices) != 3669:
        raise RuntimeError(
            f"Expected 3669 original TEST indices, got {len(indices)}."
        )

    if len(set(map(int, indices))) != 3669:
        raise RuntimeError("Duplicate TEST indices detected.")

    model, epoch = load_model(device)

    box_metric, mask_metric = create_metrics()

    found_empty = set()
    num_evaluated = 0
    total_forward_time = 0.0

    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        for original_index in tqdm(
            indices,
            desc="Full TEST AP",
        ):
            original_index = int(original_index)

            image, trimap_image = dataset[original_index]

            model_image, target, has_pet = prepare_sample(
                image,
                trimap_image,
            )

            if not has_pet:
                found_empty.add(original_index)

                if args.valid_only:
                    continue

            if (
                args.limit is not None
                and num_evaluated >= args.limit
            ):
                break

            model_image = model_image.to(device)

            torch.cuda.synchronize()
            start = time.perf_counter()

            output = model([model_image])[0]

            torch.cuda.synchronize()
            total_forward_time += (
                time.perf_counter() - start
            )

            prediction = prepare_predictions(output)

            box_metric.update(
                [prediction],
                [target],
            )

            mask_metric.update(
                [prediction],
                [target],
            )

            num_evaluated += 1

    # Full runs must match the known annotation audit.
    if args.limit is None:
        if found_empty != KNOWN_EMPTY_INDICES:
            raise RuntimeError(
                "Empty-annotation indices do not match audit.\n"
                f"Expected: {sorted(KNOWN_EMPTY_INDICES)}\n"
                f"Found: {sorted(found_empty)}"
            )

        expected_count = 3662 if args.valid_only else 3669

        if num_evaluated != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} evaluations, "
                f"got {num_evaluated}."
            )

    box_results = box_metric.compute()
    mask_results = mask_metric.compute()

    metrics = {
        "box_ap50": float(box_results["map_50"].item()),
        "box_ap50_95": float(box_results["map"].item()),
        "mask_ap50": float(mask_results["map_50"].item()),
        "mask_ap50_95": float(mask_results["map"].item()),
        "inference_ms_per_image": (
            1000.0 * total_forward_time / num_evaluated
        ),
        "peak_gpu_allocated_mib": (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
        ),
    }

    result = {
        "model": "Mask R-CNN ResNet-50 FPN",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": epoch,
        "learning_rate": 0.001,
        "split": "test",
        "subset": (
            "valid_annotations"
            if args.valid_only
            else "full_original_test"
        ),
        "images_evaluated": num_evaluated,
        "original_test_count": 3669,
        "empty_annotation_indices_found": sorted(found_empty),
        "evaluation_max_side": MAX_SIDE,
        "mask_probability_threshold": MASK_THRESHOLD,
        "ap_uses_confidence_ranked_detections": True,
        "metrics": metrics,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.limit is not None:
        output_name = "full_test_ap_smoke.json"
    elif args.valid_only:
        output_name = "test_valid_ap_crosscheck.json"
    else:
        output_name = "test_full_annotation_ap.json"

    output_path = OUTPUT_DIR / output_name

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(result, file, indent=4)

    print("\n" + "=" * 60)
    print("TEST AP RESULTS")
    print("=" * 60)

    print("Images evaluated:", num_evaluated)
    print("Empty annotation indices:", sorted(found_empty))

    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    print("Saved:", output_path)


if __name__ == "__main__":
    main()
