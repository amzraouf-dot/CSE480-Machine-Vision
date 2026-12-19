
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms.functional import to_tensor

from src.instance_model import build_instance_model


CHECKPOINT_PATH = Path(
    "results/instance_segmentation/lr_001/best_model.pth"
)

THRESHOLDS_PATH = Path(
    "results/instance_segmentation/"
    "shared_pet_iou/selected_thresholds.json"
)

TEST_SPLIT_PATH = Path("splits/test_indices.npy")

OUTPUT_DIR = Path("results/instance_segmentation/lr_001")

DATA_ROOT = "data"
MAX_INPUT_SIDE = 512
OUTPUT_SIZE = (256, 256)

SEED = 42
NUM_BENCHMARK_IMAGES = 32


def prepare_image(image):
    """
    Match the existing Mask R-CNN evaluation preprocessing.

    Convert the RGB image to a float tensor in [0, 1].
    Externally limit its longest side to 512 pixels.

    Mask R-CNN then performs its own internal transforms.
    """
    image = to_tensor(image.convert("RGB"))

    height, width = image.shape[-2:]
    longest_side = max(height, width)

    if longest_side > MAX_INPUT_SIDE:
        scale = MAX_INPUT_SIDE / longest_side

        new_height = max(1, round(height * scale))
        new_width = max(1, round(width * scale))

        image = F.interpolate(
            image.unsqueeze(0),
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0]

    return image


def load_configuration():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not THRESHOLDS_PATH.is_file():
        raise FileNotFoundError(THRESHOLDS_PATH)

    with THRESHOLDS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        thresholds = json.load(file)

    if thresholds.get("selection_split") != "val":
        raise ValueError(
            "Shared thresholds must be selected using VAL."
        )

    score_threshold = float(
        thresholds["score_threshold"]
    )

    mask_threshold = float(
        thresholds["mask_threshold"]
    )

    return score_threshold, mask_threshold


def load_model(device):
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
            f"Expected selected epoch 7, got {epoch}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model, epoch


def load_benchmark_images(device):
    """
    Select 32 deterministic real TEST images, spaced
    across the original TEST split.

    Preprocess and transfer them to the GPU before
    timing, matching Student 4's excluded operations.
    """
    dataset = OxfordIIITPet(
        root=DATA_ROOT,
        split="test",
        target_types="segmentation",
        download=False,
    )

    test_indices = np.load(TEST_SPLIT_PATH)

    if len(test_indices) != 3669:
        raise ValueError(
            "Expected the original 3669-image TEST split."
        )

    positions = np.linspace(
        0,
        len(test_indices) - 1,
        num=NUM_BENCHMARK_IMAGES,
        dtype=int,
    )

    selected_indices = [
        int(test_indices[position])
        for position in positions
    ]

    images = []

    print("Preparing real TEST images...")

    for index in tqdm(selected_indices):
        image, _ = dataset[index]

        tensor = prepare_image(image).to(device)

        images.append(tensor)

    return images, selected_indices


def forward_and_binary_mask(
    model,
    image,
    score_threshold,
    mask_threshold,
):
    """
    Timed workload:
      1. Full Mask R-CNN forward pass.
      2. Filter pet detections by confidence.
      3. Union retained instance probability masks.
      4. Binarize the union.
      5. Produce a 256x256 binary output mask.

    No CPU copies, file operations, or preprocessing.
    """
    output = model([image])[0]

    scores = output["scores"]
    labels = output["labels"]

    selected = (
        (labels == 1)
        & (scores >= score_threshold)
    )

    if selected.any().item():
        masks = output["masks"][selected, 0]

        max_probability = masks.amax(dim=0)

        binary_mask = (
            max_probability >= mask_threshold
        )
    else:
        binary_mask = torch.zeros(
            image.shape[-2:],
            device=image.device,
            dtype=torch.bool,
        )

    binary_256 = F.interpolate(
        binary_mask[None, None].float(),
        size=OUTPUT_SIZE,
        mode="nearest",
    )[0, 0] > 0.5

    return binary_256


def percentile(values, percentage):
    return float(
        np.percentile(
            np.asarray(values, dtype=np.float64),
            percentage,
        )
    )


def benchmark(
    model,
    images,
    score_threshold,
    mask_threshold,
    warmup,
    iterations,
):
    print("\nWarming up the GPU...")

    with torch.inference_mode():
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            for step in tqdm(range(warmup)):
                image = images[step % len(images)]

                _ = forward_and_binary_mask(
                    model,
                    image,
                    score_threshold,
                    mask_threshold,
                )

    torch.cuda.synchronize()

    # The model and preloaded images remain in GPU memory.
    # Reset the peak counter so it reflects benchmark use.
    torch.cuda.reset_peak_memory_stats()
    baseline_allocated = torch.cuda.memory_allocated()

    latencies_ms = []

    print("\nRunning timed FP16 inference...")

    with torch.inference_mode():
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            for step in tqdm(range(iterations)):
                image = images[step % len(images)]

                # Synchronize to exclude outstanding GPU work.
                torch.cuda.synchronize()

                start = time.perf_counter()

                binary_mask = forward_and_binary_mask(
                    model,
                    image,
                    score_threshold,
                    mask_threshold,
                )

                torch.cuda.synchronize()

                elapsed_ms = (
                    time.perf_counter() - start
                ) * 1000.0

                latencies_ms.append(elapsed_ms)

                if binary_mask.shape != OUTPUT_SIZE:
                    raise RuntimeError(
                        "Incorrect binary output size."
                    )

    mean_ms = statistics.mean(latencies_ms)

    results = {
        "mean_latency_ms": mean_ms,
        "median_latency_ms": statistics.median(
            latencies_ms
        ),
        "p95_latency_ms": percentile(
            latencies_ms, 95
        ),
        "min_latency_ms": min(latencies_ms),
        "max_latency_ms": max(latencies_ms),
        "std_latency_ms": (
            statistics.stdev(latencies_ms)
            if len(latencies_ms) > 1
            else 0.0
        ),
        "estimated_fps": 1000.0 / mean_ms,
        "baseline_gpu_allocated_mib": (
            baseline_allocated / (1024 ** 2)
        ),
        "peak_gpu_allocated_mib": (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        ),
        "additional_peak_gpu_mib": (
            (
                torch.cuda.max_memory_allocated()
                - baseline_allocated
            )
            / (1024 ** 2)
        ),
        "peak_gpu_reserved_mib": (
            torch.cuda.max_memory_reserved()
            / (1024 ** 2)
        ),
    }

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=300,
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for FP16 GPU benchmarking."
        )

    if args.warmup < 0 or args.iterations < 1:
        raise ValueError(
            "Warmup must be nonnegative; iterations positive."
        )

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda")

    score_threshold, mask_threshold = (
        load_configuration()
    )

    print("=" * 60)
    print("STANDARDIZED MASK R-CNN INFERENCE BENCHMARK")
    print("=" * 60)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Precision: FP16 autocast")
    print("Batch size: 1")
    print("Warm-up iterations:", args.warmup)
    print("Measured iterations:", args.iterations)
    print("Detection threshold:", score_threshold)
    print("Mask threshold:", mask_threshold)

    model, checkpoint_epoch = load_model(device)

    images, selected_indices = (
        load_benchmark_images(device)
    )

    measurements = benchmark(
        model=model,
        images=images,
        score_threshold=score_threshold,
        mask_threshold=mask_threshold,
        warmup=args.warmup,
        iterations=args.iterations,
    )

    result = {
        "model": "Mask R-CNN ResNet-50 FPN",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint_epoch,
        "gpu": torch.cuda.get_device_name(0),
        "precision": "FP16 autocast",
        "batch_size": 1,
        "warmup_iterations": args.warmup,
        "measured_iterations": args.iterations,
        "num_unique_test_images": len(images),
        "original_test_indices": selected_indices,
        "model_input_max_side": MAX_INPUT_SIDE,
        "binary_output_resolution": [256, 256],
        "score_threshold": score_threshold,
        "mask_threshold": mask_threshold,
        "cuda_synchronization": True,
        "included_in_timing": [
            "Mask R-CNN model forward",
            "Detection confidence filtering",
            "Instance-mask union and binarization",
            "Binary-mask resizing to 256x256",
        ],
        "excluded_from_timing": [
            "Image loading",
            "External RGB resizing",
            "RGB tensor conversion",
            "CPU-to-GPU transfer",
        ],
        "measurements": measurements,
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.warmup == 50 and args.iterations == 300:
        filename = "standardized_inference_benchmark.json"
    else:
        filename = "standardized_inference_smoke.json"

    output_path = OUTPUT_DIR / filename

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=4,
        )

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    print(
        "Mean latency:",
        f"{measurements['mean_latency_ms']:.3f} ms",
    )

    print(
        "Median latency:",
        f"{measurements['median_latency_ms']:.3f} ms",
    )

    print(
        "P95 latency:",
        f"{measurements['p95_latency_ms']:.3f} ms",
    )

    print(
        "Estimated FPS:",
        f"{measurements['estimated_fps']:.2f}",
    )

    print(
        "Peak allocated GPU memory:",
        f"{measurements['peak_gpu_allocated_mib']:.2f} MiB",
    )

    print(
        "Additional peak above baseline:",
        f"{measurements['additional_peak_gpu_mib']:.2f} MiB",
    )

    print("Results saved:", output_path)


if __name__ == "__main__":
    main()
