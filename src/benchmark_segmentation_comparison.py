import argparse
import csv
import gc
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

from tqdm import tqdm
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from src.semantic_model import build_model

from src.benchmark_instance_inference import (
    prepare_image as prepare_instance_image,
    load_configuration,
    load_model as load_instance_model,
    forward_and_binary_mask,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data"

TEST_SPLIT_PATH = (
    PROJECT_ROOT / "splits/test_indices.npy"
)

UNET_CHECKPOINT = (
    PROJECT_ROOT
    / "results/semantic_segmentation/tune_lr_low/best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "results/segmentation_comparison"
)

SEED = 42
NUM_IMAGES = 32
OUTPUT_SIZE = (256, 256)


def clear_gpu():

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def select_test_indices():

    indices = np.load(TEST_SPLIT_PATH)

    assert len(indices) == 3669

    positions = np.linspace(
        0,
        len(indices) - 1,
        num=NUM_IMAGES,
        dtype=int,
    )

    selected = [
        int(indices[position])
        for position in positions
    ]

    assert len(set(selected)) == NUM_IMAGES

    return selected


def prepare_semantic_image(image):

    image = image.convert("RGB")

    image = TF.resize(
        image,
        OUTPUT_SIZE,
        interpolation=InterpolationMode.BILINEAR,
    )

    image = TF.to_tensor(image)

    image = TF.normalize(
        image,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    return image.unsqueeze(0)


def load_images(indices, model_name, device):

    dataset = OxfordIIITPet(
        root=DATA_ROOT,
        split="test",
        target_types="segmentation",
        download=False,
    )

    images = []

    for index in tqdm(
        indices,
        desc=f"Preparing {model_name} images",
    ):

        image, _ = dataset[index]

        if model_name == "U-Net":

            tensor = prepare_semantic_image(image)

        else:

            tensor = prepare_instance_image(image)

        images.append(tensor.to(device))

    return images


def load_unet(device):

    model = build_model(pretrained=False)

    checkpoint = torch.load(
        UNET_CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    assert int(checkpoint["epoch"]) == 20

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    del checkpoint

    model.to(device)
    model.eval()

    return model, 20


def unet_forward(model, image):

    logits = model(image)

    prediction = logits.argmax(dim=1)

    binary_mask = prediction[0] == 0

    return binary_mask


def benchmark(
    model,
    images,
    forward_function,
    warmup,
    iterations,
):

    print("\nWarming up GPU...")

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):

            for step in tqdm(range(warmup)):

                image = images[step % len(images)]

                mask = forward_function(model, image)

                assert mask.shape == OUTPUT_SIZE

                del mask

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    baseline_memory = torch.cuda.memory_allocated()

    latencies = []

    print("\nRunning timed inference...")

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):

            for step in tqdm(range(iterations)):

                image = images[step % len(images)]

                torch.cuda.synchronize()

                start = time.perf_counter()

                mask = forward_function(model, image)

                torch.cuda.synchronize()

                elapsed_ms = (
                    time.perf_counter() - start
                ) * 1000

                latencies.append(elapsed_ms)

                assert mask.shape == OUTPUT_SIZE
                assert mask.dtype == torch.bool

                del mask

    peak_memory = torch.cuda.max_memory_allocated()

    mean_latency = statistics.mean(latencies)

    measurements = {
        "mean_latency_ms": mean_latency,

        "median_latency_ms":
            statistics.median(latencies),

        "std_latency_ms":
            statistics.stdev(latencies)
            if len(latencies) > 1 else 0.0,

        "min_latency_ms": min(latencies),

        "max_latency_ms": max(latencies),

        "p95_latency_ms":
            float(np.percentile(latencies, 95)),

        "estimated_fps": 1000 / mean_latency,

        "baseline_gpu_allocated_mib":
            baseline_memory / 1024**2,

        "peak_gpu_allocated_mib":
            peak_memory / 1024**2,

        "additional_peak_gpu_mib":
            (peak_memory - baseline_memory) / 1024**2,

        "peak_gpu_reserved_mib":
            torch.cuda.max_memory_reserved() / 1024**2,
    }

    return measurements, latencies


def run_model(
    model_name,
    indices,
    device,
    warmup,
    iterations,
):

    clear_gpu()

    print("\n" + "=" * 60)
    print("BENCHMARKING:", model_name)
    print("=" * 60)

    if model_name == "U-Net":

        model, epoch = load_unet(device)

        forward_function = unet_forward

    else:

        score_threshold, mask_threshold = (
            load_configuration()
        )

        model, epoch = load_instance_model(device)

        def forward_function(model, image):

            return forward_and_binary_mask(
                model,
                image,
                score_threshold,
                mask_threshold,
            )

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    images = load_images(
        indices,
        model_name,
        device,
    )

    measurements, latencies = benchmark(
        model=model,
        images=images,
        forward_function=forward_function,
        warmup=warmup,
        iterations=iterations,
    )

    result = {
        "model": model_name,
        "checkpoint_epoch": epoch,
        "total_parameters": parameters,
        **measurements,
    }

    print("\nRESULTS:", model_name)

    for key, value in result.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    del model
    del images

    clear_gpu()

    return result, latencies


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

        raise RuntimeError("CUDA is required.")

    if args.warmup < 0 or args.iterations < 1:

        raise ValueError("Invalid iteration counts.")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda")

    indices = select_test_indices()

    print("GPU:", torch.cuda.get_device_name(0))
    print("Precision: FP16 autocast")
    print("TEST indices:", indices)
    print("Warm-up iterations:", args.warmup)
    print("Timed iterations:", args.iterations)

    results = []
    latency_rows = []

    for model_name in ["U-Net", "Mask R-CNN"]:

        result, latencies = run_model(
            model_name,
            indices,
            device,
            args.warmup,
            args.iterations,
        )

        results.append(result)

        for step, latency in enumerate(latencies):

            latency_rows.append({
                "model": model_name,
                "iteration": step + 1,
                "original_test_index":
                    indices[step % len(indices)],
                "latency_ms": latency,
            })

    full_results = {
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "torchvision": torchvision.__version__,
        "precision": "FP16 autocast",
        "batch_size": 1,
        "warmup_iterations": args.warmup,
        "measured_iterations": args.iterations,
        "num_unique_test_images": len(indices),
        "original_test_indices": indices,
        "binary_output_resolution": [256, 256],
        "cuda_synchronization": True,
        "benchmark_order": ["U-Net", "Mask R-CNN"],

        "included_in_timing": [
            "Model forward pass",
            "Model internal processing",
            "Binary pet mask construction",
            "Output mask resizing when required",
        ],

        "excluded_from_timing": [
            "Image loading",
            "External image preprocessing",
            "CPU-to-GPU transfer",
            "Model loading",
            "File saving",
        ],

        "results": results,
    }

    if args.warmup == 50 and args.iterations == 300:

        run_name = "same_gpu_benchmark"

    else:

        run_name = "smoke_test"

    output_dir = OUTPUT_DIR / run_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (output_dir / "benchmark_results.json").open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(full_results, file, indent=4)

    with (output_dir / "benchmark_results.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    with (output_dir / "inference_latencies.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(latency_rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(latency_rows)

    print("\n" + "=" * 60)
    print("COMPARISON COMPLETE")
    print("=" * 60)

    for result in results:

        print(
            f"{result['model']}: "
            f"{result['mean_latency_ms']:.3f} ms | "
            f"P95: {result['p95_latency_ms']:.3f} ms | "
            f"FPS: {result['estimated_fps']:.2f} | "
            f"Peak memory: "
            f"{result['peak_gpu_allocated_mib']:.2f} MiB"
        )

    print("\nResults saved to:", output_dir)


if __name__ == "__main__":

    main()