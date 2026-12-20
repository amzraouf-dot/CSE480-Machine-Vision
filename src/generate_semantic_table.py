import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SEMANTIC = ROOT / "results/semantic_segmentation"

SELECTED = SEMANTIC / "tune_lr_low"

OUTPUT = SEMANTIC / "report_tables"

OUTPUT.mkdir(parents=True, exist_ok=True)


def read_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():

    config = read_json(
        SELECTED / "config.json"
    )

    summary = read_json(
        SELECTED / "training_summary.json"
    )

    test = read_json(
        SEMANTIC / "test_evaluation/test_metrics.json"
    )

    history = pd.read_csv(
        SELECTED / "training_history.csv"
    )

    benchmark = pd.read_csv(
        ROOT
        / "results/segmentation_comparison"
        / "same_gpu_benchmark/benchmark_results.csv"
    )

    best_epoch = summary["best_epoch"]

    assert best_epoch == 20
    assert test["checkpoint_epoch"] == best_epoch
    assert test["num_images"] == 3669

    selected_rows = history.loc[
        history["epoch"] == best_epoch
    ]

    assert len(selected_rows) == 1

    val = selected_rows.iloc[0]

    unet = benchmark.loc[
        benchmark["model"] == "U-Net"
    ].iloc[0]

    metrics = [
        {
            "Metric": "Number of images",
            "VAL": 736,
            "TEST": test["num_images"],
        }
    ]

    metric_names = {
        "pet_iou": "Pet IoU (%)",
        "background_iou": "Background IoU (%)",
        "border_iou": "Border IoU (%)",
        "mean_iou": "Mean IoU (%)",
        "pixel_accuracy": "Pixel accuracy (%)",
    }

    for key, label in metric_names.items():

        metrics.append({
            "Metric": label,
            "VAL": val[f"val_{key}"] * 100,
            "TEST": test[key] * 100,
        })

    metrics.append({
        "Metric": "Cross-entropy loss",
        "VAL": val["val_loss"],
        "TEST": test["loss"],
    })

    performance = pd.DataFrame(metrics)

    performance.to_csv(
        OUTPUT / "table_2_2_semantic_performance.csv",
        index=False,
        float_format="%.8f",
    )

    cost = pd.DataFrame([
        {
            "Metric": "Total parameters",
            "Value": int(unet["total_parameters"]),
        },
        {
            "Metric": "Selected training time (minutes)",
            "Value": summary["total_training_seconds"] / 60,
        },
        {
            "Metric": "Full TEST evaluation time (seconds)",
            "Value": test["evaluation_time_seconds"],
        },
        {
            "Metric": "Same-GPU mean latency (ms)",
            "Value": unet["mean_latency_ms"],
        },
        {
            "Metric": "Same-GPU median latency (ms)",
            "Value": unet["median_latency_ms"],
        },
        {
            "Metric": "Same-GPU P95 latency (ms)",
            "Value": unet["p95_latency_ms"],
        },
        {
            "Metric": "Same-GPU estimated FPS",
            "Value": unet["estimated_fps"],
        },
        {
            "Metric": "Peak allocated GPU memory (MiB)",
            "Value": unet["peak_gpu_allocated_mib"],
        },
    ])

    cost.to_csv(
        OUTPUT / "table_2_2_computational_cost.csv",
        index=False,
        float_format="%.8f",
    )

    final_config = {
        **config,
        "architecture": "U-Net",
        "encoder": "ResNet-34",
        "encoder_initialization": "ImageNet",
        "input_resolution": [256, 256],
        "num_classes": 3,
        "best_epoch": best_epoch,
        "executed_epochs": int(history["epoch"].max()),
        "train_images": 2944,
        "val_images": 736,
        "test_images": 3669,
        "total_parameters": int(unet["total_parameters"]),
    }

    with (
        OUTPUT / "final_model_configuration.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(final_config, file, indent=4)

    print("\nTABLE 2.2: SEMANTIC SEGMENTATION")
    print(performance.to_string(index=False))

    print("\nCOMPUTATIONAL COST")
    print(cost.to_string(index=False))

    print("\nFINAL MODEL CONFIGURATION")
    print(json.dumps(final_config, indent=4))

    print("\nFiles saved to:", OUTPUT)


if __name__ == "__main__":

    main()