import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from torch.utils.data import DataLoader
from matplotlib.patches import Patch
from tqdm import tqdm

from src.semantic_dataset import SemanticPetDataset
from src.semantic_model import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "semantic_segmentation"
)

OUTPUT_DIR = RESULTS_DIR / "test_evaluation"

FIGURES_DIR = OUTPUT_DIR / "figures"

CHECKPOINT_PATH = (
    RESULTS_DIR / "tune_lr_low" / "best_model.pth"
)

CLASS_NAMES = ["Pet", "Background", "Border"]

COLORS = np.array([
    [46, 204, 113],
    [32, 32, 32],
    [231, 76, 60]
], dtype=np.uint8)

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def denormalize(image):

    image = image.cpu().numpy().transpose(1, 2, 0)

    image = image * STD + MEAN

    return np.clip(image, 0, 1)


def colorize(mask):

    return COLORS[mask]


def calculate_image_miou(prediction, target):

    scores = []

    for class_id in range(3):

        pred_class = prediction == class_id
        true_class = target == class_id

        intersection = np.logical_and(
            pred_class, true_class
        ).sum()

        union = np.logical_or(
            pred_class, true_class
        ).sum()

        if union > 0:
            scores.append(intersection / union)

    return float(np.mean(scores))


def save_figure(fig, filename):

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


def visualize_samples(
    dataset,
    model,
    device,
    indices,
    title,
    filename
):

    fig, axes = plt.subplots(
        len(indices),
        4,
        figsize=(12, 3 * len(indices))
    )

    for row, index in enumerate(indices):

        image, target = dataset[int(index)]

        with torch.inference_mode():

            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda"
            ):

                output = model(
                    image.unsqueeze(0).to(device)
                )

            prediction = (
                output.argmax(dim=1)
                .squeeze(0)
                .cpu()
                .numpy()
            )

        original = denormalize(image)

        target = target.numpy()

        score = calculate_image_miou(
            prediction, target
        )

        error = prediction != target

        axes[row, 0].imshow(original)

        axes[row, 0].set_title(
            f"Image {index}"
        )

        axes[row, 1].imshow(colorize(target))
        axes[row, 1].set_title("Ground Truth")

        axes[row, 2].imshow(colorize(prediction))

        axes[row, 2].set_title(
            f"Prediction (mIoU={score:.2%})"
        )

        axes[row, 3].imshow(
            error,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[row, 3].set_title("Error Map")

        for ax in axes[row]:
            ax.axis("off")

    legend = [
        Patch(
            facecolor=COLORS[i] / 255,
            label=CLASS_NAMES[i]
        )
        for i in range(3)
    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=3
    )

    fig.suptitle(title, fontsize=16)

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.97]
    )

    save_figure(fig, filename)


def main():

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    dataset = SemanticPetDataset("test")

    model = build_model(
        pretrained=False
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda"
    )

    # Calculate per-image mIoU for error analysis

    scores = []

    with torch.inference_mode():

        for images, masks in tqdm(
            loader,
            desc="Analyzing TEST predictions"
        ):

            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda"
            ):

                outputs = model(images.to(device))

            predictions = (
                outputs.argmax(dim=1)
                .cpu()
                .numpy()
            )

            targets = masks.numpy()

            for prediction, target in zip(
                predictions, targets
            ):

                scores.append(
                    calculate_image_miou(
                        prediction,
                        target
                    )
                )

    scores = np.array(scores)

    assert len(scores) == len(dataset)

    pd.DataFrame({
        "test_subset_index": np.arange(len(scores)),
        "image_miou": scores
    }).to_csv(
        OUTPUT_DIR / "per_image_metrics.csv",
        index=False
    )

    # Fixed random examples

    rng = np.random.default_rng(42)

    random_indices = rng.choice(
        len(dataset),
        size=5,
        replace=False
    )

    # Best and worst predictions

    best_indices = np.argsort(scores)[-5:][::-1]

    worst_indices = np.argsort(scores)[:5]

    visualize_samples(
        dataset,
        model,
        device,
        random_indices,
        "Random TEST Segmentation Predictions",
        "07_random_predictions.png"
    )

    visualize_samples(
        dataset,
        model,
        device,
        best_indices,
        "Best TEST Segmentation Predictions",
        "08_best_predictions.png"
    )

    visualize_samples(
        dataset,
        model,
        device,
        worst_indices,
        "Worst TEST Segmentation Predictions",
        "09_worst_predictions.png"
    )

    # Normalized confusion matrix

    confusion = pd.read_csv(
        OUTPUT_DIR / "confusion_matrix.csv",
        index_col=0
    ).to_numpy(dtype=float)

    normalized = (
        confusion / confusion.sum(
            axis=1,
            keepdims=True
        )
    ) * 100

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=100
    )

    for i in range(3):

        for j in range(3):

            value = normalized[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}%",
                ha="center",
                va="center",
                color="white" if value > 50 else "black"
            )

    ax.set_xticks(range(3), CLASS_NAMES)
    ax.set_yticks(range(3), CLASS_NAMES)

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")

    ax.set_title(
        "Normalized TEST Confusion Matrix"
    )

    fig.colorbar(im, ax=ax)

    fig.tight_layout()

    save_figure(
        fig,
        "10_confusion_matrix.png"
    )

    # Validation versus TEST comparison

    comparison = pd.read_csv(
        RESULTS_DIR / "hyperparameter_comparison.csv"
    )

    val = comparison.loc[
        comparison["experiment"] == "tune_lr_low"
    ].iloc[0]

    with open(
        OUTPUT_DIR / "test_metrics.json"
    ) as f:

        test = json.load(f)

    metrics = [
        "mean_iou",
        "pet_iou",
        "background_iou",
        "border_iou",
        "pixel_accuracy"
    ]

    labels = [
        "Mean IoU",
        "Pet IoU",
        "Background IoU",
        "Border IoU",
        "Pixel Accuracy"
    ]

    val_values = [
        val[f"val_{metric}"] * 100
        for metric in metrics
    ]

    test_values = [
        test[metric] * 100
        for metric in metrics
    ]

    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(11, 6))

    bars1 = ax.bar(
        x - 0.18,
        val_values,
        0.36,
        label="VAL"
    )

    bars2 = ax.bar(
        x + 0.18,
        test_values,
        0.36,
        label="TEST"
    )

    ax.bar_label(
        bars1,
        fmt="%.2f",
        padding=3,
        fontsize=9
    )

    ax.bar_label(
        bars2,
        fmt="%.2f",
        padding=3,
        fontsize=9
    )

    ax.set_xticks(x, labels)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")

    ax.set_title(
        "Selected U-Net: Validation vs TEST Performance"
    )

    ax.legend()

    fig.tight_layout()

    save_figure(
        fig,
        "11_val_test_comparison.png"
    )

    print("\nAll TEST visualizations generated!")
    print(f"Output directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()