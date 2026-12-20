
"""
Student 4 U-Net vs Student 5 Mask R-CNN
Milestone 2 — Oxford-IIIT Pet

Outputs:
    results/figures/instance_segmentation/
        unet_vs_maskrcnn_comparison.png
        unet_vs_maskrcnn_comparison.csv

Run:
    python -m src.compare_unet_maskrcnn
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from PIL import Image
from torchvision.datasets import OxfordIIITPet

from src.instance_model import build_instance_model


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# IMPORTANT:
# torchvision automatically appends "oxford-iiit-pet".
# Therefore pass the parent "data" directory.
DATA_ROOT = PROJECT_ROOT / "data"

UNET_DIR = (
    PROJECT_ROOT
    / "results"
    / "instance_segmentation"
    / "unet_comparison_masks"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "instance_segmentation"
    / "lr_001"
    / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "instance_segmentation"
)

TEST_INDICES = [0, 100, 500, 2000]

EVAL_SIZE = 256
MAX_INPUT_SIDE = 512

SCORE_THRESHOLD = 0.90
MASK_THRESHOLD = 0.30


# ============================================================
# RESIZING HELPERS
# ============================================================

def resize_input_image(image):
    """
    Externally limit the longest image side to 512 pixels.
    Preserve the original aspect ratio.
    """

    width, height = image.size

    longest = max(width, height)

    if longest <= MAX_INPUT_SIDE:
        return image

    scale = MAX_INPUT_SIDE / longest

    new_width = max(
        1,
        round(width * scale),
    )

    new_height = max(
        1,
        round(height * scale),
    )

    return image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )


def resize_binary_mask(mask):
    """
    Resize a boolean mask to 256x256 using nearest neighbor.
    """

    array = (
        np.asarray(mask).astype(np.uint8) * 255
    )

    pil_mask = Image.fromarray(array)

    pil_mask = pil_mask.resize(
        (EVAL_SIZE, EVAL_SIZE),
        Image.Resampling.NEAREST,
    )

    return np.asarray(pil_mask) > 0


def resize_trimap(trimap):
    """
    Resize the Oxford-IIIT Pet trimap without introducing
    new annotation values.
    """

    resized = trimap.resize(
        (EVAL_SIZE, EVAL_SIZE),
        Image.Resampling.NEAREST,
    )

    return np.asarray(resized)


# ============================================================
# GROUND-TRUTH HANDLING
# ============================================================

def get_ground_truth(trimap):
    """
    Oxford-IIIT Pet trimap values:

        1 = pet
        2 = background
        3 = border

    Border pixels are ignored when calculating Pet IoU.
    """

    trimap_256 = resize_trimap(trimap)

    unique_values = set(
        np.unique(trimap_256).tolist()
    )

    if not unique_values.issubset({1, 2, 3}):
        raise ValueError(
            "Unexpected trimap values: "
            f"{sorted(unique_values)}"
        )

    pet_mask = trimap_256 == 1
    border_mask = trimap_256 == 3
    valid_region = trimap_256 != 3

    return pet_mask, border_mask, valid_region


# ============================================================
# PET IOU
# ============================================================

def compute_pet_iou(
    prediction,
    ground_truth,
    valid_region,
):
    """
    Compute binary Pet IoU while ignoring border pixels.
    """

    prediction = np.asarray(
        prediction,
        dtype=bool,
    )

    ground_truth = np.asarray(
        ground_truth,
        dtype=bool,
    )

    valid_region = np.asarray(
        valid_region,
        dtype=bool,
    )

    expected = (EVAL_SIZE, EVAL_SIZE)

    for name, array in [
        ("prediction", prediction),
        ("ground truth", ground_truth),
        ("valid region", valid_region),
    ]:
        if array.shape != expected:
            raise ValueError(
                f"{name} has shape {array.shape}; "
                f"expected {expected}"
            )

    pred_valid = prediction & valid_region
    gt_valid = ground_truth & valid_region

    intersection = int(
        np.logical_and(
            pred_valid,
            gt_valid,
        ).sum()
    )

    union = int(
        np.logical_or(
            pred_valid,
            gt_valid,
        ).sum()
    )

    if union == 0:
        iou = float("nan")
    else:
        iou = intersection / union

    return iou, intersection, union


# ============================================================
# STUDENT 4 U-NET
# ============================================================

def load_unet_prediction(test_index):
    """
    Read the binary mask exported by Student 4.

    Expected:
        unet_test_0.png
        unet_test_100.png
        unet_test_500.png
        unet_test_2000.png
    """

    path = (
        UNET_DIR
        / f"unet_test_{test_index}.png"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing Student 4 mask: {path}"
        )

    with Image.open(path) as image:
        mask = np.asarray(
            image.convert("L")
        ).copy()

    if mask.shape != (EVAL_SIZE, EVAL_SIZE):
        raise ValueError(
            f"U-Net mask for TEST {test_index} "
            f"has shape {mask.shape}; "
            "expected (256, 256)"
        )

    return mask > 0


# ============================================================
# STUDENT 5 MASK R-CNN
# ============================================================

def load_maskrcnn(device):
    """
    Restore the selected epoch-7 Mask R-CNN model.
    """

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            "Mask R-CNN checkpoint not found:\n"
            f"{CHECKPOINT_PATH}"
        )

    print("Building Mask R-CNN...")

    model = build_instance_model(
        num_classes=2,
        min_size=320,
        max_size=512,
        trainable_backbone_layers=2,
    )

    print("Loading epoch-7 checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Expected a dictionary checkpoint."
        )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif "model" in checkpoint:
        state_dict = checkpoint["model"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        # Support a checkpoint saved directly
        # as a PyTorch state dictionary.
        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(device)
    model.eval()

    print("Mask R-CNN loaded successfully.")

    return model


def predict_maskrcnn(
    model,
    image,
    device,
):
    """
    Run FP32 Mask R-CNN inference.

    Detection threshold: 0.90
    Mask probability threshold: 0.30

    Combine retained pet instance masks into
    one binary pet region for comparison with U-Net.
    """

    image = resize_input_image(image)

    image_array = np.asarray(
        image.convert("RGB"),
        dtype=np.float32,
    ) / 255.0

    image_tensor = torch.from_numpy(
        image_array.transpose(2, 0, 1).copy()
    ).to(device)

    with torch.inference_mode():
        prediction = model(
            [image_tensor]
        )[0]

    scores = prediction["scores"]
    labels = prediction["labels"]
    masks = prediction["masks"]

    keep = (
        (scores >= SCORE_THRESHOLD)
        & (labels == 1)
    )

    selected_masks = masks[keep]

    height = image_tensor.shape[1]
    width = image_tensor.shape[2]

    if selected_masks.shape[0] == 0:
        combined = np.zeros(
            (height, width),
            dtype=bool,
        )

    else:
        combined = (
            selected_masks[:, 0]
            >= MASK_THRESHOLD
        ).any(dim=0)

        combined = (
            combined.cpu().numpy()
        )

    return resize_binary_mask(combined)


# ============================================================
# PLOTTING
# ============================================================

def display_comparison(
    axes,
    row,
    test_index,
    original_image,
    ground_truth,
    border,
    unet_prediction,
    maskrcnn_prediction,
    unet_iou,
    maskrcnn_iou,
):
    """
    Four columns:
        Original | Ground Truth | U-Net | Mask R-CNN
    """

    original_image = original_image.resize(
        (EVAL_SIZE, EVAL_SIZE),
        Image.Resampling.BILINEAR,
    )

    # Original
    axes[row, 0].imshow(
        original_image
    )

    # Ground truth:
    # white = pet
    # black = background
    # gold = ignored border
    ground_truth_rgb = np.zeros(
        (EVAL_SIZE, EVAL_SIZE, 3),
        dtype=np.float32,
    )

    ground_truth_rgb[ground_truth] = [
        1.0, 1.0, 1.0
    ]

    ground_truth_rgb[border] = [
        1.0, 0.72, 0.20
    ]

    axes[row, 1].imshow(
        ground_truth_rgb
    )

    # U-Net
    axes[row, 2].imshow(
        unet_prediction,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    # Mask R-CNN
    axes[row, 3].imshow(
        maskrcnn_prediction,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[row, 0].set_ylabel(
        f"TEST {test_index}",
        fontsize=11,
        fontweight="bold",
    )

    axes[row, 2].set_xlabel(
        f"Pet IoU: {unet_iou:.2%}",
        fontsize=10,
    )

    axes[row, 3].set_xlabel(
        f"Pet IoU: {maskrcnn_iou:.2%}",
        fontsize=10,
    )

    for column in range(4):
        ax = axes[row, column]

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("U-NET VS MASK R-CNN")
    print("=" * 60)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)
    print("Dataset root:", DATA_ROOT)
    print("U-Net masks:", UNET_DIR)
    print("Checkpoint:", CHECKPOINT_PATH)

    # --------------------------------------------------------
    # VERIFY INPUT FILES
    # --------------------------------------------------------

    if not (
        DATA_ROOT / "oxford-iiit-pet"
    ).exists():
        raise FileNotFoundError(
            "Oxford-IIIT Pet dataset folder not found:\n"
            f"{DATA_ROOT / 'oxford-iiit-pet'}"
        )

    for index in TEST_INDICES:
        mask_path = (
            UNET_DIR
            / f"unet_test_{index}.png"
        )

        if not mask_path.is_file():
            raise FileNotFoundError(
                f"Missing U-Net mask: {mask_path}"
            )

    # --------------------------------------------------------
    # LOAD DATASET — CORRECTED ROOT PATH
    # --------------------------------------------------------

    dataset = OxfordIIITPet(
        root=str(DATA_ROOT),
        split="test",
        target_types="segmentation",
        download=False,
    )

    print(
        "Official TEST images:",
        len(dataset),
    )

    if len(dataset) != 3669:
        raise RuntimeError(
            "Expected 3669 original TEST images, "
            f"but found {len(dataset)}."
        )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model = load_maskrcnn(
        device
    )

    # --------------------------------------------------------
    # FIGURE
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        nrows=len(TEST_INDICES),
        ncols=4,
        figsize=(16, 16),
        squeeze=False,
    )

    column_titles = [
        "Original Image",
        "Ground Truth",
        "Student 4: U-Net",
        "Student 5: Mask R-CNN",
    ]

    for column, title in enumerate(
        column_titles
    ):
        axes[0, column].set_title(
            title,
            fontsize=12,
            fontweight="bold",
            pad=12,
        )

    rows = []

    # --------------------------------------------------------
    # PROCESS EXAMPLES
    # --------------------------------------------------------

    for row_index, test_index in enumerate(
        TEST_INDICES
    ):
        print()
        print(
            f"Processing TEST index {test_index}"
        )

        original_image, trimap = dataset[
            test_index
        ]

        gt_pet, gt_border, valid_pixels = (
            get_ground_truth(trimap)
        )

        unet_prediction = load_unet_prediction(
            test_index
        )

        maskrcnn_prediction = predict_maskrcnn(
            model,
            original_image,
            device,
        )

        unet_iou, unet_intersection, unet_union = (
            compute_pet_iou(
                unet_prediction,
                gt_pet,
                valid_pixels,
            )
        )

        maskrcnn_iou, maskrcnn_intersection, maskrcnn_union = (
            compute_pet_iou(
                maskrcnn_prediction,
                gt_pet,
                valid_pixels,
            )
        )

        print(
            f"U-Net Pet IoU: "
            f"{unet_iou:.4%}"
        )

        print(
            f"Mask R-CNN Pet IoU: "
            f"{maskrcnn_iou:.4%}"
        )

        rows.append({
            "test_index": test_index,
            "unet_pet_iou": unet_iou,
            "maskrcnn_pet_iou": maskrcnn_iou,
            "unet_intersection": unet_intersection,
            "unet_union": unet_union,
            "maskrcnn_intersection": maskrcnn_intersection,
            "maskrcnn_union": maskrcnn_union,
        })

        display_comparison(
            axes=axes,
            row=row_index,
            test_index=test_index,
            original_image=original_image,
            ground_truth=gt_pet,
            border=gt_border,
            unet_prediction=unet_prediction,
            maskrcnn_prediction=maskrcnn_prediction,
            unet_iou=unet_iou,
            maskrcnn_iou=maskrcnn_iou,
        )

    # --------------------------------------------------------
    # LAYOUT
    # --------------------------------------------------------

    fig.suptitle(
        "U-Net vs Mask R-CNN — "
        "Identical Oxford-IIIT Pet TEST Images",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )

    fig.text(
        0.5,
        0.008,
        "Gold indicates ignored trimap border pixels. "
        "IoU excludes these pixels. "
        "Mask R-CNN: FP32, score >= 0.90, mask >= 0.30.",
        ha="center",
        fontsize=9,
        color="#475569",
    )

    fig.tight_layout(
        rect=(0, 0.025, 1, 0.975),
        h_pad=2.0,
        w_pad=1.0,
    )

    # --------------------------------------------------------
    # SAVE FIGURE
    # --------------------------------------------------------

    figure_path = (
        OUTPUT_DIR
        / "unet_vs_maskrcnn_comparison.png"
    )

    fig.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # SAVE PER-IMAGE METRICS
    # --------------------------------------------------------

    csv_path = (
        OUTPUT_DIR
        / "unet_vs_maskrcnn_comparison.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("=" * 60)
    print("COMPARISON COMPLETED")
    print("=" * 60)

    print("Figure:", figure_path)
    print("CSV:", csv_path)

    print()
    print("Per-image results:")

    for result in rows:
        print(
            f"TEST {result['test_index']}: "
            f"U-Net={result['unet_pet_iou']:.4%}, "
            f"Mask R-CNN={result['maskrcnn_pet_iou']:.4%}"
        )


if __name__ == "__main__":
    main()
