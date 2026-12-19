
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.instance_dataset import PetInstanceDataset, collate_fn
from src.instance_model import build_instance_model, count_parameters
from src.instance_evaluation import evaluate_instance


CHECKPOINT_PATH = Path(
    "results/instance_segmentation/lr_001/best_model.pth"
)

OUTPUT_PATH = Path(
    "results/instance_segmentation/lr_001/"
    "test_valid_annotation_ap.json"
)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this evaluation."
        )

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    device = torch.device("cuda")

    print("=" * 60)
    print("FINAL MASK R-CNN TEST AP EVALUATION")
    print("=" * 60)
    print("Device:", torch.cuda.get_device_name(0))
    print("Checkpoint:", CHECKPOINT_PATH)

    # Use only images whose annotations contain
    # at least one genuine pet foreground pixel.
    dataset = PetInstanceDataset(
        split="test",
        include_border=False,
        valid_only=True,
    )

    if len(dataset) != 3662:
        raise RuntimeError(
            f"Expected 3662 images, got {len(dataset)}"
        )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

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

    checkpoint_epoch = int(checkpoint["epoch"])

    if checkpoint_epoch != 7:
        raise RuntimeError(
            f"Expected epoch 7, got {checkpoint_epoch}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    total, trainable, frozen = count_parameters(model)

    print("Selected checkpoint epoch:", checkpoint_epoch)
    print("TEST images:", len(dataset))
    print("Total parameters:", total)
    print("Trainable parameters:", trainable)
    print("Frozen parameters:", frozen)
    print("Evaluation max side: 512 pixels")
    print("Mask binarization threshold: 0.5")
    print("AP confidence handling: ranked detections")
    print()

    # Reuse exactly the same evaluator that
    # measured validation AP during training.
    metrics = evaluate_instance(
        model=model,
        loader=loader,
        device=device,
        mask_threshold=0.5,
        max_side=512,
    )

    result = {
        "model": "Mask R-CNN ResNet-50 FPN",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint_epoch,
        "selected_learning_rate": 0.001,
        "checkpoint_selection": "VAL Mask AP50:95",
        "split": "test",
        "evaluation_subset": "valid_foreground_annotations",
        "images_expected": 3662,
        "original_test_images": 3669,
        "annotation_exclusions": 7,
        "evaluation_max_side": 512,
        "mask_threshold": 0.5,
        "metrics": metrics,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(result, file, indent=4)

    print("\n" + "=" * 60)
    print("TEST INSTANCE AP RESULTS")
    print("=" * 60)

    for name in (
        "box_ap50",
        "box_ap50_95",
        "mask_ap50",
        "mask_ap50_95",
    ):
        print(f"{name}: {metrics[name]:.6f}")

    print(
        "Inference time (ms/image):",
        f"{metrics['inference_ms_per_image']:.2f}",
    )
    print("Images:", metrics["images_evaluated"])
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
