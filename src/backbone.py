
from pathlib import Path
import argparse

import numpy as np
import torch
import timm

from torch.utils.data import DataLoader
from torchvision import transforms

from src.dataset import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = PROJECT_ROOT / "features" / "backbone"

MODEL_NAME = "swin_tiny_patch4_window7_224.ms_in1k"


def get_transform():
    """Prepare an image for the pretrained transformer."""

    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def load_backbone(device):
    """Load and freeze the pretrained Swin-Tiny model."""

    print("Loading pretrained Swin-Tiny...")

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=0
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    model = model.to(device)
    model.eval()

    return model


@torch.inference_mode()
def extract_features(model, dataset, device, batch_size=8):
    """Extract one feature vector for each image."""

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    feature_batches = []
    label_batches = []

    for batch_number, (images, labels) in enumerate(loader):
        images = images.to(device)

        features = model(images)

        feature_batches.append(
            features.cpu().numpy()
        )

        label_batches.append(
            labels.numpy()
        )

        if (batch_number + 1) % 10 == 0:
            print(
                f"Processed "
                f"{(batch_number + 1) * batch_size} images"
            )

    X = np.concatenate(feature_batches, axis=0)
    y = np.concatenate(label_batches, axis=0)

    return X.astype(np.float32), y


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    dataset = load_dataset(
        split=args.split,
        transform=get_transform()
    )

    if args.limit is not None:
        dataset = torch.utils.data.Subset(
            dataset,
            range(min(args.limit, len(dataset)))
        )

    print(f"Images to process: {len(dataset)}")

    model = load_backbone(device)

    X, y = extract_features(
        model,
        dataset,
        device,
        batch_size=args.batch_size
    )

    print("Feature matrix shape:", X.shape)
    print("Labels shape:", y.shape)

    assert X.shape[0] == len(dataset)
    assert X.shape[1] == 768
    assert np.isfinite(X).all()

    # Preview runs should not overwrite final feature files.
    if args.limit is not None:
        print("Preview completed; no files saved.")
        return

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    np.save(
        FEATURE_DIR / f"X_{args.split}.npy",
        X
    )

    np.save(
        FEATURE_DIR / f"y_{args.split}.npy",
        y
    )

    print("Features saved successfully!")


if __name__ == "__main__":
    main()
