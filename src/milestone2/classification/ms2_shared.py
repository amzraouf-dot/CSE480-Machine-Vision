"""CSE480 MS2 shared image-classification baseline (Students 1, 2, 3)."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# Must be set before CUDA initializes to support deterministic CUDA operations.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from torchvision.transforms import InterpolationMode

SEED = 42
NUM_CLASSES = 37
IMAGE_SIZE = 224
BATCH_SIZE = 16
MAX_EPOCHS = 20
PATIENCE = 5
LR = 1e-4
WEIGHT_DECAY = 1e-4
MIN_LR = 1e-6
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SPLIT_SIZES = {"train": 2944, "val": 736, "test": 3669}
MODELS = ("resnet50", "swin_tiny", "convnext_tiny")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def train_transform():
    # The order is part of the team baseline; do not modify per model.
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE),
                          interpolation=InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10,
                                  interpolation=InterpolationMode.BILINEAR,
                                  fill=0),
        transforms.ColorJitter(brightness=0.1, contrast=0.1,
                               saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE),
                          interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def build_loaders(data_root: str | Path = "data", split_root: str | Path = "splits",
                  download: bool = False):
    """Reuse exact MS1 indices; no re-stratification or new splits."""
    data_root, split_root = Path(data_root), Path(split_root)
    train_idx = np.load(split_root / "train_indices.npy")
    val_idx = np.load(split_root / "val_indices.npy")
    test_idx = np.load(split_root / "test_indices.npy")
    assert len(train_idx) == 2944 and len(val_idx) == 736 and len(test_idx) == 3669
    assert set(map(int, train_idx)).isdisjoint(set(map(int, val_idx)))
    assert set(map(int, np.concatenate((train_idx, val_idx)))) == set(range(3680)), \
        "TRAIN and VAL must cover official trainval exactly."
    assert sorted(map(int, test_idx)) == list(range(3669))

    # Use separate dataset instances for different transforms; same ordering.
    ds_train = datasets.OxfordIIITPet(root=data_root, split="trainval",
                                     target_types="category", transform=train_transform(),
                                     download=download)
    ds_val = datasets.OxfordIIITPet(root=data_root, split="trainval",
                                   target_types="category", transform=eval_transform(),
                                   download=download)
    ds_test = datasets.OxfordIIITPet(root=data_root, split="test",
                                    target_types="category", transform=eval_transform(),
                                    download=download)
    assert len(ds_train) == 3680 and len(ds_val) == 3680 and len(ds_test) == 3669

    g = torch.Generator()
    g.manual_seed(SEED)
    common = dict(batch_size=BATCH_SIZE, num_workers=0, drop_last=False,
                  pin_memory=torch.cuda.is_available())
    loaders = {
        "train": DataLoader(Subset(ds_train, train_idx.tolist()), shuffle=True,
                            generator=g, **common),
        "val": DataLoader(Subset(ds_val, val_idx.tolist()), shuffle=False, **common),
        "test": DataLoader(Subset(ds_test, test_idx.tolist()), shuffle=False, **common),
    }
    return loaders


def create_model(name: str, pretrained: bool = True) -> nn.Module:
    """Torchvision ImageNet-1K V1 weights; replace the final layer with 37 logits."""
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    elif name == "swin_tiny":
        weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.swin_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    elif name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.convnext_tiny(weights=weights)
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, NUM_CLASSES)
    else:
        raise ValueError(f"Unsupported model {name!r}; choose from {MODELS}")
    for param in model.parameters():
        param.requires_grad_(True)
    return model


def macro_f1(pred: np.ndarray, truth: np.ndarray, classes: int = NUM_CLASSES) -> float:
    """Unweighted mean F1 across all 37 classes; absent classes count as zero."""
    f1 = []
    for cls in range(classes):
        tp = int(np.sum((pred == cls) & (truth == cls)))
        fp = int(np.sum((pred == cls) & (truth != cls)))
        fn = int(np.sum((pred != cls) & (truth == cls)))
        denom = 2 * tp + fp + fn
        f1.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1))


def count_params(model: nn.Module) -> tuple[int, int]:
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


def sync_if_cuda(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
