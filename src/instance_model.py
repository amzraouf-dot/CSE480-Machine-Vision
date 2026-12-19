
import torch

from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights
)

from torchvision.models.detection.faster_rcnn import (
    FastRCNNPredictor
)

from torchvision.models.detection.mask_rcnn import (
    MaskRCNNPredictor
)


def build_instance_model(
    num_classes=2,
    min_size=320,
    max_size=512,
    trainable_backbone_layers=2
):

    # Load COCO-pretrained Mask R-CNN
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT

    model = maskrcnn_resnet50_fpn(
        weights=weights,
        min_size=min_size,
        max_size=max_size,
        trainable_backbone_layers=trainable_backbone_layers
    )

    # Replace the classification and box regression predictor
    box_in_features = (
        model.roi_heads.box_predictor.cls_score.in_features
    )

    model.roi_heads.box_predictor = FastRCNNPredictor(
        box_in_features,
        num_classes
    )

    # Replace the mask predictor
    mask_in_channels = (
        model.roi_heads.mask_predictor.conv5_mask.in_channels
    )

    hidden_layer = 256

    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        mask_in_channels,
        hidden_layer,
        num_classes
    )

    return model


def count_parameters(model):

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen = total - trainable

    return total, trainable, frozen


if __name__ == "__main__":

    torch.manual_seed(42)

    print("BUILDING MASK R-CNN MODEL")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_instance_model()

    model = model.to(device)

    total, trainable, frozen = count_parameters(model)

    print("\nModel configuration:")
    print("Architecture: Mask R-CNN ResNet-50 FPN")
    print("Pretrained weights: COCO")
    print("Device:", device)
    print("Classes: 2")
    print("Minimum resize:", model.transform.min_size)
    print("Maximum resize:", model.transform.max_size)

    print("\nParameter statistics:")
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Frozen parameters: {frozen:,}")
    print(f"Trainable percentage: {100 * trainable / total:.2f}%")

    print("\nBox predictor:")
    print(model.roi_heads.box_predictor)

    print("\nMask predictor:")
    print(model.roi_heads.mask_predictor)

    if device.type == "cuda":

        allocated = torch.cuda.memory_allocated() / 1024**2

        print(f"\nGPU memory allocated: {allocated:.2f} MiB")

    print("\nModel initialized successfully!")
