import torch
import segmentation_models_pytorch as smp


def build_model(pretrained=True):
    """
    Build a U-Net semantic segmentation model
    with a ResNet-34 encoder.
    """

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=3,
        activation=None
    )

    return model


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    model = build_model().to(device)
    model.eval()

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Test using two artificial RGB images
    dummy_input = torch.randn(
        2, 3, 256, 256
    ).to(device)

    with torch.inference_mode():
        output = model(dummy_input)

    prediction = torch.argmax(output, dim=1)

    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Prediction shape: {prediction.shape}")

    assert output.shape == (2, 3, 256, 256)
    assert prediction.shape == (2, 256, 256)

    print("\nModel verification passed successfully!")


if __name__ == "__main__":
    main()