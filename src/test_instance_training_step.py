
import time

import torch

from src.instance_dataset import PetInstanceDataset
from src.instance_model import build_instance_model


def main():

    torch.manual_seed(42)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))

    # 1. Load one valid TRAIN sample
    dataset = PetInstanceDataset(
        split="train",
        include_border=False,
        valid_only=True
    )

    image, target = dataset[0]

    images = [image.to(device)]

    targets = [
        {
            key: value.to(device)
            for key, value in target.items()
        }
    ]

    print("Input image:", image.shape)
    print("Target box:", target["boxes"])
    print("Target mask:", target["masks"].shape)

    # 2. Initialize COCO-pretrained Mask R-CNN
    model = build_instance_model(
        num_classes=2,
        min_size=320,
        max_size=512,
        trainable_backbone_layers=2
    ).to(device)

    # 3. Enable training mode
    model.train()

    # 4. Configure optimizer
    trainable_parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.SGD(
        trainable_parameters,
        lr=0.0005,
        momentum=0.9,
        weight_decay=0.0005
    )

    # 5. Enable mixed precision
    # Use a lower initial gradient scale
    # to reduce the risk of FP16 overflow
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=128.0
    )

    print("\nTraining configuration:")
    print("Learning rate: 0.0005")
    print("Optimizer: SGD")
    print("Mixed precision: Enabled")
    print("Initial gradient scale:", scaler.get_scale())

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start_time = time.perf_counter()

    # 6. Forward propagation
    print("\nRunning forward pass...")

    with torch.amp.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):

        loss_dict = model(images, targets)

        total_loss = sum(loss_dict.values())

    expected_losses = {
        "loss_classifier",
        "loss_box_reg",
        "loss_mask",
        "loss_objectness",
        "loss_rpn_box_reg"
    }

    assert set(loss_dict) == expected_losses

    if not torch.isfinite(total_loss):
        raise RuntimeError(
            "Non-finite training loss."
        )

    print("\nIndividual loss components:")

    for name, value in loss_dict.items():
        print(f"{name}: {value.item():.6f}")

    print(f"Total loss: {total_loss.item():.6f}")

    # 7. Backpropagation
    print("\nRunning backward pass...")

    scaler.scale(total_loss).backward()

    # Restore gradients to their original scale
    scaler.unscale_(optimizer)

    gradients = [
        p.grad for p in trainable_parameters
        if p.grad is not None
    ]

    assert len(gradients) > 0

    gradients_finite = all(
        torch.isfinite(g).all().item()
        for g in gradients
    )

    if not gradients_finite:

        raise RuntimeError(
            "Non-finite gradients detected "
            "with initial gradient scale 128."
        )

    print("Gradient tensors:", len(gradients))
    print("All gradients are finite.")

    # 8. Store predictor weights before updating
    predictor = (
        model.roi_heads.box_predictor.cls_score.weight
    )

    old_weights = predictor.detach().clone()

    # Update model parameters
    scaler.step(optimizer)
    scaler.update()

    # Verify that the optimizer changed the weights
    weight_change = (
        predictor.detach() - old_weights
    ).abs().max().item()

    assert weight_change > 0

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    # 9. Measure GPU memory consumption
    peak_allocated = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / 1024**2
    )

    gpu_total_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / 1024**2
    )

    print("\nTraining step results:")
    print(f"Maximum weight change: {weight_change:.8f}")
    print(f"Training step time: {elapsed:.3f} seconds")
    print(f"Peak GPU allocated: {peak_allocated:.2f} MiB")
    print(f"Peak GPU reserved: {peak_reserved:.2f} MiB")
    print(f"Total GPU memory: {gpu_total_memory:.2f} MiB")
    print("Final gradient scale:", scaler.get_scale())

    # Clear gradients before inference
    optimizer.zero_grad(set_to_none=True)

    del total_loss, loss_dict, gradients

    # 10. Test inference
    print("\nRunning inference...")

    model.eval()

    with torch.inference_mode():

        predictions = model(images)

    prediction = predictions[0]

    for name, value in prediction.items():

        print(
            name,
            "| Shape:",
            value.shape
        )

    print(
        "Number of detections:",
        len(prediction["boxes"])
    )

    print("\nTRAINING STEP TEST PASSED!")
    print("Forward pass: successful")
    print("Backward pass: successful")
    print("Weight update: successful")
    print("Inference: successful")


if __name__ == "__main__":
    main()
