"""Train ONE of the three MS2 classifiers. Uses TRAIN/VAL only: never TEST."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ms2_shared import (
    SEED, MAX_EPOCHS, PATIENCE, LR, WEIGHT_DECAY, MIN_LR,
    MODELS, BATCH_SIZE, build_loaders, count_params, create_model,
    macro_f1, set_seed, sync_if_cuda,
)


def evaluate(model, loader, loss_fn, device, time_forward=False):
    model.eval()
    losses, labels, predictions = 0.0, [], []
    forward_seconds, count = 0.0, 0
    with torch.inference_mode():
        for images, y in loader:
            images = images.to(device)
            y = y.to(device)
            sync_if_cuda(device)
            tic = time.perf_counter()
            logits = model(images)
            sync_if_cuda(device)
            forward_seconds += time.perf_counter() - tic
            losses += float(loss_fn(logits, y).item()) * len(y)
            count += len(y)
            predictions.append(logits.argmax(1).cpu().numpy())
            labels.append(y.cpu().numpy())
    pred = np.concatenate(predictions)
    truth = np.concatenate(labels)
    assert len(truth) == len(loader.dataset)
    return {
        "loss": losses / count,
        "accuracy": float(np.mean(pred == truth)),
        "macro_f1": macro_f1(pred, truth),
        "inference_ms_per_image": (1000 * forward_seconds / count) if time_forward else None,
        "pred": pred,
        "truth": truth,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--split-root", default="splits")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    set_seed(SEED)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA selected but unavailable")
    device = torch.device("cuda" if (args.device == "cuda" or
                                    (args.device == "auto" and torch.cuda.is_available()))
                          else "cpu")
    print(f"Training {args.model} on {device} | FP32 | batch={BATCH_SIZE}", flush=True)

    loaders = build_loaders(args.data_root, args.split_root, args.download)
    model = create_model(args.model).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                  weight_decay=WEIGHT_DECAY,
                                  betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=MIN_LR)

    out = Path("results") / "ms2" / "classification" / args.model
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "best_weights.pt"
    history = []
    best_acc = -1.0
    best_epoch = 0
    stale = 0
    t0 = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        correct = seen = 0
        epoch_lr = optimizer.param_groups[0]["lr"]
        for images, labels in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += int((logits.argmax(1) == labels).sum().item())
            seen += len(labels)

        val = evaluate(model, loaders["val"], loss_fn, device)
        row = {
            "epoch": epoch,
            "lr": epoch_lr,
            "train_loss": total_loss / seen,
            "train_accuracy": correct / seen,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
        }
        history.append(row)
        print(f"epoch {epoch:02d} | train {row['train_accuracy']:.2%} | "
              f"VAL {row['val_accuracy']:.2%} | VAL F1 {row['val_macro_f1']:.2%} | "
              f"lr {epoch_lr:.2e}", flush=True)

        # Strict improvement: on ties retain earliest checkpoint.
        if val["accuracy"] > best_acc:
            best_acc, best_epoch, stale = val["accuracy"], epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            stale += 1

        scheduler.step()  # Exactly once per completed training epoch.
        if stale >= PATIENCE:
            print(f"Early stopping after {epoch} epochs (best epoch {best_epoch})")
            break

    sync_if_cuda(device)
    elapsed_s = time.perf_counter() - t0

    # Re-load selected checkpoint before reporting FINAL VAL measurements.
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    best_val = evaluate(model, loaders["val"], loss_fn, device, time_forward=True)
    np.save(out / "val_predictions.npy", best_val["pred"])
    np.save(out / "val_labels.npy", best_val["truth"])

    with (out / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    total, trainable = count_params(model)
    summary = {
        "model": args.model,
        "weights": "torchvision ImageNet-1K V1",
        "num_classes": 37,
        "seed": SEED,
        "device": str(device),
        "precision": "FP32",
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_val_accuracy": best_val["accuracy"],
        "best_val_macro_f1": best_val["macro_f1"],
        "val_inference_ms_per_image": best_val["inference_ms_per_image"],
        "train_wall_time_seconds": elapsed_s,
        "weights_size_mib": ckpt.stat().st_size / (1024 ** 2),
        "total_parameters": total,
        "trainable_parameters": trainable,
        "inference_scope": "forward pass only (data resident on device), GPU synchronized",
        "training_scope": "model training + validation + best-checkpoint VAL inference, excludes downloading",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Figures from saved VAL results; TEST is intentionally excluded here.
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="TRAIN loss")
    ax.plot([r["epoch"] for r in history], [r["val_loss"] for r in history], label="VAL loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["epoch"] for r in history], [r["train_accuracy"] * 100 for r in history], label="TRAIN")
    ax.plot([r["epoch"] for r in history], [r["val_accuracy"] * 100 for r in history], label="VAL")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "accuracy_curve.png", dpi=160)
    plt.close(fig)

    cm = np.zeros((37, 37), dtype=np.int64)
    np.add.at(cm, (best_val["truth"], best_val["pred"]), 1)
    np.save(out / "val_confusion_matrix.npy", cm)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, interpolation="nearest")
    ax.set_xlabel("Predicted breed index")
    ax.set_ylabel("True breed index")
    ax.set_title(f"{args.model} — VAL confusion matrix")
    fig.tight_layout()
    fig.savefig(out / "val_confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(f"Saved results: {out}")
    print(json.dumps(summary, indent=2))
    print("NO TEST DATA WAS EVALUATED.")


if __name__ == "__main__":
    main()
