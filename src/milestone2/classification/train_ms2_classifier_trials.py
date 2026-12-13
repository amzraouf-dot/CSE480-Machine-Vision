"""Train ONE of the three MS2 classifiers. Uses TRAIN/VAL only: never TEST."""
from __future__ import annotations

import argparse
import csv
import json
import math
import hashlib
import os
import random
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


def atomic_save(obj, path):
    """Write to a sibling temporary file before replacing the previous checkpoint."""
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def write_history(history, out):
    temp = out / "training_history.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(temp, out / "training_history.csv")


def rng_state(loaders, device):
    n = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (n[0], n[1].tolist(), n[2], n[3], n[4]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "train_generator": loaders["train"].generator.get_state(),
    }


def restore_rng(state, loaders, device):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])
    loaders["train"].generator.set_state(state["train_generator"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--split-root", default="splits")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest_checkpoint.pt in the output directory")
    parser.add_argument("--lr", type=float, default=LR, help="Initial learning rate (cosine schedule)")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    args = parser.parse_args()
    if not math.isfinite(args.lr) or args.lr <= MIN_LR:
        parser.error("Initial LR must be finite and greater than scheduler minimum LR")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Weight decay must be finite and nonnegative")

    set_seed(SEED)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA selected but unavailable")
    device = torch.device("cuda" if (args.device == "cuda" or
                                    (args.device == "auto" and torch.cuda.is_available()))
                          else "cpu")
    print(f"Training {args.model} on {device} | FP32 | batch={BATCH_SIZE} | initial LR={args.lr:g} | WD={args.weight_decay:g}", flush=True)

    loaders = build_loaders(args.data_root, args.split_root, args.download)
    out = args.output_dir or (Path("results") / "ms2" / "classification" / args.model)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "best_weights.pt"
    latest = out / "latest_checkpoint.pt"
    if args.resume and not latest.is_file():
        parser.error(f"No latest checkpoint at {latest}")
    if not args.resume and (latest.exists() or ckpt.exists()):
        parser.error("Output already contains checkpoints. Use --resume or a new --output-dir.")
    # Checkpoint identity protects the agreed settings and split contents.
    identity = {
        "model": args.model, "seed": SEED, "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "lr": args.lr,
        "weight_decay": args.weight_decay, "min_lr": MIN_LR,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__),
        "shared_code_sha256": hashlib.sha256(Path(__file__).with_name("ms2_shared.py").read_bytes()).hexdigest(),
        "training_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "splits": {name: hashlib.sha256((Path(args.split_root) / f"{name}_indices.npy").read_bytes()).hexdigest()
                   for name in ("train", "val", "test")},
    }
    model = create_model(args.model, pretrained=not args.resume).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay,
                                  betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=MIN_LR)

    history = []
    best_acc = -1.0
    best_epoch = 0
    best_weights = None
    stale = 0
    elapsed_s = 0.0
    start_epoch = 1
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            parser.error("Checkpoint settings, code, device/software or split hashes differ. Use the original environment or start a separate run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        best_acc, best_epoch, stale = state["best_acc"], state["best_epoch"], state["stale"]
        best_weights = state["best_weights"]
        elapsed_s = state["elapsed_s"]
        start_epoch = state["epoch"] + 1
        # Repair derived files if interrupted just after the authoritative checkpoint.
        atomic_save(best_weights, ckpt)
        write_history(history, out)
        restore_rng(state["rng"], loaders, device)
        del state
        print(f"Resuming after epoch {start_epoch - 1} | best epoch {best_epoch}", flush=True)

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        if stale >= PATIENCE:
            break
        epoch_start = time.perf_counter()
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
        improved = val["accuracy"] > best_acc
        if improved:
            best_acc, best_epoch, stale = val["accuracy"], epoch, 0
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1

        scheduler.step()  # Exactly once per completed training epoch.
        sync_if_cuda(device)
        elapsed_s += time.perf_counter() - epoch_start
        # Store both current and best weights in the authoritative checkpoint.
        # The best checkpoint can therefore be recovered even if a write is interrupted.
        atomic_save({
            "identity": identity, "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "history": history, "best_acc": best_acc, "best_epoch": best_epoch,
            "best_weights": best_weights, "stale": stale, "elapsed_s": elapsed_s,
            "rng": rng_state(loaders, device),
        }, latest)
        if improved:
            atomic_save(best_weights, ckpt)
        write_history(history, out)
        print(f"Saved recoverable checkpoint for epoch {epoch}", flush=True)
        if stale >= PATIENCE:
            print(f"Early stopping after {epoch} epochs (best epoch {best_epoch})")
            break

    # Re-load selected checkpoint before reporting FINAL VAL measurements.
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    best_val = evaluate(model, loaders["val"], loss_fn, device, time_forward=True)
    np.save(out / "val_predictions.npy", best_val["pred"])
    np.save(out / "val_labels.npy", best_val["truth"])

    write_history(history, out)

    total, trainable = count_params(model)
    summary = {
        "model": args.model,
        "weights": "torchvision ImageNet-1K V1",
        "num_classes": 37,
        "seed": SEED,
        "device": str(device),
        "gpu": identity["gpu"],
        "torch_version": identity["torch"],
        "split_sha256": identity["splits"],
        "precision": "FP32",
        "initial_lr": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler": "CosineAnnealingLR",
        "scheduler_t_max": MAX_EPOCHS,
        "scheduler_eta_min": MIN_LR,
        "training_code_sha256": identity["training_code_sha256"],
        "shared_code_sha256": identity["shared_code_sha256"],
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
        "training_scope": "sum of completed epoch wall times (training + validation + best-weight copy); excludes checkpoint file writes, setup, downtime, and final VAL evaluation",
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
