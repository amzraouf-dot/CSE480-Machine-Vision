"""Run only AFTER all classifier/HP decisions are frozen from VAL.

Requires an explicit acknowledgement to discourage accidental TEST evaluations.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ms2_shared import MODELS, build_loaders, create_model, macro_f1, set_seed, sync_if_cuda


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--split-root", default="splits")
    parser.add_argument("--confirm-final-selection", action="store_true")
    args = parser.parse_args()
    if not args.confirm_final_selection:
        parser.error("TEST is locked until VAL-based model/hyperparameter selection is final; "
                     "then pass --confirm-final-selection")
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Loaders include TRAIN/VAL objects but neither is evaluated here.
    loader = build_loaders(args.data_root, args.split_root)["test"]
    model = create_model(args.model, pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()
    preds, truths = [], []
    forward_s, total = 0.0, 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            sync_if_cuda(device)
            start = time.perf_counter()
            logits = model(images)
            sync_if_cuda(device)
            forward_s += time.perf_counter() - start
            preds.append(logits.argmax(1).cpu().numpy())
            truths.append(labels.numpy())
            total += len(labels)
    pred = np.concatenate(preds)
    truth = np.concatenate(truths)
    assert len(truth) == 3669
    out = Path("results") / "ms2" / "classification" / args.model
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": args.model,
        "test_accuracy": float(np.mean(pred == truth)),
        "test_macro_f1": macro_f1(pred, truth),
        "test_inference_ms_per_image": 1000 * forward_s / total,
    }
    (out / "final_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.save(out / "test_predictions.npy", pred)
    cm = np.zeros((37, 37), dtype=np.int64)
    np.add.at(cm, (truth, pred), 1)
    np.save(out / "test_confusion_matrix.npy", cm)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
