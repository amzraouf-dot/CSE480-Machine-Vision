"""Reload the selected ResNet-50 checkpoint, verify VAL predictions and benchmark GPU.
No training and no TEST dataset instance. Run after the saved-artifact audit.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchvision
from torch.utils.data import DataLoader, Subset

from audit_resnet50_val import sha, stats, require
from ms2_shared import create_model, eval_transform, set_seed

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--data-root", default="/content/data")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    require(torch.cuda.is_available(), "GPU required for comparable inference measurement")
    set_seed(42)
    device = torch.device("cuda")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    audit = json.loads((out/"saved_artifact_audit.json").read_text())
    require(audit["trials_passed"] == 8 and audit["selected_configuration"] == "trial5_very_low_lr",
            "Run saved artifact audit first")
    trial = args.results / audit["selected_configuration"]
    summary = json.loads((trial / "summary.json").read_text())
    require(all(sha(args.splits / f"{k}_indices.npy") == v for k,v in summary["split_sha256"].items()),
            "Split hash mismatch")
    require(sha(Path(__file__).with_name("ms2_shared.py")) == summary["shared_code_sha256"],
            "Shared code hash does not match training")
    require(sha(Path(__file__).with_name("train_ms2_classifier_trials.py")) == summary["training_code_sha256"],
            "Training code hash does not match selected trial")
    idx = np.load(args.splits / "val_indices.npy", allow_pickle=False)
    ds = torchvision.datasets.OxfordIIITPet(root=args.data_root, split="trainval", target_types="category",
                                          transform=eval_transform(), download=args.download)
    require(len(ds) == 3680 and len(idx) == 736 and len(ds.classes) == 37, "Unexpected dataset shape")
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=16, shuffle=False, num_workers=0)
    model = create_model("resnet50", pretrained=False).to(device).eval()
    checkpoint_hash = sha(args.checkpoint)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    # If the recoverable checkpoint is present, check its independently stored best weights.
    latest = args.checkpoint.with_name("latest_checkpoint.pt")
    latest_verified = None
    if latest.is_file():
        recovery = torch.load(latest, map_location="cpu", weights_only=True)
        require(recovery["best_epoch"] == summary["best_epoch"] and
                all(torch.equal(v, recovery["best_weights"][k]) for k,v in state.items()),
                "Best weights disagree with recoverable checkpoint")
        latest_verified = True
        del recovery
    del state
    actual, predicted = [], []
    with torch.inference_mode():
        for x, y in loader:
            predicted.extend(model(x.to(device)).argmax(1).cpu().numpy().tolist())
            actual.extend(y.numpy().tolist())
    y = np.array(actual)
    pred = np.array(predicted)
    saved_y = np.load(trial/"val_labels.npy", allow_pickle=False)
    saved_pred = np.load(trial/"val_predictions.npy", allow_pickle=False)
    require(np.array_equal(y, saved_y), "VAL label order does not reproduce")
    cm, acc, f1, _ = stats(y, pred)
    match = int((pred == saved_pred).sum())
    verification = dict(checkpoint_sha256=checkpoint_hash,
                        checkpoint_bytes=args.checkpoint.stat().st_size,
                        recovery_best_weights_match=latest_verified,
                        prediction_matches=match, val_count=len(y), exact_prediction_match=match==len(y),
                        reproduced_val_accuracy=acc,reproduced_val_macro_f1=f1,
                        saved_val_accuracy=summary["best_val_accuracy"],
                        saved_val_macro_f1=summary["best_val_macro_f1"],
                        confusion_matrix_match=bool(np.array_equal(cm,np.load(trial/"val_confusion_matrix.npy",allow_pickle=False))),
                        gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),
                        torchvision_version=torchvision.__version__,cuda_version=torch.version.cuda,
                        python_version=platform.python_version(), test_evaluated=False)
    (out/"checkpoint_verification.json").write_text(json.dumps(verification,indent=2)+"\n")
    print(json.dumps(verification,indent=2))
    require(match==len(y), "Checkpoint predictions differ; inspect verification JSON before interpreting benchmark")
    require(verification["confusion_matrix_match"], "Confusion matrix mismatch")
    names = ds.classes
    pairs=pd.read_csv(out/"confusion_pairs.csv")
    pairs["actual_breed"] = pairs.actual_id.map(lambda k:names[k])
    pairs["predicted_breed"] = pairs.predicted_id.map(lambda k:names[k])
    pairs.to_csv(out/"classification_error_analysis.csv",index=False)
    details=pd.read_csv(out/"selected_val_predictions.csv")
    details["actual_breed"]=details.actual_id.map(lambda k:names[k])
    details["predicted_breed"]=details.predicted_id.map(lambda k:names[k])
    details.to_csv(out/"selected_val_predictions_named.csv",index=False)
    # Deterministic, not hand-picked: first six correct and first six incorrect in saved VAL order.
    raw_ds=torchvision.datasets.OxfordIIITPet(root=args.data_root,split="trainval",target_types="category",download=False)
    examples=[]
    for correct, filename in ((True,"correct_predictions.png"),(False,"incorrect_predictions.png")):
        positions=np.flatnonzero((pred==y)==correct)[:6]
        fig, axes=plt.subplots(2,3,figsize=(12,8))
        for ax in axes.ravel(): ax.axis("off")
        for ax,j in zip(axes.ravel(),positions):
            img,label=raw_ds[int(idx[j])]
            require(label==y[j],"Raw image label mismatch")
            ax.imshow(img)
            ax.set_title(f"Actual: {names[y[j]]}\nPredicted: {names[pred[j]]}",fontsize=10,
                         color=("darkgreen" if correct else "darkred"))
            examples.append(dict(val_position=int(j),trainval_index=int(idx[j]),actual=names[y[j]],predicted=names[pred[j]],correct=correct))
        fig.suptitle("ResNet-50: "+("correct" if correct else "incorrect")+" validation predictions")
        fig.tight_layout()
        fig.savefig(out/filename,dpi=150)
        plt.close(fig)
    (out/"prediction_examples.json").write_text(json.dumps(examples,indent=2)+"\n")
    # Match Student 3's synthetic-input timing protocol, explicitly report hardware.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    benchmarks=[]
    with torch.inference_mode():
        for batch in (1,16):
            x=torch.randn(batch,3,224,224,device=device,dtype=torch.float32)
            for _ in range(30): model(x)
            torch.cuda.synchronize()
            times=[]
            for _ in range(100):
                torch.cuda.synchronize()
                start=time.perf_counter()
                model(x)
                torch.cuda.synchronize()
                times.append((time.perf_counter()-start)*1000)
            mean=float(np.mean(times))
            benchmarks.append(dict(batch_size=batch,warmup_iterations=30,measured_iterations=100,
                mean_batch_latency_ms=mean,median_batch_latency_ms=float(np.median(times)),
                p95_batch_latency_ms=float(np.percentile(times,95)),mean_ms_per_image=mean/batch,
                images_per_second=batch*1000/mean))
    bench=dict(model="resnet50",selected_trial=5,checkpoint_sha256=checkpoint_hash,
               gpu=verification["gpu"],torch_version=verification["torch_version"],
               torchvision_version=verification["torchvision_version"],cuda_version=torch.version.cuda,
               precision="FP32",tf32_matmul=False,tf32_cudnn=True,input_resolution=[224,224],
               input_type="synthetic tensors",timing_scope="GPU forward only; synchronized; excludes loading/transfers",
               results=benchmarks,test_evaluated=False)
    (out/"inference_benchmark.json").write_text(json.dumps(bench,indent=2)+"\n")
    print(json.dumps(bench,indent=2))
    print("VAL-only checkpoint reproduction and benchmark completed.")

if __name__ == "__main__":
    main()
