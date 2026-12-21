"""Audit eight saved ResNet-50 VAL runs without importing PyTorch or loading images."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

N = 37
TRIALS = ("baseline", "trial2_low_lr", "trial3_high_lr", "trial4_high_wd",
          "trial5_very_low_lr", "trial6_intermediate_lr",
          "trial7_low_lr_high_wd", "trial8_low_lr_low_wd")

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def stats(y, p):
    cm = np.zeros((N, N), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    tp = cm.diagonal()
    support = cm.sum(1)
    predicted = cm.sum(0)
    f1 = np.divide(2 * tp, support + predicted,
                   out=np.zeros(N, dtype=float), where=(support + predicted) != 0)
    return cm, float((y == p).mean()), float(f1.mean()), f1

def audit(root, split_root, output, ms1_csv):
    root, split_root, output = map(Path, (root, split_root, output))
    output.mkdir(parents=True, exist_ok=True)
    hashes = {k: sha(split_root / f"{k}_indices.npy") for k in ("train", "val", "test")}
    # TEST index file is hashed only for integrity, never used to access any samples.
    tr = np.load(split_root / "train_indices.npy", allow_pickle=False)
    va = np.load(split_root / "val_indices.npy", allow_pickle=False)
    require(len(tr) == 2944 and len(va) == 736 and
            np.array_equal(np.sort(np.r_[tr, va]), np.arange(3680)), "TRAIN/VAL indices invalid")
    table = pd.read_csv(root / "resnet50_hyperparameter_comparison.csv")
    require(table.Configuration.tolist() == list(TRIALS), "unexpected trial order")
    rows = []
    previous_labels = None
    for i, name in enumerate(TRIALS, 1):
        d = root / name
        s = json.loads((d / "summary.json").read_text())
        h = pd.read_csv(d / "training_history.csv")
        y = np.load(d / "val_labels.npy", allow_pickle=False)
        p = np.load(d / "val_predictions.npy", allow_pickle=False)
        require(y.shape == p.shape == (736,) and y.dtype.kind in "iu" and p.dtype.kind in "iu"
                and ((y >= 0) & (y < N) & (p >= 0) & (p < N)).all(), f"{name}: invalid labels")
        require(previous_labels is None or np.array_equal(y, previous_labels), f"{name}: label order mismatch")
        previous_labels = y
        cm, acc, f1, _ = stats(y, p)
        require(np.array_equal(cm, np.load(d / "val_confusion_matrix.npy", allow_pickle=False)), f"{name}: CM mismatch")
        require(s["split_sha256"] == hashes, f"{name}: split hash mismatch")
        require(s["model"] == "resnet50" and s["seed"] == 42 and s["precision"] == "FP32", f"{name}: protocol mismatch")
        require(np.isclose(acc, s["best_val_accuracy"], atol=1e-12, rtol=0) and
                np.isclose(f1, s["best_val_macro_f1"], atol=1e-12, rtol=0), f"{name}: summary mismatch")
        best = h.loc[h.val_accuracy.idxmax()]
        require(h.epoch.tolist() == list(range(1, len(h)+1)) and
                int(best.epoch) == s["best_epoch"] and len(h) == s["epochs_completed"] and
                np.isclose(best.val_accuracy, acc, atol=1e-12, rtol=0), f"{name}: history mismatch")
        require(len(h) == min(20, int(best.epoch)+5), f"{name}: early-stop mismatch")
        t = table.iloc[i-1]
        require(np.isclose(t.VAL_Accuracy, 100*acc) and np.isclose(t.VAL_Macro_F1, 100*f1)
                and t.Best_Epoch == best.epoch and t.Epochs_Completed == len(h), f"{name}: comparison mismatch")
        expected_lr = float(t.Learning_Rate)
        require(np.allclose(h.lr, 1e-6 + (expected_lr-1e-6)*(1+np.cos(np.pi*(h.epoch-1)/20))/2,
                            rtol=1e-9, atol=1e-12), f"{name}: cosine LR mismatch")
        if "initial_lr" in s:
            require(np.isclose(s["initial_lr"], expected_lr) and np.isclose(s["weight_decay"], t.Weight_Decay), f"{name}: settings mismatch")
        rows.append(dict(trial=i, configuration=name, correct=int((y==p).sum()),
                         incorrect=int((y!=p).sum()), val_accuracy=acc, val_macro_f1=f1,
                         best_epoch=int(best.epoch), epochs_completed=len(h),
                         status="PASS", checkpoint_reloaded=False))
    audited = pd.DataFrame(rows)
    audited.to_csv(output / "eight_trial_audit.csv", index=False)
    winner = audited.sort_values(["val_accuracy", "trial"], ascending=[False, True]).iloc[0]
    d = root / winner.configuration
    y, p = [np.load(d / f"val_{name}.npy", allow_pickle=False) for name in ("labels", "predictions")]
    cm, acc, f1, per_f1 = stats(y,p)
    pd.DataFrame({"val_position": np.arange(len(y)), "trainval_index":va, "actual_id": y,
                  "predicted_id":p, "correct":y==p}).to_csv(output / "selected_val_predictions.csv", index=False)
    pd.DataFrame({"class_id":np.arange(N), "support":cm.sum(1), "correct":cm.diagonal(),
                  "incorrect":cm.sum(1)-cm.diagonal(), "f1":per_f1}).to_csv(output/"per_class_metrics.csv",index=False)
    pairs = [{"actual_id":i,"predicted_id":j,"error_count":int(cm[i,j])}
             for i in range(N) for j in range(N) if i!=j and cm[i,j]]
    pd.DataFrame(pairs).sort_values(["error_count","actual_id","predicted_id"],ascending=[False,True,True]).to_csv(output/"confusion_pairs.csv",index=False)
    m = pd.read_csv(ms1_csv).sort_values("VAL_Accuracy", ascending=False).iloc[0]
    comp = pd.DataFrame([
        dict(configuration=f"MS1 {m.Feature_Set} KNN K={m.K} {m.Distance}", val_accuracy=m.VAL_Accuracy,
             val_macro_f1=m.VAL_Macro_F1, correct=round(m.VAL_Accuracy*736), inference_ms=m.Time_Per_Image_ms,
             timing_scope="KNN prediction only; not feature extraction"),
        dict(configuration="MS2 ResNet-50 baseline",val_accuracy=rows[0]["val_accuracy"],val_macro_f1=rows[0]["val_macro_f1"],
             correct=rows[0]["correct"],inference_ms=table.iloc[0].Inference_ms,timing_scope="T4 forward only; batch 16"),
        dict(configuration="MS2 ResNet-50 selected",val_accuracy=acc,val_macro_f1=f1,correct=int((y==p).sum()),
             inference_ms=table.iloc[int(winner.trial)-1].Inference_ms,timing_scope="T4 forward only; batch 16")])
    comp["incorrect"]=736-comp.correct
    comp.to_csv(output/"ms1_ms2_comparison.csv",index=False)
    report = dict(trials_passed=len(rows), selected_trial=int(winner.trial), selected_configuration=winner.configuration,
                  correct=int((y==p).sum()), incorrect=int((y!=p).sum()), val_accuracy=acc,val_macro_f1=f1,
                  ms1_gain_percentage_points=100*(acc-float(m.VAL_Accuracy)),
                  ms1_relative_error_reduction=1-(1-acc)/(1-float(m.VAL_Accuracy)),
                  split_sha256=hashes, checkpoint_reloaded=False, test_evaluated=False,
                  scope="Saved VAL arrays, summaries, epoch histories and split index hashes only")
    (output/"saved_artifact_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    return report

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",default="results/resnet50")
    parser.add_argument("--splits",default="splits")
    parser.add_argument("--output",default="results/resnet50/verification")
    parser.add_argument("--ms1-csv",default="results/classification/all_grid_search.csv")
    a=parser.parse_args()
    audit(a.results,a.splits,a.output,a.ms1_csv)
