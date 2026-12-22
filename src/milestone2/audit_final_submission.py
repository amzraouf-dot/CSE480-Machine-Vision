"""Read-only final MS2 audit. No training, model inference or TEST dataset access."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

def require(condition, message):
    if not condition:
        raise ValueError(message)

def equal(a,b,message):
    require(np.isclose(float(a),float(b),rtol=0,atol=1e-10),message)

def digest(stream):
    h=hashlib.sha256()
    for chunk in iter(lambda:stream.read(1024*1024),b""):
        h.update(chunk)
    return h.hexdigest()

def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def metrics(folder, prefix, expected_count, reference=None):
    y=np.load(folder/f"{prefix}_labels.npy",allow_pickle=False)
    p=np.load(folder/f"{prefix}_predictions.npy",allow_pickle=False)
    require(y.shape==p.shape==(expected_count,),f"{folder}: shape mismatch")
    require(y.dtype.kind in "iu" and p.dtype.kind in "iu" and
            ((y>=0)&(y<37)&(p>=0)&(p<37)).all(),f"{folder}: invalid class ID")
    if reference is not None:
        require(np.array_equal(y,reference),f"{folder}: label order mismatch")
    cm=np.zeros((37,37),np.int64)
    np.add.at(cm,(y,p),1)
    require(np.array_equal(cm,np.load(folder/f"{prefix}_confusion_matrix.npy",allow_pickle=False)),f"{folder}: matrix mismatch")
    denominator=cm.sum(0)+cm.sum(1)
    f1=np.divide(2*cm.diagonal(),denominator,out=np.zeros(37),where=denominator!=0)
    return y,p,cm,float((y==p).mean()),float(f1.mean()),f1

def audit(root, checkpoint=None):
    root=Path(root).resolve(); r=root/"results"
    q=r/"ms2/classification/convnext_random_search"
    t=r/"ms2/classification/convnext_final_test"
    plan=js(q/"search_plan.json"); state=js(q/"search_status.json")
    final=js(q/"final_selection_val.json"); test=js(t/"test_summary.json")
    ver=js(t/"checkpoint_verification.json"); started=js(t/"test_started.json")
    require(len(plan["trials"])==30 and state["completed"]==30 and state["failed"]==0 and state["remaining"]==0 and state["final_selection_frozen"],"Search not complete/frozen")
    require(final["selection_dataset"]=="VAL" and not final["test_evaluated"],"Selection protocol mismatch")
    require(test["split_sha256"]==plan["split_sha256"]==final["environment"]["split_sha256"],"Split hash records differ")
    split_arrays={}
    for split,n in [("train",2944),("val",736),("test",3669)]:
        path=root/"splits"/f"{split}_indices.npy"
        with path.open("rb") as f: require(digest(f)==plan["split_sha256"][split],f"{split} split digest mismatch")
        x=np.load(path,allow_pickle=False)
        require(x.shape==(n,) and len(np.unique(x))==n,f"{split} split count mismatch")
        split_arrays[split]=x
    require(not np.intersect1d(split_arrays["train"],split_arrays["val"]).size,"TRAIN/VAL overlap")
    rows=pd.read_csv(q/"trial_results.csv")
    require(len(rows)==30 and set(rows.trial)==set(range(1,31)) and (rows.status=="completed").all(),"Consolidated trial table incomplete")
    reference=np.load(r/"resnet50/trial5_very_low_lr/val_labels.npy",allow_pickle=False)
    audited=[]
    for cfg in plan["trials"]:
        i=cfg["trial"]; d=q/f"trial_{i:02d}"; s=js(d/"summary.json")
        require(all(s.get(k)==v for k,v in cfg.items()),f"Trial {i} config mismatch")
        require(not s["test_evaluated"] and s["environment"]["split_sha256"]==plan["split_sha256"],f"Trial {i} protocol mismatch")
        y,p,cm,acc,f1,_=metrics(d,"val",736,reference)
        equal(acc,s["val_accuracy"],f"Trial {i} accuracy")
        equal(f1,s["val_macro_f1"],f"Trial {i} macro-F1")
        row=rows.loc[rows.trial==i].iloc[0]
        equal(acc,row.val_accuracy,f"Trial {i} CSV accuracy")
        equal(f1,row.val_macro_f1,f"Trial {i} CSV F1")
        require(int((y==p).sum())==s["correct_predictions"]==int(row.correct_predictions),f"Trial {i} count mismatch")
        hist=pd.read_csv(d/"training_history.csv")
        require(len(hist)==s["epochs_completed"] and int(hist.loc[hist.val_accuracy.idxmax(),"epoch"])==s["best_epoch"],f"Trial {i} best epoch/history")
        equal(hist.val_accuracy.max(),acc,f"Trial {i} history accuracy")
        audited.append(s)
    winner=max(audited,key=lambda x:(x["correct_predictions"],x["val_macro_f1"],-x["trial"]))
    require(winner["trial"]==final["trial"]==test["selected_trial"]==ver["selected_trial"]==started["selected_trial"]==15,"Selected trial mismatch")
    require(winner["checkpoint_sha256"]==final["checkpoint_sha256"]==test["checkpoint_sha256"]==ver["checkpoint_sha256"]==started["checkpoint_sha256"],"Selected checkpoint metadata mismatch")
    require(winner["correct_predictions"]==712 and winner["val_accuracy"]>711/736,"Reference winner mismatch")
    require(ver["passed"] and ver["label_match"] and ver["confusion_matrix_match"] and ver["prediction_matches"]==736 and not ver["test_evaluated"],"Saved checkpoint verification failed")
    equal(ver["val_accuracy"],winner["val_accuracy"],"Checkpoint VAL accuracy")
    equal(ver["val_macro_f1"],winner["val_macro_f1"],"Checkpoint VAL F1")
    y,p,cm,acc,f1,class_f1=metrics(t,"test",3669)
    require(test["test_evaluated"] and test["test_images"]==3669 and test["test_correct"]==int((y==p).sum()) and test["test_incorrect"]==int((y!=p).sum()),"TEST count mismatch")
    equal(acc,test["test_accuracy"],"TEST accuracy mismatch")
    equal(f1,test["test_macro_f1"],"TEST macro-F1 mismatch")
    named=pd.read_csv(t/"test_predictions_named.csv")
    require(np.array_equal(named.true_id,y) and np.array_equal(named.predicted_id,p) and np.array_equal(named.test_index,split_arrays["test"]),"Named TEST predictions mismatch")
    per=pd.read_csv(t/"test_per_class_metrics.csv").sort_values("class_id")
    require(np.array_equal(per.support,cm.sum(1)) and np.allclose(per.f1,class_f1,rtol=0,atol=1e-10),"Per-class TEST metrics mismatch")
    res=pd.read_csv(r/"resnet50/resnet50_hyperparameter_comparison.csv")
    sw=pd.read_csv(r/"ms2/classification/swin_tiny/trials_summary.csv")
    cv=pd.read_csv(r/"ms2/classification/convnext_tiny/eight_trial_comparison.csv")
    require(len(res)==len(sw)==len(cv)==8,"Initial trial count mismatch")
    equal(res.VAL_Accuracy.max(),100*697/736,"ResNet best VAL")
    equal(sw.val_accuracy.max(),702/736,"Swin best VAL")
    equal(cv.val_accuracy.max(),711/736,"ConvNeXt initial best VAL")
    unet=js(r/"semantic_segmentation/test_evaluation/test_metrics.json")
    mask=js(r/"instance_segmentation/lr_001/test_full_annotation_ap.json")
    u=js(r/"semantic_segmentation/shared_evaluation/shared_test_metrics.json")
    m=js(r/"instance_segmentation/shared_pet_iou/test_shared_pet_iou.json")
    require(unet["num_images"]==mask["images_evaluated"]==u["full_test"]["num_images"]==m["full_test"]["num_images"]==3669,"Segmentation TEST count mismatch")
    for obj in (u,m):
        s=obj["full_test"]; equal(s["intersection"]/s["union"],s["pet_iou"],"Shared foreground IoU")
    b=pd.read_csv(r/"segmentation_comparison/same_gpu_benchmark/benchmark_results.csv").set_index("model")
    require(set(b.index)=={"U-Net","Mask R-CNN"},"Benchmark model mismatch")
    checkpoint_status="not supplied; recorded verification checked"
    if checkpoint:
        path=Path(checkpoint)
        if path.suffix.lower()==".zip":
            with ZipFile(path) as z, z.open("trial_15/best_weights.pt") as f: actual=digest(f)
        else:
            with path.open("rb") as f: actual=digest(f)
        require(actual==final["checkpoint_sha256"],"Supplied checkpoint SHA-256 mismatch")
        checkpoint_status="SHA-256 matched supplied checkpoint"
    return {"audit":"PASS (saved result integrity; no new inference)",
            "split_sizes":{k:len(v) for k,v in split_arrays.items()},"initial_classifier_trials":24,
            "random_search_trials":len(audited),"selected_trial":winner["trial"],"val_accuracy_pct":100*winner["val_accuracy"],
            "test_accuracy_pct":100*acc,"test_macro_f1_pct":100*f1,"test_correct":test["test_correct"],"test_images":3669,
            "checkpoint":checkpoint_status,"unet_test_miou_pct":100*unet["mean_iou"],
            "mask_test_ap_pct":100*mask["metrics"]["mask_ap50_95"],"unet_shared_pet_iou_pct":100*u["full_test"]["pet_iou"],
            "mask_shared_pet_iou_pct":100*m["full_test"]["pet_iou"],"unet_ms":float(b.loc["U-Net","mean_latency_ms"]),
            "mask_ms":float(b.loc["Mask R-CNN","mean_latency_ms"]),"same_gpu_speed_ratio":float(b.loc["Mask R-CNN","mean_latency_ms"]/b.loc["U-Net","mean_latency_ms"])}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument("--checkpoint",type=Path,help="Optional winning best_weights.pt or trial_15.zip")
    args=ap.parse_args()
    print(json.dumps(audit(args.root,args.checkpoint),indent=2))

if __name__=="__main__":
    main()
