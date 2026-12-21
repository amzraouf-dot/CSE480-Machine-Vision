"""Run/resume frozen trial sequence and aggregate every result on VAL only."""
from __future__ import annotations
import argparse, csv, json, subprocess, sys
from pathlib import Path
import numpy as np
from convnext_search_plan import init_plan, verify_splits, sha256, atomic_json, choose_candidate

def audit_summary(path,cfg,plan,reference_labels):
    s=json.loads((path/"summary.json").read_text())
    for k,v in cfg.items():
        if s.get(k)!=v: raise ValueError(f"{path}: config mismatch {k}")
    if s["test_evaluated"] or s["environment"]["split_sha256"]!=plan["split_sha256"]:
        raise ValueError(f"{path}: invalid protocol")
    y=np.load(path/"val_labels.npy",allow_pickle=False);p=np.load(path/"val_predictions.npy",allow_pickle=False)
    if not (y.shape==p.shape==(736,) and np.array_equal(y,reference_labels) and
            y.dtype.kind in "iu" and p.dtype.kind in "iu" and ((p>=0)&(p<37)).all()):
        raise ValueError(f"{path}: label order or prediction mismatch")
    cm=np.zeros((37,37),np.int64);np.add.at(cm,(y,p),1)
    denom=cm.sum(0)+cm.sum(1)
    f1=np.divide(2*cm.diagonal(),denom,out=np.zeros(37,float),where=denom!=0).mean()
    if not (np.array_equal(cm,np.load(path/"val_confusion_matrix.npy",allow_pickle=False)) and
            np.isclose(s["val_accuracy"],(y==p).mean()) and np.isclose(s["val_macro_f1"],f1)):
        raise ValueError(f"{path}: recomputed metric mismatch")
    if sha256(path/"best_weights.pt")!=s["checkpoint_sha256"]:
        raise ValueError(f"{path}: checkpoint hash mismatch")
    return s

def aggregate(root,plan,reference_labels,make_plots=True):
    rows=[];summaries=[]
    for cfg in plan["trials"]:
        d=root/f"trial_{cfg['trial']:02d}"
        row=dict(cfg,status="pending")
        if (d/"summary.json").exists():
            s=audit_summary(d,cfg,plan,reference_labels)
            summaries.append(s)
            row.update({k:s[k] for k in ("status","val_accuracy","val_macro_f1","correct_predictions",
                       "best_epoch","epochs_completed","training_seconds","inference_ms_per_image",
                       "inference_batch_size","parameters","model_size_mib","checkpoint_sha256")})
            row["gpu"]=s["environment"]["gpu"]
        elif (d/"failure.json").exists():
            failure=json.loads((d/"failure.json").read_text())
            row.update(status=failure["status"],failure_reason=failure["error"])
        elif (d/"latest_checkpoint.pt").exists(): row["status"]="in_progress"
        rows.append(row)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=root/"trial_results.csv.tmp"
    with tmp.open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
    tmp.replace(root/"trial_results.csv")
    chosen=choose_candidate(summaries)
    terminal=sum(x["status"] in ("completed","failed_oom") for x in rows)
    status={"planned":len(rows),"completed":len(summaries),"failed":terminal-len(summaries),
            "remaining":len(rows)-terminal,"best_candidate":chosen,
            "final_selection_frozen":terminal==len(rows),"test_evaluated":False}
    atomic_json(root/"search_status.json",status)
    if terminal==len(rows):
        atomic_json(root/"final_selection_val.json",chosen)
    if make_plots and summaries:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        params=["initial_lr","weight_decay","batch_size","dropout","label_smoothing","augmentation_strength"]
        fig,axs=plt.subplots(2,3,figsize=(13,7))
        for ax,k in zip(axs.ravel(),params):
            ax.scatter([s[k] for s in summaries],[100*s["val_accuracy"] for s in summaries],alpha=.8)
            if k in ("initial_lr","weight_decay"): ax.set_xscale("log")
            ax.axhline(plan["reference"]["val_accuracy"]*100,ls="--",c="gray",label="Initial best")
            ax.set_xlabel(k.replace("_"," "));ax.set_ylabel("VAL accuracy (%)");ax.grid(alpha=.2)
        axs[0,0].legend();fig.tight_layout();fig.savefig(root/"val_accuracy_vs_hyperparameters.png",dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4))
        ax.plot([s["trial"] for s in summaries],[100*s["val_accuracy"] for s in summaries],"o",label="Random trials")
        ax.axhline(plan["reference"]["val_accuracy"]*100,ls="--",c="gray",label="Initial best")
        ax.set(xlabel="Trial",ylabel="VAL accuracy (%)",xlim=(0,31));ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(root/"random_search_accuracy.png",dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,5))
        for gpu in sorted({s["environment"]["gpu"] for s in summaries}):
            sub=[s for s in summaries if s["environment"]["gpu"]==gpu]
            ax.scatter([s["training_seconds"]/60 for s in sub],[100*s["val_accuracy"] for s in sub],label=gpu)
        ax.axhline(plan["reference"]["val_accuracy"]*100,ls="--",c="gray",label="Initial best (accuracy only)")
        ax.set(xlabel="TRAIN + VAL epoch time (min)",ylabel="VAL accuracy (%)");ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(root/"accuracy_vs_training_cost.png",dpi=150);plt.close(fig)
    return rows,status

def main(a):
    verify_splits(a.splits); plan=init_plan(a.output)
    ref=np.load(a.reference_labels,allow_pickle=False)
    if ref.shape!=(736,) or ref.dtype.kind not in "iu":raise ValueError("Invalid original validation labels")
    rows,status=aggregate(a.output,plan,ref)
    print(f"Completed {status['completed']}/30; failed {status['failed']}; remaining {status['remaining']}",flush=True)
    count=0
    for row in rows:
        if count>=a.next:break
        if row["status"] in ("completed","failed_oom"):continue
        print(f"Launching trial {row['trial']:02d}",flush=True)
        cmd=[sys.executable,"-u",str(Path(__file__).with_name("train_convnext_random_trial.py")),
             "--trial",str(row["trial"]),"--output",str(a.output),"--splits",str(a.splits),
             "--data-root",str(a.data_root)]
        ret=subprocess.run(cmd).returncode
        _,status=aggregate(a.output,plan,ref)
        count+=1
        if ret!=0:
            print("Trial ended with error; stopping safely. Inspect output before continuing.",flush=True)
            if ret!=42: raise SystemExit(ret)
            break
    print(json.dumps(status,indent=2),flush=True)
    print("No TEST evaluation performed.",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True);p.add_argument("--splits",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True);p.add_argument("--reference-labels",type=Path,required=True)
    p.add_argument("--next",type=int,default=1,choices=range(0,31),help="Number of pending trials to run; zero is audit only")
    main(p.parse_args())
