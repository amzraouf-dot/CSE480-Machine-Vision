"""Frozen Trial 15 evaluation. No training. Verify VAL before TEST."""
from __future__ import annotations
import argparse, csv, json, hashlib, platform, time
from pathlib import Path
import numpy as np
from convnext_search_plan import generate_plan, verify_splits, sha256, choose_candidate, atomic_json
from ms2_shared import create_model, eval_transform, set_seed, count_params
from train_ms2_classifier_trials import evaluate
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset

EXPECTED_SHA = "c286571a7e21c2348b8afa1d43daf56db276d94ef20ecdc29aca9e35fe5ccffb"
def require(condition, message):
    if not condition: raise RuntimeError(message)

def stats(y, p):
    cm=np.zeros((37,37),dtype=np.int64); np.add.at(cm,(y,p),1)
    tp=cm.diagonal(); support=cm.sum(1); pred_count=cm.sum(0)
    precision=np.divide(tp,pred_count,out=np.zeros(37,float),where=pred_count!=0)
    recall=np.divide(tp,support,out=np.zeros(37,float),where=support!=0)
    f1=np.divide(2*tp,support+pred_count,out=np.zeros(37,float),where=support+pred_count!=0)
    return cm,float((y==p).mean()),float(f1.mean()),precision,recall,f1,support

def audit(root):
    plan=json.loads((root/"search_plan.json").read_text())
    require(plan==generate_plan(),"Frozen search plan mismatch")
    status=json.loads((root/"search_status.json").read_text())
    chosen=json.loads((root/"final_selection_val.json").read_text())
    require(status["completed"]==30 and status["failed"]==0 and status["remaining"]==0 and status["final_selection_frozen"] and not status["test_evaluated"],"Search not frozen")
    ref=None; summaries=[]
    for cfg in plan["trials"]:
        d=root/f"trial_{cfg['trial']:02d}"; s=json.loads((d/"summary.json").read_text())
        require(all(s[k]==v for k,v in cfg.items()) and s["status"]=="completed" and not s["test_evaluated"] and s["environment"]["split_sha256"]==plan["split_sha256"],f"Invalid trial {cfg['trial']}")
        y=np.load(d/"val_labels.npy",allow_pickle=False); p=np.load(d/"val_predictions.npy",allow_pickle=False)
        require(y.shape==p.shape==(736,) and y.dtype.kind in "iu" and p.dtype.kind in "iu" and ((y>=0)&(y<37)&(p>=0)&(p<37)).all(),"Invalid prediction arrays")
        if ref is None:ref=y
        require(np.array_equal(y,ref),"VAL order mismatch")
        cm,acc,f1,*_=stats(y,p)
        require(np.array_equal(cm,np.load(d/"val_confusion_matrix.npy",allow_pickle=False)) and np.isclose(acc,s["val_accuracy"],rtol=0,atol=1e-12) and np.isclose(f1,s["val_macro_f1"],rtol=0,atol=1e-12) and int((y==p).sum())==s["correct_predictions"],"Trial metrics mismatch")
        summaries.append(s)
    require(choose_candidate(summaries)==chosen==status["best_candidate"],"Selection mismatch")
    require(chosen["source"]=="random_search" and chosen["trial"]==15 and chosen["checkpoint_sha256"]==EXPECTED_SHA,"Unexpected winner")
    return chosen

def env():
    return dict(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),torchvision=str(torchvision.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),python=platform.python_version(),precision="FP32",tf32=False,batch_size=16)

def model_loader(checkpoint,chosen):
    model=create_model("convnext_tiny",pretrained=False)
    model.classifier[1]=nn.Sequential(model.classifier[1],nn.Dropout(chosen["dropout"]))
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    del state
    require(count_params(model)==(27848581,27848581),"Parameter count mismatch")
    return model.cuda().eval()

def load_dataset(split,indices,data,download):
    ds=torchvision.datasets.OxfordIIITPet(root=str(data),split=split,target_types="category",transform=eval_transform(),download=download)
    expected=3680 if split=="trainval" else 3669
    require(len(ds)==expected and len(ds.classes)==37,"Unexpected dataset dimensions")
    return ds,DataLoader(Subset(ds,indices.tolist()),batch_size=16,shuffle=False,num_workers=0,pin_memory=True,drop_last=False)

def save_test_figures(out,cm,y,p,idx,names,data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,10)); im=ax.imshow(cm,cmap="Blues"); fig.colorbar(im,ax=ax)
    ax.set(title="Final ConvNeXt-Tiny — TEST confusion matrix",xlabel="Predicted breed",ylabel="True breed")
    ax.set_xticks(range(37),names,rotation=90,fontsize=6);ax.set_yticks(range(37),names,fontsize=6)
    fig.tight_layout();fig.savefig(out/"test_confusion_matrix.png",dpi=180);plt.close(fig)
    raw=torchvision.datasets.OxfordIIITPet(root=str(data),split="test",target_types="category",download=False)
    examples=[]
    for correct,filename in [(True,"correct_predictions.png"),(False,"incorrect_predictions.png")]:
        positions=np.flatnonzero((p==y)==correct)[:6]
        fig,axes=plt.subplots(2,3,figsize=(12,8))
        for ax in axes.ravel():ax.axis("off")
        for ax,j in zip(axes.ravel(),positions):
            image,label=raw[int(idx[j])];require(label==int(y[j]),"Raw image label mismatch")
            ax.imshow(image);ax.set_title(f"True: {names[y[j]]}\nPred: {names[p[j]]}",fontsize=9,color="darkgreen" if correct else "darkred")
            examples.append(dict(test_position=int(j),test_index=int(idx[j]),true=names[y[j]],predicted=names[p[j]],correct=correct))
        fig.suptitle("First six "+("correct" if correct else "incorrect")+" TEST predictions in split order")
        fig.tight_layout();fig.savefig(out/filename,dpi=145);plt.close(fig)
    atomic_json(out/"prediction_examples.json",examples)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ("results","splits","checkpoint","output","data-root"):parser.add_argument("--"+opt,type=Path,required=True)
    parser.add_argument("--mode",choices=("verify","test"),required=True)
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--confirm-frozen-test",action="store_true")
    a=parser.parse_args()
    require(torch.cuda.is_available(),"GPU runtime required (or use teammate's CUDA computer)")
    verify_splits(a.splits); chosen=audit(a.results)
    require(sha256(a.checkpoint)==EXPECTED_SHA,"Checkpoint SHA-256 mismatch")
    set_seed(42)
    torch.set_float32_matmul_precision("highest");torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    identity=env(); out=a.output;out.mkdir(parents=True,exist_ok=True)
    model=model_loader(a.checkpoint,chosen)
    loss=nn.CrossEntropyLoss()
    if a.mode=="verify":
        idx=np.load(a.splits/"val_indices.npy",allow_pickle=False);require(len(idx)==736,"Invalid VAL split")
        ds,loader=load_dataset("trainval",idx,a.data_root,a.download)
        v=evaluate(model,loader,loss,torch.device("cuda"))
        y,p=v["truth"],v["pred"]; d=a.results/"trial_15"
        saved_y=np.load(d/"val_labels.npy",allow_pickle=False);saved_p=np.load(d/"val_predictions.npy",allow_pickle=False)
        cm,acc,f1,*_=stats(y,p)
        record=dict(checkpoint_sha256=EXPECTED_SHA,checkpoint_bytes=a.checkpoint.stat().st_size,selected_trial=15,environment=identity,validation_images=len(y),label_match=bool(np.array_equal(y,saved_y)),prediction_matches=int((p==saved_p).sum()),confusion_matrix_match=bool(np.array_equal(cm,np.load(d/"val_confusion_matrix.npy",allow_pickle=False))),val_accuracy=acc,val_macro_f1=f1,val_loss=v["loss"],test_evaluated=False)
        record["passed"]=record["label_match"] and record["prediction_matches"]==736 and record["confusion_matrix_match"] and abs(acc-chosen["val_accuracy"])<1e-12 and abs(f1-chosen["val_macro_f1"])<1e-12
        atomic_json(out/"checkpoint_verification.json",record);print(json.dumps(record,indent=2))
        require(record["passed"],"VAL reproduction did not match exactly. Stop before TEST and investigate hardware/software differences.")
        return
    require(a.confirm_frozen_test,"Explicit --confirm-frozen-test is required")
    v=json.loads((out/"checkpoint_verification.json").read_text())
    require(v["passed"] and v["checkpoint_sha256"]==EXPECTED_SHA and v["environment"]==identity,"Run successful VAL verification in this same environment first")
    require(not (out/"test_started.json").exists() and not (out/"test_summary.json").exists(),"TEST already started or completed. Do not automatically rerun.")
    idx=np.load(a.splits/"test_indices.npy",allow_pickle=False);require(len(idx)==3669 and np.array_equal(np.sort(idx),np.arange(3669)),"Invalid TEST split")
    ds,loader=load_dataset("test",idx,a.data_root,a.download)
    # Warm-up uses synthetic data only; no additional TEST inference.
    with torch.inference_mode():
        dummy=torch.zeros(16,3,224,224,device="cuda")
        for _ in range(10):model(dummy)
        torch.cuda.synchronize();del dummy
    # Persist a guard before any TEST forward pass; recovery from interruption needs manual review.
    with (out/"test_started.json").open("x") as f:
        json.dump(dict(checkpoint_sha256=EXPECTED_SHA,selected_trial=15,environment=identity),f,indent=2)
    tic=time.perf_counter();t=evaluate(model,loader,loss,torch.device("cuda"),time_forward=True);elapsed=time.perf_counter()-tic
    y,p=t["truth"],t["pred"];cm,acc,f1,precision,recall,per_f1,support=stats(y,p)
    require(len(y)==3669,"Incomplete TEST")
    np.save(out/"test_labels.npy",y);np.save(out/"test_predictions.npy",p);np.save(out/"test_confusion_matrix.npy",cm)
    summary=dict(model="convnext_tiny",selected_trial=15,checkpoint_sha256=EXPECTED_SHA,environment=identity,split_sha256=chosen["environment"]["split_sha256"],num_classes=37,test_images=len(y),test_correct=int((p==y).sum()),test_incorrect=int((p!=y).sum()),test_accuracy=acc,test_macro_f1=f1,test_loss=t["loss"],test_wall_time_seconds=elapsed,test_inference_ms_per_image=t["inference_ms_per_image"],inference_scope="synchronized GPU forward; excludes data loading & transfer; batch16",parameters=27848581,weights_size_mib=a.checkpoint.stat().st_size/2**20,val_accuracy=v["val_accuracy"],val_macro_f1=v["val_macro_f1"],test_evaluated=True)
    atomic_json(out/"test_summary.json",summary)
    with (out/"test_per_class_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["class_id","breed","precision","recall","f1","support"])
        for i,name in enumerate(ds.classes):w.writerow([i,name,precision[i],recall[i],per_f1[i],support[i]])
    with (out/"test_predictions_named.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["test_position","test_index","true_id","predicted_id","true_breed","predicted_breed","correct"])
        for j,(a1,b1) in enumerate(zip(y,p)):w.writerow([j,int(idx[j]),int(a1),int(b1),ds.classes[a1],ds.classes[b1],bool(a1==b1)])
    save_test_figures(out,cm,y,p,idx,ds.classes,a.data_root)
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
