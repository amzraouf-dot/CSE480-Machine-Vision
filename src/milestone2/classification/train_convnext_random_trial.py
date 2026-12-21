"""One frozen random-search trial. TRAIN and VAL only. Resume at completed epochs."""
from __future__ import annotations
import argparse, gc, json, math, time
from pathlib import Path
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from ms2_shared import create_model, eval_transform, set_seed, count_params, sync_if_cuda, MEAN, STD
from train_ms2_classifier_trials import evaluate, atomic_save, write_history, rng_state, restore_rng
from convnext_search_plan import generate_plan, verify_splits, sha256, atomic_json, FIXED

def train_transform(strength):
    return transforms.Compose([
        transforms.Resize((224,224),interpolation=InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(p=.5),
        transforms.RandomRotation(10*strength,interpolation=InterpolationMode.BILINEAR,fill=0),
        transforms.ColorJitter(brightness=.1*strength,contrast=.1*strength,
                               saturation=.1*strength,hue=.02*strength),
        transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

def loaders(data_root, splits, cfg):
    train=np.load(splits/"train_indices.npy",allow_pickle=False)
    val=np.load(splits/"val_indices.npy",allow_pickle=False)
    assert len(train)==2944 and len(val)==736
    assert np.array_equal(np.sort(np.r_[train,val]),np.arange(3680))
    ds_t=datasets.OxfordIIITPet(root=data_root,split="trainval",target_types="category",
                               transform=train_transform(cfg["augmentation_strength"]),download=True)
    ds_v=datasets.OxfordIIITPet(root=data_root,split="trainval",target_types="category",
                               transform=eval_transform(),download=False)
    assert len(ds_t)==len(ds_v)==3680 and len(ds_v.classes)==37
    g=torch.Generator().manual_seed(42)
    return {"train":DataLoader(Subset(ds_t,train.tolist()),batch_size=cfg["batch_size"],shuffle=True,
                               generator=g,num_workers=0,pin_memory=True,drop_last=False),
            "val":DataLoader(Subset(ds_v,val.tolist()),batch_size=16,shuffle=False,
                             num_workers=0,pin_memory=True,drop_last=False)}

def figures(out,history,result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for key,name,scale in (("accuracy","accuracy_curve",100),("loss","loss_curve",1)):
        fig,ax=plt.subplots(figsize=(7,4))
        for split in ("train","val"):
            ax.plot([h["epoch"] for h in history],[h[f"{split}_{key}"]*scale for h in history],label=split.upper())
        ax.set(xlabel="Epoch",ylabel="Accuracy (%)" if scale==100 else "Cross-entropy",title=name.replace("_"," ").title())
        if key=="loss": ax.set_title("TRAIN smoothed loss; VAL standard cross-entropy")
        ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/f"{name}.png",dpi=130);plt.close(fig)
    cm=np.zeros((37,37),dtype=np.int64)
    np.add.at(cm,(result["truth"],result["pred"]),1)
    np.save(out/"val_confusion_matrix.npy",cm)
    fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(cm);fig.colorbar(im,ax=ax)
    ax.set(xlabel="Predicted breed ID",ylabel="True breed ID",title="VAL confusion matrix")
    fig.tight_layout();fig.savefig(out/"val_confusion_matrix.png",dpi=130);plt.close(fig)

def main(a):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU required.")
    verify_splits(a.splits)
    expected=generate_plan()
    plan=json.loads((a.output/"search_plan.json").read_text())
    if plan!=expected: raise ValueError("Manifest differs from frozen plan.")
    cfg=plan["trials"][a.trial-1]
    out=a.output/f"trial_{a.trial:02d}"
    out.mkdir(exist_ok=True)
    latest=out/"latest_checkpoint.pt"; best=out/"best_weights.pt"
    if (out/"summary.json").exists(): raise RuntimeError("Completed trial must not be rerun.")
    if (out/"failure.json").exists(): raise RuntimeError("Failed trial must not be rerun.")
    if best.exists() and not latest.exists(): raise RuntimeError("Orphan weights; preserve files and investigate.")
    set_seed(42)
    # T4 has no TF32; explicitly disable on all devices for strict FP32.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device("cuda")
    code_files=Path(__file__).parent
    identity={"config":cfg,"fixed":FIXED,"split_sha256":plan["split_sha256"],
              "gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),
              "torchvision":str(torchvision.__version__),"cuda":torch.version.cuda,
              "cudnn":torch.backends.cudnn.version(),
              "code_sha256":{n:sha256(code_files/n) for n in
                             ("train_convnext_random_trial.py","convnext_search_plan.py","ms2_shared.py","train_ms2_classifier_trials.py")}}
    ld=loaders(a.data_root,a.splits,cfg)
    model=create_model("convnext_tiny",pretrained=not latest.exists())
    # Dropout after Flatten, before final Linear; preserves state-dict keys.
    model.classifier[1]=nn.Sequential(model.classifier[1],nn.Dropout(cfg["dropout"]))
    model=model.to(device)
    train_loss=nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    val_loss=nn.CrossEntropyLoss()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["initial_lr"],weight_decay=cfg["weight_decay"],betas=(.9,.999),eps=1e-8)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=20,eta_min=1e-6)
    history=[]; best_acc=-1.; best_epoch=0; stale=0; elapsed=0.; start=1; best_weights=None
    if latest.exists():
        state=torch.load(latest,map_location="cpu",weights_only=True)
        if state["identity"]!=identity:
            raise RuntimeError("Resume identity mismatch (GPU, versions, code or config); reconnect to matching environment.")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"]); sched.load_state_dict(state["scheduler"])
        history=state["history"];best_acc=state["best_acc"];best_epoch=state["best_epoch"];stale=state["stale"]
        elapsed=state["elapsed"];start=state["epoch"]+1;best_weights=state["best_weights"]
        restore_rng(state["rng"],ld,device);del state
        print(f"Resuming trial {a.trial} from epoch {start}",flush=True)
    print(f"Trial {a.trial:02d} | {identity['gpu']} | {cfg}",flush=True)
    for epoch in range(start,21):
        if stale>=5: break
        tic=time.perf_counter(); model.train(); loss_sum=0.;correct=seen=0
        lr=opt.param_groups[0]["lr"]
        for x,y in ld["train"]:
            x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True)
            logits=model(x);loss=train_loss(logits,y);loss.backward();opt.step()
            loss_sum+=loss.item()*len(y); correct+=int((logits.argmax(1)==y).sum().item());seen+=len(y)
        v=evaluate(model,ld["val"],val_loss,device)
        assert seen==2944 and len(v["truth"])==736 and math.isfinite(v["loss"])
        history.append({"epoch":epoch,"lr":lr,"train_loss":loss_sum/seen,"train_accuracy":correct/seen,
                        "val_loss":v["loss"],"val_accuracy":v["accuracy"],"val_macro_f1":v["macro_f1"]})
        if v["accuracy"]>best_acc:
            best_acc=v["accuracy"];best_epoch=epoch;stale=0
            best_weights={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
        else: stale+=1
        sched.step();sync_if_cuda(device);elapsed+=time.perf_counter()-tic
        atomic_save({"identity":identity,"epoch":epoch,"model":model.state_dict(),"optimizer":opt.state_dict(),
                     "scheduler":sched.state_dict(),"history":history,"best_acc":best_acc,"best_epoch":best_epoch,
                     "best_weights":best_weights,"stale":stale,"elapsed":elapsed,"rng":rng_state(ld,device)},latest)
        write_history(history,out)
        print(f"epoch {epoch:02d} | TRAIN {correct/seen:.2%} | VAL {v['accuracy']:.2%} | F1 {v['macro_f1']:.2%} | best epoch {best_epoch}",flush=True)
    assert best_weights is not None and history
    atomic_save(best_weights,best)
    model.load_state_dict(best_weights)
    # Warm up before measuring forward-only timing at fixed batch 16.
    model.eval()
    with torch.inference_mode():
        dummy=torch.zeros(16,3,224,224,device=device)
        for _ in range(10): model(dummy)
        sync_if_cuda(device)
        del dummy
    v=evaluate(model,ld["val"],val_loss,device,time_forward=True)
    assert len(v["truth"])==736 and abs(v["accuracy"]-best_acc)<1e-12
    np.save(out/"val_predictions.npy",v["pred"]);np.save(out/"val_labels.npy",v["truth"])
    figures(out,history,v);write_history(history,out)
    total,trainable=count_params(model)
    summary={**cfg,"status":"completed","model":"convnext_tiny","selection_dataset":"VAL",
             "val_accuracy":v["accuracy"],"val_macro_f1":v["macro_f1"],
             "correct_predictions":int((v["pred"]==v["truth"]).sum()),"best_epoch":best_epoch,
             "epochs_completed":len(history),"training_seconds":elapsed,
             "inference_ms_per_image":v["inference_ms_per_image"],"inference_batch_size":16,
             "parameters":total,"trainable_parameters":trainable,"model_size_mib":best.stat().st_size/2**20,
             "checkpoint_sha256":sha256(best),"checkpoint":"best_weights.pt",
             "environment":identity,"test_evaluated":False,
             "inference_scope":"synchronized GPU VAL forward pass; warmup; excludes transfers and loading",
             "training_scope":"sum of epoch training, validation and best-weight copy; excludes checkpoint writes, setup and final evaluation"}
    atomic_json(out/"summary.json",summary)
    # Keep every best checkpoint. Delete only the redundant recovery state after all outputs succeed.
    latest.unlink(missing_ok=True)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trial",required=True,type=int,choices=range(1,31))
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--splits",required=True,type=Path)
    p.add_argument("--data-root",required=True,type=Path)
    a=p.parse_args()
    try: main(a)
    except torch.cuda.OutOfMemoryError as e:
        gc.collect()
        atomic_json(a.output/f"trial_{a.trial:02d}"/"failure.json",
                    {"trial":a.trial,"status":"failed_oom","error":str(e),"test_evaluated":False})
        print("GPU OOM; recorded trial failure. No silent hyperparameter changes.",flush=True)
        raise SystemExit(42)
