"""Frozen reproducible random-search manifest; no ML imports and no TEST access."""
from __future__ import annotations
import argparse, csv, hashlib, json, random
from pathlib import Path

SEARCH_SEED = 20261222
MODEL_SEED = 42
MAX_TRIALS = 30
REFERENCE = {"architecture":"convnext_tiny","trial":6,"val_accuracy":711/736,
             "val_macro_f1":0.9661944986525731,"initial_lr":5e-5,"weight_decay":1e-4,
             "batch_size":16,"dropout":0.0,"label_smoothing":0.0,"augmentation_strength":1.0,
             "checkpoint_sha256":"7a8bacb08086951426377b9c841419d3cdf187381bca04877e2e0e3554617a4a"}
SPLIT_SHA256 = {
    "train":"d76e09cfaa5043fc418ffa199790d486f8ab3fa5cfd31c0fa6d0fc7aae647f99",
    "val":"b8cece2fc4fdfa5d31b5cd72460f47f17af36894a59fe8c87d804a118fea6bea",
    "test":"f745792ffd2896bb588345d6261ff62f0a7c7ac2721533ba61d691e59d5a162a"}
SPACE = {"initial_lr":{"distribution":"log_uniform","low":2e-5,"high":1e-4},
         "weight_decay":{"distribution":"log_uniform","low":1e-5,"high":1e-2},
         "batch_size":[8,16,32],"dropout":[0.0,0.1,0.2],
         "label_smoothing":[0.0,0.05,0.1],"augmentation_strength":[0.5,1.0,1.5]}
FIXED = {"model":"convnext_tiny","weights":"ImageNet-1K V1","seed":MODEL_SEED,
         "optimizer":"AdamW","max_epochs":20,"patience":5,"scheduler":"CosineAnnealingLR",
         "scheduler_t_max":20,"scheduler_eta_min":1e-6,"precision":"FP32","image_size":224,
         "horizontal_flip_probability":0.5,"checkpoint_tie":"earliest epoch at highest VAL accuracy"}

def generate_plan():
    rng=random.Random(SEARCH_SEED)
    trials=[]
    for i in range(1,MAX_TRIALS+1):
        row={"trial":i,"initial_lr":float(f"{10**rng.uniform(-4.698970004336019,-4):.10g}"),
             "weight_decay":float(f"{10**rng.uniform(-5,-2):.10g}"),
             **{key:rng.choice(SPACE[key]) for key in ("batch_size","dropout","label_smoothing","augmentation_strength")}}
        trials.append(row)
    assert len({tuple(v for k,v in t.items() if k!="trial") for t in trials})==MAX_TRIALS
    return {"schema_version":1,"search_seed":SEARCH_SEED,"space":SPACE,"fixed":FIXED,
            "split_sha256":SPLIT_SHA256,"reference":REFERENCE,"trials":trials}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def verify_splits(root):
    for name,value in SPLIT_SHA256.items():
        if sha256(Path(root)/f"{name}_indices.npy")!=value:
            raise ValueError(f"Split fingerprint mismatch: {name}")

def atomic_json(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(p)

def init_plan(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    path=root/"search_plan.json"; plan=generate_plan()
    if path.exists():
        if json.loads(path.read_text())!=plan: raise ValueError("Existing plan differs; never overwrite it.")
    else: atomic_json(path,plan)
    p=root/"planned_trials.csv"
    tmp=p.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(plan["trials"][0])); wr.writeheader();wr.writerows(plan["trials"])
    tmp.replace(p)
    return plan

def choose_candidate(summaries):
    # Prefer reference if tied on both primary and secondary metrics.
    # Timing from different devices/batches is not a fair tie-breaker.
    candidates=[dict(REFERENCE,source="initial_reference",trial=6)]
    candidates += [dict(s,source="random_search") for s in summaries]
    return max(candidates,key=lambda t:(round(t["val_accuracy"]*736),t["val_macro_f1"]))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True,type=Path);p.add_argument("--splits",required=True,type=Path)
    a=p.parse_args();verify_splits(a.splits);plan=init_plan(a.output)
    print(json.dumps(plan["trials"][:3],indent=2))
