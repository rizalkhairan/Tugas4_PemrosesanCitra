from __future__ import annotations

import argparse, json, time
from pathlib import Path
import cv2, numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from src.cv.rps_artifacts import load_artifact, save_artifact
from src.cv.rps_data import audit_dataset, default_dataset_root, load_record, load_records
from src.cv.rps_detection import detect_hand
from src.cv.rps_experiments import EXPERIMENTS, resolved_experiment
from src.cv.rps_features import FeatureConfig, crop_box, extract_features
from src.cv.rps_geometry import Box, intersection_over_union, jitter_box, square_box

ROOT = Path(__file__).resolve().parents[1]

def fc(c): return FeatureConfig(**c["feature"])
def classifier(c):
    s=c["classifier"]
    return make_pipeline(StandardScaler(), SVC(kernel=s["kernel"], C=float(s["C"]), gamma=s.get("gamma","scale"), class_weight="balanced"))

def score_metrics(y, p):
    precision,recall,f1,support=precision_recall_fscore_support(y,p,labels=[0,1,2],average=None,zero_division=0)
    names=("paper","rock","scissors")
    return {"accuracy":float(accuracy_score(y,p)),"macro_f1":float(f1_score(y,p,labels=[0,1,2],average="macro",zero_division=0)),"failures":sum(v<0 for v in p),"per_class":{n:{"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i]),"support":int(support[i])} for i,n in enumerate(names)}}

def roi(loaded,c,rng=None):
    if c["roi"]=="whole": return loaded.image
    b=square_box(loaded.box,loaded.image.shape[1],loaded.image.shape[0],float(c["padding"]))
    if rng is not None: b=jitter_box(b,loaded.image.shape[1],loaded.image.shape[0],rng)
    return crop_box(loaded.image,b)

def train_classifier(c,train,valid,seed):
    feature=fc(c); rng=np.random.default_rng(seed); x=[]; y=[]
    for r in train:
        loaded=load_record(r); x.append(extract_features(roi(loaded,c),feature)); y.append(r.class_id)
        for _ in range(int(c.get("jitter",0))): x.append(extract_features(roi(loaded,c,rng),feature)); y.append(r.class_id)
    model=classifier(c); model.fit(np.vstack(x),y); truth=[]; pred=[]; rows=[]; times=[]
    for r in valid:
        loaded=load_record(r); t=time.perf_counter(); value=int(model.predict(extract_features(roi(loaded,c),feature).reshape(1,-1))[0]); ms=(time.perf_counter()-t)*1000
        truth.append(r.class_id); pred.append(value); times.append(ms); rows.append({"image":r.image_path.name,"truth":r.class_id,"prediction":value,"processing_ms":f"{ms:.3f}"})
    metrics=score_metrics(truth,pred); metrics["mean_processing_ms"]=float(np.mean(times))
    return {"schema_version":1,"kind":"classifier","model":model,"feature":c["feature"],"config":c},metrics,rows

def negative_boxes(loaded,count,rng,difficult):
    h,w=loaded.image.shape[:2]; candidates=[]
    for _ in range(count*20):
        side=int(rng.uniform(.15,.50)*min(w,h)); x=int(rng.integers(0,max(1,w-side+1))); y=int(rng.integers(0,max(1,h-side+1))); b=Box(x,y,x+side,y+side)
        if intersection_over_union(b,loaded.box)>=.05: continue
        value=0.0
        if difficult:
            gray=cv2.cvtColor(crop_box(loaded.image,b),cv2.COLOR_RGB2GRAY); value=float(cv2.Canny(gray,80,160).mean())
        candidates.append((value,b))
    return [b for _,b in sorted(candidates,key=lambda z:z[0],reverse=True)[:count]]

def fit_detector(pos,neg):
    model=make_pipeline(StandardScaler(),LinearSVC(C=1,class_weight="balanced",dual="auto",max_iter=10000)); model.fit(np.vstack([*pos,*neg]),[1]*len(pos)+[0]*len(neg)); return model

def train_detector(c,train,valid,seed):
    feature=fc(c); rng=np.random.default_rng(seed); pos=[]; neg=[]; loaded_train=[load_record(r) for r in train]
    for loaded in loaded_train:
        b=square_box(loaded.box,loaded.image.shape[1],loaded.image.shape[0],float(c["padding"])); pos.append(extract_features(crop_box(loaded.image,b),feature))
        neg.extend(extract_features(crop_box(loaded.image,b),feature) for b in negative_boxes(loaded,int(c["negatives_per_image"]),rng,bool(c.get("difficult_negatives"))))
    model=fit_detector(pos,neg); mining={**c["scan"],"score_threshold":0.0,"stride_fraction":max(.2,float(c["scan"]["stride_fraction"]))}
    for _ in range(int(c.get("hard_rounds",0))):
        hard=[]
        for loaded in loaded_train:
            _,ds=detect_hand(loaded.image,model,feature,mining)
            for d in ds[:2]:
                if intersection_over_union(d.box,loaded.box)<.1: hard.append(extract_features(crop_box(loaded.image,d.box),feature))
        if not hard: break
        neg.extend(hard); model=fit_detector(pos,neg)
    ious=[]; rows=[]; times=[]
    for r in valid:
        loaded=load_record(r); t=time.perf_counter(); d,_=detect_hand(loaded.image,model,feature,c["scan"]); ms=(time.perf_counter()-t)*1000; value=intersection_over_union(d.box,loaded.box) if d else 0.0
        ious.append(value); times.append(ms); rows.append({"image":r.image_path.name,"iou":f"{value:.6f}","detected":int(d is not None),"score":f"{d.score:.6f}" if d else "","processing_ms":f"{ms:.3f}"})
    a=np.asarray(ious); metrics={"recall_iou_0_3":float(np.mean(a>=.3)),"recall_iou_0_5":float(np.mean(a>=.5)),"mean_iou":float(a.mean()),"failures":int(np.sum(a==0)),"mean_processing_ms":float(np.mean(times)),"positive_count":len(pos),"negative_count":len(neg)}
    return {"schema_version":1,"kind":"detector","model":model,"feature":c["feature"],"scan":c["scan"],"config":c},metrics,rows

def best(root,stage,metric):
    found=[]
    for key,d in EXPERIMENTS.items():
        p=root/"experiments"/key/"metrics.json"
        if d["stage"]==stage and p.is_file(): found.append((float(json.loads(p.read_text())[metric]),key))
    if not found: raise RuntimeError(f"No completed {stage} experiment")
    return max(found)[1]

def train_end(c,valid,root):
    ci=str(c.get("classifier_ref") or best(root,"classifier","macro_f1")); di=str(c.get("detector_ref") or best(root,"detector","recall_iou_0_3"))
    cb=load_artifact(root/"experiments"/ci/"model.joblib"); db=load_artifact(root/"experiments"/di/"model.joblib"); cf=FeatureConfig(**cb["feature"]); df=FeatureConfig(**db["feature"])
    truth=[]; pred=[]; rows=[]; times=[]
    for r in valid:
        loaded=load_record(r); t=time.perf_counter(); d,_=detect_hand(loaded.image,db["model"],df,db["scan"]); value=-1
        if d: value=int(cb["model"].predict(extract_features(crop_box(loaded.image,d.box),cf).reshape(1,-1))[0])
        ms=(time.perf_counter()-t)*1000; truth.append(r.class_id); pred.append(value); times.append(ms); rows.append({"image":r.image_path.name,"truth":r.class_id,"prediction":value,"detected":int(d is not None),"processing_ms":f"{ms:.3f}"})
    metrics=score_metrics(truth,pred); metrics.update({"mean_processing_ms":float(np.mean(times)),"classifier_experiment":ci,"detector_experiment":di})
    return {"schema_version":1,"kind":"end_to_end","classifier":cb,"detector":db,"classifier_experiment":ci,"detector_experiment":di,"config":c},metrics,rows

def ids(value):
    if value.lower()=="all": return list(EXPERIMENTS)
    if value.upper() in {"A","B","C"}: return [k for k in EXPERIMENTS if k.startswith(value.upper())]
    result=[x.strip().upper() for x in value.split(",")]; unknown=set(result)-set(EXPERIMENTS)
    if unknown: raise ValueError(f"Unknown experiments: {sorted(unknown)}")
    return result

def limited(records,count):
    per_class=max(1,count//3); chosen=[]
    for class_id in (0,1,2): chosen.extend([r for r in records if r.class_id==class_id][:per_class])
    return chosen

def main():
    p=argparse.ArgumentParser(); p.add_argument("--experiments",default="all"); p.add_argument("--dataset-root",type=Path,default=default_dataset_root(ROOT)); p.add_argument("--artifact-root",type=Path,default=ROOT/"model"/"classical-rps"); p.add_argument("--seed",type=int,default=4073); p.add_argument("--max-images",type=int); p.add_argument("--overwrite",action="store_true"); a=p.parse_args()
    audit=audit_dataset(a.dataset_root); train=load_records(a.dataset_root,"train"); valid=load_records(a.dataset_root,"valid")
    if a.max_images: train=limited(train,a.max_images); valid=limited(valid,a.max_images)
    a.artifact_root.mkdir(parents=True,exist_ok=True)
    for key in ids(a.experiments):
        target=a.artifact_root/"experiments"/key/"model.joblib"
        if target.exists() and not a.overwrite: print(f"SKIP {key}: already exists"); continue
        c=resolved_experiment(key); print(f"RUN {key}: {c['description']}",flush=True)
        if c["stage"]=="classifier": bundle,metrics,rows=train_classifier(c,train,valid,a.seed)
        elif c["stage"]=="detector": bundle,metrics,rows=train_detector(c,train,valid,a.seed)
        else: bundle,metrics,rows=train_end(c,valid,a.artifact_root)
        directory=save_artifact(a.artifact_root,key,bundle,c,metrics,{"seed":a.seed,"dataset_fingerprint":audit["fingerprint"],"train_records":len(train),"validation_records":len(valid)},rows); print(f"SAVED {key}: {directory} {metrics}",flush=True)
    completed=[(json.loads((a.artifact_root/"experiments"/k/"metrics.json").read_text())["macro_f1"],k) for k in EXPERIMENTS if k.startswith("C") and (a.artifact_root/"experiments"/k/"metrics.json").is_file()]
    if completed:
        _,chosen=max(completed); (a.artifact_root/"selected.json").write_text(json.dumps({"schema_version":1,"experiment_id":chosen,"artifact":f"experiments/{chosen}/model.joblib"},indent=2)+"\n"); print(f"SELECTED {chosen} for GUI")

if __name__=="__main__": main()
