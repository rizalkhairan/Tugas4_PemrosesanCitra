from __future__ import annotations
import argparse,csv,json,time
from pathlib import Path
import cv2,numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay,confusion_matrix
from scripts.train_classical_rps import ROOT,limited,score_metrics
from src.cv.rps_artifacts import load_artifact
from src.cv.rps_data import default_dataset_root,load_record,load_records
from src.cv.rps_detection import detect_hand
from src.cv.rps_features import FeatureConfig,crop_box,extract_features

def main():
    p=argparse.ArgumentParser(description="Evaluate a frozen classical RPS artifact"); p.add_argument("--experiment"); p.add_argument("--split",choices=["valid","test"],default="test"); p.add_argument("--dataset-root",type=Path,default=default_dataset_root(ROOT)); p.add_argument("--artifact-root",type=Path,default=ROOT/"model"/"classical-rps"); p.add_argument("--output-root",type=Path,default=ROOT/"outputs"/"classical-rps"); p.add_argument("--max-images",type=int,help="Class-balanced smoke-test limit; never use for final results"); a=p.parse_args()
    if a.experiment: experiment=a.experiment.upper()
    else: experiment=json.loads((a.artifact_root/"selected.json").read_text())["experiment_id"]
    bundle=load_artifact(a.artifact_root/"experiments"/experiment/"model.joblib")
    if bundle["kind"]!="end_to_end": raise ValueError("Final evaluation requires a C-series end-to-end artifact")
    cb,db=bundle["classifier"],bundle["detector"]; cf=FeatureConfig(**cb["feature"]); df=FeatureConfig(**db["feature"])
    truth=[];pred=[];rows=[];times=[]
    records=load_records(a.dataset_root,a.split)
    if a.max_images: records=limited(records,a.max_images)
    for r in records:
        loaded=load_record(r); started=time.perf_counter(); d,_=detect_hand(loaded.image,db["model"],df,db["scan"]); value=-1
        if d: value=int(cb["model"].predict(extract_features(crop_box(loaded.image,d.box),cf).reshape(1,-1))[0])
        ms=(time.perf_counter()-started)*1000; truth.append(r.class_id);pred.append(value);times.append(ms);rows.append({"image":r.image_path.name,"truth":r.class_id,"prediction":value,"failure":int(value<0),"processing_ms":f"{ms:.3f}"})
    metrics=score_metrics(truth,pred); metrics.update({"experiment":experiment,"split":a.split,"count":len(rows),"mean_processing_ms":float(np.mean(times)),"median_processing_ms":float(np.median(times)),"p95_processing_ms":float(np.percentile(times,95))})
    out=a.output_root/experiment/a.split; out.mkdir(parents=True,exist_ok=True)
    with (out/"predictions.csv").open("w",newline="",encoding="utf-8") as f: w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    matrix=confusion_matrix(truth,pred,labels=[0,1,2,-1]); fig,ax=plt.subplots(figsize=(6,5)); ConfusionMatrixDisplay(matrix,display_labels=["paper","rock","scissors","failure"]).plot(ax=ax,cmap="Blues",colorbar=False); fig.tight_layout();fig.savefig(out/"confusion-matrix.png",dpi=180);plt.close(fig)
    print(json.dumps(metrics,indent=2)); print(f"Saved evaluation to {out}")
if __name__=="__main__": main()
