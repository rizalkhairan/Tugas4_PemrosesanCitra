from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score
from ultralytics import YOLO

from scripts.train_live_yolo import ROOT, TASKS, records, top_predictions
from src.cv.yolo_live_models import load_live_spec


def main() -> None:
    parser=argparse.ArgumentParser(description="Final frozen evaluation of a selected live YOLO model"); parser.add_argument("--task",choices=["gestures","cards"],required=True); parser.add_argument("--split",choices=["valid","test"],default="test"); parser.add_argument("--device",default="cpu"); parser.add_argument("--output-root",type=Path,default=ROOT/"outputs"/"yolo-live"); args=parser.parse_args()
    spec=load_live_spec(ROOT,args.task); dataset=TASKS[args.task]["dataset"]; items=records(dataset,args.split); model=YOLO(spec.weights); labels,scores=top_predictions(model,items,spec.imgsz,8,spec.confidence,spec.iou); truth=[label for _,label in items]; predicted=[label if score>=spec.confidence else -1 for label,score in zip(labels,scores,strict=True)]
    runtime=spec.weights.parent/"runtime-data.yaml"; detection=model.val(data=str(runtime if runtime.is_file() else dataset/"data.yaml"),split=args.split,imgsz=spec.imgsz,device=args.device,iou=spec.iou,plots=True)
    metrics={"task":args.task,"split":args.split,"experiment":spec.experiment_id,"accuracy":float(accuracy_score(truth,predicted)),"macro_f1":float(f1_score(truth,predicted,labels=list(range(len(model.names))),average="macro",zero_division=0)),"missed":predicted.count(-1),"mAP50":float(detection.box.map50),"mAP50_95":float(detection.box.map)}
    out=args.output_root/args.task/spec.experiment_id/args.split;out.mkdir(parents=True,exist_ok=True);(out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    with (out/"predictions.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=("image","truth","prediction","confidence"));writer.writeheader()
        for (path,target),prediction,score in zip(items,predicted,scores,strict=True):writer.writerow({"image":path.name,"truth":target,"prediction":prediction,"confidence":score})
    print(json.dumps(metrics,indent=2));print(f"Saved {out}")
if __name__=="__main__":main()
