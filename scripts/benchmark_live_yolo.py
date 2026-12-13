from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from scripts.train_live_yolo import ROOT, TASKS, records
from src.cv.yolo_live_models import load_live_spec


def benchmark(model: YOLO, images: list[str], imgsz: int, conf: float, iou: float, nms: bool | None, warmup: int, repeats: int) -> dict[str, float]:
    for _ in range(warmup): model.predict(images[0], imgsz=imgsz, conf=conf, iou=iou, nms=nms, verbose=False)
    values = []
    for _ in range(repeats):
        for image in images:
            started = time.perf_counter(); model.predict(image, imgsz=imgsz, conf=conf, iou=iou, nms=nms, verbose=False); values.append((time.perf_counter() - started) * 1000)
    data = np.asarray(values)
    return {"mean_ms": float(data.mean()), "median_ms": float(np.median(data)), "p95_ms": float(np.percentile(data, 95)), "fps_from_median": float(1000 / np.median(data)), "samples": int(data.size)}


def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--task",choices=["gestures","cards"],required=True); p.add_argument("--images",type=int,default=20); p.add_argument("--warmup",type=int,default=5); p.add_argument("--repeats",type=int,default=2); p.add_argument("--output",type=Path); a=p.parse_args()
    spec=load_live_spec(ROOT,a.task); dataset=TASKS[a.task]["dataset"]; images=[str(path) for path,_ in records(dataset,"valid")[:a.images]]
    candidates=[("L0-yolo26s", ROOT/"model"/("rocks-paper-scissors.pt" if a.task=="gestures" else "playing-cards.pt"),640,None),("selected",spec.weights,spec.imgsz,spec.nms),("selected-640",spec.weights,640,spec.nms),("selected-nms-free",spec.weights,spec.imgsz,False)]
    results=[]
    for name,weights,imgsz,nms in candidates:
        result=benchmark(YOLO(weights),images,imgsz,spec.confidence,spec.iou,nms,a.warmup,a.repeats); result.update({"candidate":name,"weights":str(weights),"imgsz":imgsz,"nms":nms});results.append(result);print(name,result)
    output=a.output or ROOT/"model"/"yolo-live"/f"benchmark-{a.task}.json";output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(results,indent=2)+"\n");print(f"Saved {output}")
if __name__=="__main__": main()
