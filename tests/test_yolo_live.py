import json
from pathlib import Path
from src.cv.live_yolo import LiveState,LiveYoloSession
from src.cv.yolo_live_models import load_live_spec

def test_registry_loads_selected_model(tmp_path:Path):
    root=tmp_path; live=root/"model"/"yolo-live"; weights=live/"gestures"/"experiments"/"L1"/"best.pt";weights.parent.mkdir(parents=True);weights.write_bytes(b"model")
    (live/"selected-live.json").write_text(json.dumps({"schema_version":1,"gestures":{"experiment_id":"L1","weights":"gestures/experiments/L1/best.pt","imgsz":512,"conf":.2,"iou":.7,"max_det":5,"nms":None}}))
    spec=load_live_spec(root,"gestures");assert spec.experiment_id=="L1" and spec.imgsz==512 and spec.weights==weights

def test_session_stop_is_idempotent(tmp_path:Path):
    session=LiveYoloSession(tmp_path);session.stop();session.stop();assert session.state==LiveState.STOPPED
