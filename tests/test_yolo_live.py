import json
from pathlib import Path
from src.cv.live_yolo import LiveState,LiveYoloSession,_DetectionOverlay,_detections_match
from src.cv.yolo_live_models import load_live_spec

def test_registry_loads_selected_model(tmp_path:Path):
    root=tmp_path; live=root/"model"/"yolo-live"; weights=live/"gestures"/"experiments"/"L1"/"best.pt";weights.parent.mkdir(parents=True);weights.write_bytes(b"model")
    (live/"selected-live.json").write_text(json.dumps({"schema_version":1,"gestures":{"experiment_id":"L1","weights":"gestures/experiments/L1/best.pt","imgsz":512,"conf":.2,"iou":.7,"max_det":5,"nms":None}}))
    spec=load_live_spec(root,"gestures");assert spec.experiment_id=="L1" and spec.imgsz==512 and spec.weights==weights

def test_registry_missing_task_uses_that_tasks_fallback(tmp_path:Path):
    root=tmp_path; live=root/"model"/"yolo-live"; live.mkdir(parents=True)
    (live/"selected-live.json").write_text(json.dumps({"schema_version":1,"gestures":{"experiment_id":"L1","weights":"gestures/best.pt","imgsz":512,"conf":.1,"iou":.7,"max_det":5}}))
    fallback=root/"model"/"playing-cards.pt"; fallback.write_bytes(b"model")
    spec=load_live_spec(root,"cards")
    assert spec.fallback and spec.weights==fallback and spec.imgsz==640

def test_missing_selected_weights_uses_fallback(tmp_path:Path):
    root=tmp_path; live=root/"model"/"yolo-live"; live.mkdir(parents=True)
    (live/"selected-live.json").write_text(json.dumps({"schema_version":1,"cards":{"experiment_id":"L1","weights":"cards/missing.pt","imgsz":640,"conf":.1,"iou":.7,"max_det":50}}))
    fallback=root/"model"/"playing-cards.pt"; fallback.write_bytes(b"model")
    assert load_live_spec(root,"cards").fallback

def test_session_stop_is_idempotent(tmp_path:Path):
    session=LiveYoloSession(tmp_path);session.stop();session.stop();assert session.state==LiveState.STOPPED

def _overlay(classes:tuple[int,...]):
    count=len(classes)
    return _DetectionOverlay(1,0.0,tuple((0,0,10,10) for _ in classes),classes,tuple(str(c) for c in classes),tuple(.9 for _ in classes))

def test_detection_stability_uses_class_counts_not_order():
    assert _detections_match(_overlay((0,1)),_overlay((1,0)))
    assert not _detections_match(_overlay((0,1)),_overlay((0,0)))
    assert not _detections_match(None,_overlay(()))
