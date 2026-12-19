# cards L1

Finalized YOLO26n checkpoint for live inference.

```json
{
  "schema_version": 1,
  "task": "cards",
  "experiment_id": "L1",
  "base_model": "yolo26n.pt",
  "train_imgsz": 640,
  "live_imgsz": 640,
  "batch": 4,
  "seed": 4073,
  "iou": 0.7,
  "nms": null,
  "max_det": 50,
  "training_target_epochs": 50,
  "training_completed_epochs": 23,
  "selected_epoch": 18,
  "training_completed": false
}
```

```json
{
  "accuracy": 0.9971153846153846,
  "macro_f1": 0.9971099635363486,
  "missed": 0,
  "mAP50": 1.0,
  "mAP50_95": 0.9998819497334348,
  "selected_confidence": 0.1,
  "threshold_macro_f1": {
    "0.1": 0.9971099635363486,
    "0.15": 0.9971099635363486,
    "0.2": 0.9971099635363486,
    "0.25": 0.9966168668894058,
    "0.3": 0.9966168668894058,
    "0.4": 0.9966168668894058,
    "0.5": 0.9956306735955202,
    "0.6": 0.9941013777046166
  }
}
```
