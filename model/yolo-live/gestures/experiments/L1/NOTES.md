# gestures L1

YOLO26n live candidate trained from `yolo26n.pt`.

```json
{
  "schema_version": 1,
  "task": "gestures",
  "experiment_id": "L1",
  "base_model": "yolo26n.pt",
  "train_imgsz": 640,
  "live_imgsz": 512,
  "batch": 4,
  "epochs": 50,
  "patience": 10,
  "seed": 4073,
  "iou": 0.7,
  "nms": null,
  "max_det": 5
}
```

```json
{
  "accuracy": 0.9637681159420289,
  "macro_f1": 0.9639738084831032,
  "missed": 0,
  "mAP50": 0.9859170556299501,
  "mAP50_95": 0.7257757801977244,
  "selected_confidence": 0.1,
  "threshold_macro_f1": {
    "0.1": 0.9639738084831032,
    "0.15": 0.9600582483877678,
    "0.2": 0.9600582483877678,
    "0.25": 0.9600582483877678,
    "0.3": 0.9600582483877678,
    "0.4": 0.9600582483877678,
    "0.5": 0.9634177108737702,
    "0.6": 0.9556753881123954
  }
}
```
