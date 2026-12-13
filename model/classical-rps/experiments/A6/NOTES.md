# Experiment A6

Oracle crop HOG + jittered train boxes + RBF SVM

## Configuration

```json
{
  "stage": "classifier",
  "description": "Oracle crop HOG + jittered train boxes + RBF SVM",
  "roi": "oracle",
  "feature": {
    "size": 128,
    "orientations": 9,
    "pixels_per_cell": 8,
    "cells_per_block": 2,
    "clahe": false,
    "lbp": false,
    "shape": false,
    "letterbox": "gray"
  },
  "classifier": {
    "kernel": "rbf",
    "C": 10.0,
    "gamma": "scale"
  },
  "jitter": 2,
  "id": "A6",
  "scan": {
    "max_long_side": 800,
    "area_fractions": [
      0.03,
      0.05,
      0.08,
      0.12,
      0.18,
      0.27,
      0.4
    ],
    "stride_fraction": 0.15,
    "minimum_stride": 8,
    "score_threshold": 0.0,
    "nms_iou": 0.4,
    "proposal_mode": "full"
  },
  "padding": 0.1,
  "negatives_per_image": 6
}
```

## Validation metrics

```json
{
  "accuracy": 0.7898550724637681,
  "macro_f1": 0.7882472137791288,
  "failures": 0,
  "per_class": {
    "paper": {
      "precision": 0.6730769230769231,
      "recall": 0.7608695652173914,
      "f1": 0.7142857142857143,
      "support": 46
    },
    "rock": {
      "precision": 0.9166666666666666,
      "recall": 0.9565217391304348,
      "f1": 0.9361702127659575,
      "support": 46
    },
    "scissors": {
      "precision": 0.7894736842105263,
      "recall": 0.6521739130434783,
      "f1": 0.7142857142857143,
      "support": 46
    }
  },
  "mean_processing_ms": 11.048192033490192
}
```
