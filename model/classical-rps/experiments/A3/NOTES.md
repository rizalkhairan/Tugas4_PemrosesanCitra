# Experiment A3

Oracle crop HOG + RBF SVM

## Configuration

```json
{
  "stage": "classifier",
  "description": "Oracle crop HOG + RBF SVM",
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
  "id": "A3",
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
  "accuracy": 0.7753623188405797,
  "macro_f1": 0.7754171183343694,
  "failures": 0,
  "per_class": {
    "paper": {
      "precision": 0.6808510638297872,
      "recall": 0.6956521739130435,
      "f1": 0.6881720430107527,
      "support": 46
    },
    "rock": {
      "precision": 0.9347826086956522,
      "recall": 0.9347826086956522,
      "f1": 0.9347826086956522,
      "support": 46
    },
    "scissors": {
      "precision": 0.7111111111111111,
      "recall": 0.6956521739130435,
      "f1": 0.7032967032967034,
      "support": 46
    }
  },
  "mean_processing_ms": 6.468910869021994
}
```
