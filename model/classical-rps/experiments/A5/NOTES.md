# Experiment A5

Oracle crop HOG + shape descriptors + RBF SVM

## Configuration

```json
{
  "stage": "classifier",
  "description": "Oracle crop HOG + shape descriptors + RBF SVM",
  "roi": "oracle",
  "feature": {
    "size": 128,
    "orientations": 9,
    "pixels_per_cell": 8,
    "cells_per_block": 2,
    "clahe": false,
    "lbp": false,
    "shape": true,
    "letterbox": "gray"
  },
  "classifier": {
    "kernel": "rbf",
    "C": 10.0,
    "gamma": "scale"
  },
  "id": "A5",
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
  "accuracy": 0.7681159420289855,
  "macro_f1": 0.7681741871381095,
  "failures": 0,
  "per_class": {
    "paper": {
      "precision": 0.6666666666666666,
      "recall": 0.6956521739130435,
      "f1": 0.6808510638297872,
      "support": 46
    },
    "rock": {
      "precision": 0.9347826086956522,
      "recall": 0.9347826086956522,
      "f1": 0.9347826086956522,
      "support": 46
    },
    "scissors": {
      "precision": 0.7045454545454546,
      "recall": 0.6739130434782609,
      "f1": 0.6888888888888889,
      "support": 46
    }
  },
  "mean_processing_ms": 6.587988411015629
}
```
