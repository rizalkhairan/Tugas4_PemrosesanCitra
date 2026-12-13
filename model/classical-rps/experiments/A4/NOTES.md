# Experiment A4

Oracle crop HOG + LBP + RBF SVM

## Configuration

```json
{
  "stage": "classifier",
  "description": "Oracle crop HOG + LBP + RBF SVM",
  "roi": "oracle",
  "feature": {
    "size": 128,
    "orientations": 9,
    "pixels_per_cell": 8,
    "cells_per_block": 2,
    "clahe": false,
    "lbp": true,
    "shape": false,
    "letterbox": "gray"
  },
  "classifier": {
    "kernel": "rbf",
    "C": 10.0,
    "gamma": "scale"
  },
  "id": "A4",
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
  "macro_f1": 0.7699074074074074,
  "failures": 0,
  "per_class": {
    "paper": {
      "precision": 0.66,
      "recall": 0.717391304347826,
      "f1": 0.6875,
      "support": 46
    },
    "rock": {
      "precision": 0.9545454545454546,
      "recall": 0.9130434782608695,
      "f1": 0.9333333333333333,
      "support": 46
    },
    "scissors": {
      "precision": 0.7045454545454546,
      "recall": 0.6739130434782609,
      "f1": 0.6888888888888889,
      "support": 46
    }
  },
  "mean_processing_ms": 11.250266663568175
}
```
