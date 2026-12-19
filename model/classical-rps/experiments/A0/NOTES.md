# Experiment A0

Whole-image HOG + linear SVM baseline

## Configuration

```json
{
  "stage": "classifier",
  "description": "Whole-image HOG + linear SVM baseline",
  "roi": "whole",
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
    "kernel": "linear",
    "C": 1.0
  },
  "id": "A0",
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
  "accuracy": 0.5507246376811594,
  "macro_f1": 0.5496699325967619,
  "failures": 0,
  "per_class": {
    "paper": {
      "precision": 0.5227272727272727,
      "recall": 0.5,
      "f1": 0.5111111111111111,
      "support": 46
    },
    "rock": {
      "precision": 0.5172413793103449,
      "recall": 0.6521739130434783,
      "f1": 0.5769230769230769,
      "support": 46
    },
    "scissors": {
      "precision": 0.6388888888888888,
      "recall": 0.5,
      "f1": 0.5609756097560976,
      "support": 46
    }
  },
  "mean_processing_ms": 6.085497102754164
}
```
