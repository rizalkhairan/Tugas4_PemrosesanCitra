# Experiment A2

Oracle crop HOG + CLAHE + linear SVM

## Configuration

```json
{
  "stage": "classifier",
  "description": "Oracle crop HOG + CLAHE + linear SVM",
  "roi": "oracle",
  "feature": {
    "size": 128,
    "orientations": 9,
    "pixels_per_cell": 8,
    "cells_per_block": 2,
    "clahe": true,
    "lbp": false,
    "shape": false,
    "letterbox": "gray"
  },
  "classifier": {
    "kernel": "linear",
    "C": 1.0
  },
  "id": "A2",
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
  "accuracy": 0.7101449275362319,
  "macro_f1": 0.7092578607305114,
  "failures": 0,
  "per_class": {
    "paper": {
      "precision": 0.6222222222222222,
      "recall": 0.6086956521739131,
      "f1": 0.6153846153846154,
      "support": 46
    },
    "rock": {
      "precision": 0.851063829787234,
      "recall": 0.8695652173913043,
      "f1": 0.8602150537634409,
      "support": 46
    },
    "scissors": {
      "precision": 0.6521739130434783,
      "recall": 0.6521739130434783,
      "f1": 0.6521739130434783,
      "support": 46
    }
  },
  "mean_processing_ms": 5.742826082311787
}
```
