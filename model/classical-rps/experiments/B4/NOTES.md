# Experiment B4

Faster medium-density scan

## Configuration

```json
{
  "stage": "detector",
  "description": "Faster medium-density scan",
  "difficult_negatives": true,
  "hard_rounds": 1,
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
    "stride_fraction": 0.2,
    "minimum_stride": 8,
    "score_threshold": 0.0,
    "nms_iou": 0.4,
    "proposal_mode": "full"
  },
  "id": "B4",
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
  "padding": 0.1,
  "negatives_per_image": 6
}
```

## Validation metrics

```json
{
  "recall_iou_0_3": 0.2753623188405797,
  "recall_iou_0_5": 0.06521739130434782,
  "mean_iou": 0.17709381891616033,
  "failures": 54,
  "mean_processing_ms": 15038.271421020803,
  "positive_count": 483,
  "negative_count": 3346
}
```
