# Experiment B5

Recall-oriented threshold/padding/NMS

## Configuration

```json
{
  "stage": "detector",
  "description": "Recall-oriented threshold/padding/NMS",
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
    "stride_fraction": 0.15,
    "minimum_stride": 8,
    "score_threshold": -0.25,
    "nms_iou": 0.4,
    "proposal_mode": "full"
  },
  "padding": 0.2,
  "id": "B5",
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
  "negatives_per_image": 6
}
```

## Validation metrics

```json
{
  "recall_iou_0_3": 0.2318840579710145,
  "recall_iou_0_5": 0.08695652173913043,
  "mean_iou": 0.17916742400096589,
  "failures": 41,
  "mean_processing_ms": 36270.57688188506,
  "positive_count": 483,
  "negative_count": 3377
}
```
