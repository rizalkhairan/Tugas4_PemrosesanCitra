# Experiment B0

Initial HOG detector with random negatives

## Configuration

```json
{
  "stage": "detector",
  "description": "Initial HOG detector with random negatives",
  "difficult_negatives": false,
  "hard_rounds": 0,
  "id": "B0",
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
  "recall_iou_0_3": 0.2826086956521739,
  "recall_iou_0_5": 0.057971014492753624,
  "mean_iou": 0.18566891963743845,
  "failures": 42,
  "mean_processing_ms": 7218.562519567533,
  "positive_count": 483,
  "negative_count": 2898
}
```
