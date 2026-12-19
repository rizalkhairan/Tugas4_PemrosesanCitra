# Experiment DEPLOY-A6-B3

GUI deployment linking classifier A6 and detector B3; combined validation was explicitly skipped by user request

## Configuration

```json
{
  "id": "DEPLOY-A6-B3",
  "stage": "deployment",
  "description": "GUI deployment linking classifier A6 and detector B3; combined validation was explicitly skipped by user request",
  "classifier_experiment": "A6",
  "detector_experiment": "B3",
  "end_to_end_validated": false
}
```

## Validation metrics

```json
{
  "end_to_end_validated": false,
  "accuracy": null,
  "macro_f1": null,
  "classifier_validation": {
    "accuracy": 0.7898550724637681,
    "failures": 0,
    "macro_f1": 0.7882472137791288,
    "mean_processing_ms": 11.048192033490192,
    "per_class": {
      "paper": {
        "f1": 0.7142857142857143,
        "precision": 0.6730769230769231,
        "recall": 0.7608695652173914,
        "support": 46
      },
      "rock": {
        "f1": 0.9361702127659575,
        "precision": 0.9166666666666666,
        "recall": 0.9565217391304348,
        "support": 46
      },
      "scissors": {
        "f1": 0.7142857142857143,
        "precision": 0.7894736842105263,
        "recall": 0.6521739130434783,
        "support": 46
      }
    }
  },
  "detector_validation": {
    "failures": 37,
    "mean_iou": 0.2303720599023997,
    "mean_processing_ms": 27133.365183334758,
    "negative_count": 3828,
    "positive_count": 483,
    "recall_iou_0_3": 0.38405797101449274,
    "recall_iou_0_5": 0.13768115942028986
  }
}
```
