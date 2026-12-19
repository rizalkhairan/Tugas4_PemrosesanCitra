from __future__ import annotations

from copy import deepcopy


EXPERIMENTS: dict[str, dict[str, object]] = {
    "A0": {"stage": "classifier", "description": "Whole-image HOG + linear SVM baseline", "roi": "whole", "feature": {}, "classifier": {"kernel": "linear", "C": 1.0}},
    "A1": {"stage": "classifier", "description": "Oracle crop HOG + linear SVM", "roi": "oracle", "feature": {}, "classifier": {"kernel": "linear", "C": 1.0}},
    "A2": {"stage": "classifier", "description": "Oracle crop HOG + CLAHE + linear SVM", "roi": "oracle", "feature": {"clahe": True}, "classifier": {"kernel": "linear", "C": 1.0}},
    "A3": {"stage": "classifier", "description": "Oracle crop HOG + RBF SVM", "roi": "oracle", "feature": {}, "classifier": {"kernel": "rbf", "C": 10.0, "gamma": "scale"}},
    "A4": {"stage": "classifier", "description": "Oracle crop HOG + LBP + RBF SVM", "roi": "oracle", "feature": {"lbp": True}, "classifier": {"kernel": "rbf", "C": 10.0, "gamma": "scale"}},
    "A5": {"stage": "classifier", "description": "Oracle crop HOG + shape descriptors + RBF SVM", "roi": "oracle", "feature": {"shape": True}, "classifier": {"kernel": "rbf", "C": 10.0, "gamma": "scale"}},
    "A6": {"stage": "classifier", "description": "Oracle crop HOG + jittered train boxes + RBF SVM", "roi": "oracle", "feature": {}, "classifier": {"kernel": "rbf", "C": 10.0, "gamma": "scale"}, "jitter": 2},
    "B0": {"stage": "detector", "description": "Initial HOG detector with random negatives", "difficult_negatives": False, "hard_rounds": 0},
    "B1": {"stage": "detector", "description": "HOG detector with edge-rich negatives", "difficult_negatives": True, "hard_rounds": 0},
    "B2": {"stage": "detector", "description": "HOG detector with one hard-negative round", "difficult_negatives": True, "hard_rounds": 1},
    "B3": {"stage": "detector", "description": "HOG detector with two hard-negative rounds", "difficult_negatives": True, "hard_rounds": 2},
    "B4": {"stage": "detector", "description": "Faster medium-density scan", "difficult_negatives": True, "hard_rounds": 1, "scan": {"stride_fraction": 0.20, "area_fractions": [0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.40]}},
    "B5": {"stage": "detector", "description": "Recall-oriented threshold/padding/NMS", "difficult_negatives": True, "hard_rounds": 1, "scan": {"score_threshold": -0.25, "nms_iou": 0.4}, "padding": 0.2},
    "B6": {"stage": "detector", "description": "Skin/edge proposal-prioritized scan with coarse fallback", "difficult_negatives": True, "hard_rounds": 1, "scan": {"proposal_mode": "skin", "stride_fraction": 0.20}},
    "C0": {"stage": "end_to_end", "description": "Best validation detector + best validation classifier"},
    "C1": {"stage": "end_to_end", "description": "Best detector + jitter-robust A6 classifier", "classifier_ref": "A6"},
    "C2": {"stage": "end_to_end", "description": "Recall-oriented B5 detector + best classifier", "detector_ref": "B5"},
    "C3": {"stage": "end_to_end", "description": "Hybrid proposal B6 detector + best classifier", "detector_ref": "B6"},
}


DEFAULT_FEATURE = {"size": 128, "orientations": 9, "pixels_per_cell": 8, "cells_per_block": 2, "clahe": False, "lbp": False, "shape": False, "letterbox": "gray"}
DEFAULT_SCAN = {"max_long_side": 800, "area_fractions": [0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.40], "stride_fraction": 0.15, "minimum_stride": 8, "score_threshold": 0.0, "nms_iou": 0.4, "proposal_mode": "full"}


def resolved_experiment(experiment_id: str) -> dict[str, object]:
    if experiment_id not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment: {experiment_id}")
    config = deepcopy(EXPERIMENTS[experiment_id])
    config["id"] = experiment_id
    config["feature"] = {**DEFAULT_FEATURE, **config.get("feature", {})}
    config["scan"] = {**DEFAULT_SCAN, **config.get("scan", {})}
    config.setdefault("padding", 0.1)
    config.setdefault("negatives_per_image", 6)
    return config
