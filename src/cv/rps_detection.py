from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .rps_features import FeatureConfig, crop_box, extract_features
from .rps_geometry import Box, generate_square_windows, non_max_suppression, scale_box


@dataclass(frozen=True)
class Detection:
    box: Box
    score: float


def resize_working(image: np.ndarray, max_long_side: int) -> tuple[np.ndarray, float, float]:
    height, width = image.shape[:2]
    scale = min(1.0, max_long_side / max(height, width))
    if scale == 1.0:
        return image, 1.0, 1.0
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return resized, resized.shape[1] / width, resized.shape[0] / height


def detect_hand(image: np.ndarray, model, feature: FeatureConfig, scan: dict[str, object]) -> tuple[Detection | None, list[Detection]]:
    working, scale_x, scale_y = resize_working(image, int(scan["max_long_side"]))
    regions = skin_proposals(working) if scan.get("proposal_mode") == "skin" else None
    windows = generate_square_windows(
        working.shape[1], working.shape[0], scan["area_fractions"], float(scan["stride_fraction"]), int(scan["minimum_stride"]), regions
    )
    if not windows and regions:
        windows = generate_square_windows(working.shape[1], working.shape[0], scan["area_fractions"], 0.25, int(scan["minimum_stride"]))
    if not windows:
        return None, []
    matrix = np.vstack([extract_features(crop_box(working, box), feature) for box in windows])
    scores = np.asarray(model.decision_function(matrix)).reshape(-1)
    selected = np.flatnonzero(scores >= float(scan["score_threshold"]))
    if not selected.size:
        return None, []
    selected_boxes = [windows[int(index)] for index in selected]
    selected_scores = [float(scores[int(index)]) for index in selected]
    keep = non_max_suppression(selected_boxes, selected_scores, float(scan["nms_iou"]))
    detections = [Detection(scale_box(selected_boxes[i], 1 / scale_x, 1 / scale_y), selected_scores[i]) for i in keep]
    return detections[0], detections


def skin_proposals(image: np.ndarray) -> list[Box]:
    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([0, 125, 70], np.uint8), np.array([255, 180, 140], np.uint8))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minimum = image.shape[0] * image.shape[1] * 0.005
    regions: list[Box] = []
    for contour in contours:
        if cv2.contourArea(contour) < minimum:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        margin = max(width, height) * 0.35
        regions.append(Box(max(0, x - margin), max(0, y - margin), min(image.shape[1], x + width + margin), min(image.shape[0], y + height + margin)))
    return regions
