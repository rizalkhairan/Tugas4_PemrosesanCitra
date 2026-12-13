from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from .rps_geometry import Box


@dataclass(frozen=True)
class FeatureConfig:
    size: int = 128
    orientations: int = 9
    pixels_per_cell: int = 8
    cells_per_block: int = 2
    clahe: bool = False
    lbp: bool = False
    shape: bool = False
    letterbox: str = "gray"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def crop_box(image: np.ndarray, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box.as_int()
    x1 = max(0, min(image.shape[1] - 1, x1))
    y1 = max(0, min(image.shape[0] - 1, y1))
    x2 = max(x1 + 1, min(image.shape[1], x2))
    y2 = max(y1 + 1, min(image.shape[0], y2))
    return image[y1:y2, x1:x2]


def normalize_roi(image: np.ndarray, config: FeatureConfig) -> np.ndarray:
    if image.size == 0:
        raise ValueError("Cannot normalize an empty ROI")
    height, width = image.shape[:2]
    scale = min(config.size / width, config.size / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    if config.letterbox == "reflect":
        top = (config.size - resized_height) // 2
        bottom = config.size - resized_height - top
        left = (config.size - resized_width) // 2
        right = config.size - resized_width - left
        return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    canvas = np.full((config.size, config.size, 3), 127, dtype=np.uint8)
    y = (config.size - resized_height) // 2
    x = (config.size - resized_width) // 2
    canvas[y : y + resized_height, x : x + resized_width] = resized
    return canvas


def preprocess_gray(normalized: np.ndarray, config: FeatureConfig) -> np.ndarray:
    gray = cv2.cvtColor(normalized, cv2.COLOR_RGB2GRAY)
    if config.clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray


def extract_features(image: np.ndarray, config: FeatureConfig) -> np.ndarray:
    normalized = normalize_roi(image, config)
    gray = preprocess_gray(normalized, config)
    parts: list[np.ndarray] = [
        hog(
            gray,
            orientations=config.orientations,
            pixels_per_cell=(config.pixels_per_cell, config.pixels_per_cell),
            cells_per_block=(config.cells_per_block, config.cells_per_block),
            block_norm="L2-Hys",
            feature_vector=True,
        ).astype(np.float32)
    ]
    if config.lbp:
        radius = 2
        points = 8 * radius
        values = local_binary_pattern(gray, points, radius, method="uniform")
        histogram, _ = np.histogram(values, bins=np.arange(points + 3), range=(0, points + 2))
        histogram = histogram.astype(np.float32)
        histogram /= max(1.0, float(histogram.sum()))
        parts.append(histogram)
    if config.shape:
        parts.append(_shape_features(gray))
    return np.concatenate(parts)


def hog_visualization(image: np.ndarray, config: FeatureConfig) -> np.ndarray:
    normalized = normalize_roi(image, config)
    gray = preprocess_gray(normalized, config)
    _, visualization = hog(
        gray,
        orientations=config.orientations,
        pixels_per_cell=(config.pixels_per_cell, config.pixels_per_cell),
        cells_per_block=(config.cells_per_block, config.cells_per_block),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True,
    )
    visualization = cv2.normalize(visualization, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(visualization.astype(np.uint8), cv2.COLOR_GRAY2RGB)


def _shape_features(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mask.mean() > 127:
        mask = cv2.bitwise_not(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(14, dtype=np.float32)
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, width, height = cv2.boundingRect(contour)
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    image_area = float(gray.shape[0] * gray.shape[1])
    moments = cv2.moments(contour)
    hu = cv2.HuMoments(moments).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    base = np.asarray(
        [
            area / image_area,
            perimeter / max(1.0, 2.0 * (gray.shape[0] + gray.shape[1])),
            area / max(1.0, hull_area),
            area / max(1.0, width * height),
            width / max(1.0, height),
            hull_area / image_area,
            len(contour) / 1000.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([base, hu.astype(np.float32)])
