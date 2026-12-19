from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_int(self) -> tuple[int, int, int, int]:
        return (round(self.x1), round(self.y1), round(self.x2), round(self.y2))

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


def yolo_to_box(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> Box:
    x1 = (x_center - width / 2.0) * image_width
    y1 = (y_center - height / 2.0) * image_height
    x2 = (x_center + width / 2.0) * image_width
    y2 = (y_center + height / 2.0) * image_height
    return clip_box(Box(x1, y1, x2, y2), image_width, image_height)


def clip_box(box: Box, image_width: int, image_height: int) -> Box:
    return Box(
        max(0.0, min(float(image_width), box.x1)),
        max(0.0, min(float(image_height), box.y1)),
        max(0.0, min(float(image_width), box.x2)),
        max(0.0, min(float(image_height), box.y2)),
    )


def square_box(box: Box, image_width: int, image_height: int, padding: float = 0.1) -> Box:
    side = max(box.width, box.height) * (1.0 + 2.0 * padding)
    center_x = (box.x1 + box.x2) / 2.0
    center_y = (box.y1 + box.y2) / 2.0
    squared = Box(
        center_x - side / 2.0,
        center_y - side / 2.0,
        center_x + side / 2.0,
        center_y + side / 2.0,
    )
    return shift_inside(squared, image_width, image_height)


def shift_inside(box: Box, image_width: int, image_height: int) -> Box:
    width = min(box.width, float(image_width))
    height = min(box.height, float(image_height))
    x1 = min(max(0.0, box.x1), image_width - width)
    y1 = min(max(0.0, box.y1), image_height - height)
    return Box(x1, y1, x1 + width, y1 + height)


def jitter_box(
    box: Box,
    image_width: int,
    image_height: int,
    rng: np.random.Generator,
    translation: float = 0.08,
    scale: float = 0.12,
) -> Box:
    side = max(box.width, box.height)
    dx = rng.uniform(-translation, translation) * side
    dy = rng.uniform(-translation, translation) * side
    scaled = side * rng.uniform(1.0 - scale, 1.0 + scale)
    center_x = (box.x1 + box.x2) / 2.0 + dx
    center_y = (box.y1 + box.y2) / 2.0 + dy
    return shift_inside(
        Box(center_x - scaled / 2, center_y - scaled / 2, center_x + scaled / 2, center_y + scaled / 2),
        image_width,
        image_height,
    )


def intersection_over_union(left: Box, right: Box) -> float:
    x1 = max(left.x1, right.x1)
    y1 = max(left.y1, right.y1)
    x2 = min(left.x2, right.x2)
    y2 = min(left.y2, right.y2)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = left.area + right.area - intersection
    return intersection / union if union > 0 else 0.0


def non_max_suppression(boxes: list[Box], scores: list[float], threshold: float) -> list[int]:
    if len(boxes) != len(scores):
        raise ValueError("boxes and scores must have equal length")
    order = np.argsort(np.asarray(scores, dtype=np.float64))[::-1]
    keep: list[int] = []
    while order.size:
        index = int(order[0])
        keep.append(index)
        remaining = [
            int(candidate)
            for candidate in order[1:]
            if intersection_over_union(boxes[index], boxes[int(candidate)]) <= threshold
        ]
        order = np.asarray(remaining, dtype=np.int64)
    return keep


def generate_square_windows(
    image_width: int,
    image_height: int,
    area_fractions: Iterable[float],
    stride_fraction: float,
    minimum_stride: int = 8,
    regions: Iterable[Box] | None = None,
) -> list[Box]:
    image_area = image_width * image_height
    region_list = list(regions or [])
    windows: list[Box] = []
    for area_fraction in area_fractions:
        side = int(round(sqrt(image_area * area_fraction)))
        if side < 16 or side > min(image_width, image_height):
            continue
        stride = max(minimum_stride, int(round(side * stride_fraction)))
        x_positions = list(range(0, max(1, image_width - side + 1), stride))
        y_positions = list(range(0, max(1, image_height - side + 1), stride))
        if not x_positions or x_positions[-1] != image_width - side:
            x_positions.append(image_width - side)
        if not y_positions or y_positions[-1] != image_height - side:
            y_positions.append(image_height - side)
        for y1 in y_positions:
            for x1 in x_positions:
                candidate = Box(float(x1), float(y1), float(x1 + side), float(y1 + side))
                if region_list and not any(_center_inside(candidate, region) for region in region_list):
                    continue
                windows.append(candidate)
    return windows


def scale_box(box: Box, scale_x: float, scale_y: float) -> Box:
    return Box(box.x1 * scale_x, box.y1 * scale_y, box.x2 * scale_x, box.y2 * scale_y)


def _center_inside(candidate: Box, region: Box) -> bool:
    center_x = (candidate.x1 + candidate.x2) / 2.0
    center_y = (candidate.y1 + candidate.y2) / 2.0
    return region.x1 <= center_x <= region.x2 and region.y1 <= center_y <= region.y2
