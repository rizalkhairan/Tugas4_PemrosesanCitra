from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LiveModelSpec:
    task: str
    experiment_id: str
    weights: Path
    imgsz: int
    confidence: float
    iou: float
    max_det: int
    nms: bool | None
    backend: str = "pytorch"
    fallback: bool = False

    @property
    def display_name(self) -> str:
        suffix = "fallback" if self.fallback else self.experiment_id
        return f"{self.weights.stem} / {self.backend} / {self.imgsz} ({suffix})"


def load_live_spec(project_root: Path, task: str) -> LiveModelSpec:
    defaults = {"gestures": ("rocks-paper-scissors.pt", 512, 5), "cards": ("playing-cards.pt", 640, 50)}
    if task not in defaults:
        raise ValueError(f"Unsupported live YOLO task: {task}")

    def fallback() -> LiveModelSpec:
        filename, imgsz, max_det = defaults[task]
        weights = project_root / "model" / filename
        if not weights.is_file():
            raise FileNotFoundError(weights)
        return LiveModelSpec(task, "YOLO26s-baseline", weights, imgsz, 0.10, 0.70, max_det, None, fallback=True)

    registry = project_root / "model" / "yolo-live" / "selected-live.json"
    if registry.is_file():
        data = json.loads(registry.read_text(encoding="utf-8"))
        if data.get("schema_version") != 1:
            raise ValueError(f"Unsupported live model registry: {registry}")
        item = data.get(task)
        if item is None:
            return fallback()
        weights = project_root / "model" / "yolo-live" / item["weights"]
        if not weights.is_file():
            return fallback()
        return LiveModelSpec(task, item["experiment_id"], weights, int(item["imgsz"]), float(item["conf"]), float(item["iou"]), int(item["max_det"]), item.get("nms"), item.get("backend", "pytorch"))
    return fallback()
