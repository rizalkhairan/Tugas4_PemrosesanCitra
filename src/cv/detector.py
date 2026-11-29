from typing import Protocol

from ..results import DetectionResult


class Detector(Protocol):
    def detect(self, image: bytes) -> DetectionResult:
        ...
