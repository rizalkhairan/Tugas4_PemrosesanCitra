from dataclasses import dataclass

@dataclass
class ProcessingStep:
    label: str
    image: bytes  # Encoded PNG or JPEG

@dataclass
class DetectionResult:
    verdict: str
    steps: list[ProcessingStep]
    processing_ms: float | None = None
