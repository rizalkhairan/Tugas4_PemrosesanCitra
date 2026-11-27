from dataclasses import dataclass

@dataclass
class ProcessingStep:
    label: str
    image: bytes  # Encoded PNG or JPEG

@dataclass
class RecognitionResult:
    verdict: str
    steps: list[ProcessingStep]