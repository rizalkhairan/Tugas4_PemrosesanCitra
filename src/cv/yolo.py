from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, ClassVar

from PIL import Image

from ..results import DetectionResult, ProcessingStep

if TYPE_CHECKING:
    from ultralytics import YOLO


class _YoloDetector:
    _checkpoint_filename: ClassVar[str]

    def __init__(self) -> None:
        self._model: YOLO | None = None
        self._lock = Lock()

    def detect(self, image: bytes) -> DetectionResult:
        with BytesIO(image) as buffer, Image.open(buffer) as source:
            rgb_image = source.convert("RGB")

        with self._lock:
            if self._model is None:
                from ultralytics import YOLO

                self._model = YOLO(self._weights_path())

            prediction = self._model.predict(source=rgb_image, verbose=False)[0]
            boxes = prediction.boxes
            class_ids = boxes.cls.tolist() if boxes is not None else []
            labels = [prediction.names[int(class_id)] for class_id in class_ids]
            annotated_image = prediction.plot(pil=True)

        with BytesIO() as output:
            annotated_image.save(output, format="PNG")
            step = ProcessingStep(label="YOLO detections", image=output.getvalue())

        return DetectionResult(
            verdict=", ".join(labels) or "No detections",
            steps=[step],
        )

    def _weights_path(self) -> Path:
        checkpoint = Path(__file__).resolve().parents[2] / "model" / self._checkpoint_filename
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        return checkpoint


class YoloCardDetector(_YoloDetector):
    _checkpoint_filename = "playing-cards.pt"


class YoloGestureDetector(_YoloDetector):
    _checkpoint_filename = "rocks-paper-scissors.pt"
