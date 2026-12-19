from __future__ import annotations

import platform
import threading
import time
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from .yolo_live_models import LiveModelSpec, load_live_spec


# Publishing faster than the desktop UI can decode JPEGs wastes CPU and can
# cause replacement frames to pile up. Camera capture and inference still run
# independently; this only caps frames sent to Flet.
_DISPLAY_INTERVAL_SECONDS = 1.0 / 20.0


class LiveState(Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass(frozen=True)
class LiveFrameResult:
    sequence: int
    jpeg: bytes
    inference_ms: float
    end_to_end_ms: float
    fps: float
    detections: int
    model_name: str
    loading_inference: bool = True


@dataclass(frozen=True)
class _DetectionOverlay:
    sequence: int
    captured_at: float
    boxes: tuple[tuple[int, int, int, int], ...]
    class_ids: tuple[int, ...]
    labels: tuple[str, ...]
    confidences: tuple[float, ...]


def _detections_match(old: _DetectionOverlay | None, new: _DetectionOverlay) -> bool:
    """Confirm semantic stability without requiring stationary bounding boxes."""
    return old is not None and Counter(old.class_ids) == Counter(new.class_ids)


class LiveYoloSession:
    def __init__(self, project_root: Path) -> None:
        self._root = project_root
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._state = LiveState.STOPPED
        self._session_id = 0
        self._frame: tuple[int, float, np.ndarray] | None = None
        self._result: LiveFrameResult | None = None
        self._overlay: _DetectionOverlay | None = None
        self._overlay_confirmed = False
        self._inference_ms = 0.0
        self._model_name = ""
        self._error: str | None = None
        self._capture: cv2.VideoCapture | None = None
        self._threads: list[threading.Thread] = []

    @property
    def state(self) -> LiveState:
        with self._lock:
            return self._state

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    def latest_result(self) -> LiveFrameResult | None:
        with self._lock:
            return self._result

    def start(self, task: str, camera_index: int = 0, mirror: bool = True) -> int:
        self.stop()
        spec = load_live_spec(self._root, task)
        with self._lock:
            self._session_id += 1
            session_id = self._session_id
            self._state = LiveState.STARTING
            self._error = None
            self._frame = None
            self._result = None
            self._overlay = None
            self._overlay_confirmed = False
            self._inference_ms = 0.0
            self._model_name = spec.display_name
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._capture_loop, args=(session_id, camera_index, mirror), daemon=True, name="rps-camera"),
            threading.Thread(target=self._inference_loop, args=(session_id, spec), daemon=True, name="rps-yolo"),
        ]
        for thread in self._threads:
            thread.start()
        return session_id

    def stop(self) -> None:
        with self._lock:
            if self._state == LiveState.STOPPED:
                return
            self._state = LiveState.STOPPING
            self._session_id += 1
        self._stop.set()
        if self._capture is not None:
            self._capture.release()
        for thread in self._threads:
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        with self._lock:
            self._capture = None
            self._threads = []
            self._frame = None
            self._overlay = None
            self._state = LiveState.STOPPED

    def is_current(self, session_id: int) -> bool:
        with self._lock:
            return session_id == self._session_id and self._state in {LiveState.STARTING, LiveState.RUNNING}

    def _capture_loop(self, session_id: int, camera_index: int, mirror: bool) -> None:
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        capture = cv2.VideoCapture(camera_index, backend)
        self._capture = capture
        if not capture.isOpened():
            self._fail(session_id, f"Could not open camera {camera_index}.")
            return
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        sequence = 0
        displayed = 0
        fps_started = time.perf_counter()
        next_display_at = fps_started
        with self._lock:
            if session_id == self._session_id:
                self._state = LiveState.RUNNING
        while not self._stop.is_set() and self.is_current(session_id):
            ok, frame = capture.read()
            if not ok:
                self._fail(session_id, "Camera stopped returning frames.")
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            sequence += 1
            with self._lock:
                if session_id == self._session_id:
                    self._frame = (sequence, time.perf_counter(), frame)
                    overlay = self._overlay
                    confirmed = self._overlay_confirmed
                    inference_ms = self._inference_ms
                    model_name = self._model_name
                else:
                    break

            # Always publish the newest camera frame for inference, but limit
            # JPEG/UI work to a stable 20 FPS. Intermediate display frames are
            # intentionally dropped rather than queued.
            now = time.perf_counter()
            if now < next_display_at:
                continue
            next_display_at = now + _DISPLAY_INTERVAL_SECONDS

            # Rendering follows the camera rather than inference.  The latest
            # known boxes are painted onto every new frame while YOLO works on
            # the newest available frame in the background.
            annotated = frame.copy()
            if overlay is not None:
                self._draw_overlay(annotated, overlay)
            ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                self._fail(session_id, "Could not encode live frame")
                break
            displayed += 1
            elapsed = time.perf_counter() - fps_started
            now = time.perf_counter()
            result = LiveFrameResult(
                sequence=sequence,
                jpeg=encoded.tobytes(),
                inference_ms=inference_ms,
                end_to_end_ms=(now - overlay.captured_at) * 1000 if overlay is not None else 0.0,
                fps=displayed / elapsed if elapsed > 0 else 0.0,
                detections=len(overlay.boxes) if overlay is not None else 0,
                model_name=model_name,
                loading_inference=not confirmed,
            )
            with self._lock:
                if session_id == self._session_id:
                    self._result = result
        capture.release()

    def _inference_loop(self, session_id: int, spec: LiveModelSpec) -> None:
        try:
            from ultralytics import YOLO
            model = YOLO(spec.weights)
            last_sequence = -1
            while not self._stop.is_set() and self.is_current(session_id):
                with self._lock:
                    frame_item = self._frame
                if frame_item is None or frame_item[0] == last_sequence:
                    time.sleep(0.005)
                    continue
                sequence, captured_at, frame = frame_item
                last_sequence = sequence
                started = time.perf_counter()
                prediction = model.predict(source=frame, imgsz=spec.imgsz, conf=spec.confidence, iou=spec.iou, max_det=spec.max_det, nms=spec.nms, verbose=False)[0]
                inference_ms = (time.perf_counter() - started) * 1000
                boxes = prediction.boxes
                if boxes is None:
                    xyxy: list[tuple[int, int, int, int]] = []
                    class_ids: list[int] = []
                    confidences: list[float] = []
                else:
                    xyxy = [tuple(int(round(value)) for value in row) for row in boxes.xyxy.cpu().tolist()]
                    class_ids = [int(value) for value in boxes.cls.cpu().tolist()]
                    confidences = [float(value) for value in boxes.conf.cpu().tolist()]
                labels = [str(prediction.names[class_id]) for class_id in class_ids]
                overlay = _DetectionOverlay(
                    sequence=sequence,
                    captured_at=captured_at,
                    boxes=tuple(xyxy),
                    class_ids=tuple(class_ids),
                    labels=tuple(labels),
                    confidences=tuple(confidences),
                )
                with self._lock:
                    if session_id == self._session_id:
                        self._overlay_confirmed = _detections_match(self._overlay, overlay)
                        self._overlay = overlay
                        self._inference_ms = inference_ms
        except Exception as error:
            self._fail(session_id, str(error))

    @staticmethod
    def _draw_overlay(frame: np.ndarray, overlay: _DetectionOverlay) -> None:
        for box, class_id, label, confidence in zip(
            overlay.boxes, overlay.class_ids, overlay.labels, overlay.confidences
        ):
            x1, y1, x2, y2 = box
            color = ((37 * class_id + 65) % 256, (17 * class_id + 180) % 256, (97 * class_id + 40) % 256)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            caption = f"{label} {confidence:.2f}"
            (width, height), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_top = max(0, y1 - height - baseline - 6)
            cv2.rectangle(frame, (x1, label_top), (x1 + width + 8, y1), color, -1)
            cv2.putText(
                frame,
                caption,
                (x1 + 4, max(height + 2, y1 - baseline - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    def _fail(self, session_id: int, message: str) -> None:
        with self._lock:
            if session_id == self._session_id:
                self._state = LiveState.ERROR
                self._error = message
        self._stop.set()
