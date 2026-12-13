from __future__ import annotations

import platform
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from .yolo_live_models import LiveModelSpec, load_live_spec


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


class LiveYoloSession:
    def __init__(self, project_root: Path) -> None:
        self._root = project_root
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._state = LiveState.STOPPED
        self._session_id = 0
        self._frame: tuple[int, float, np.ndarray] | None = None
        self._result: LiveFrameResult | None = None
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
        capture.release()

    def _inference_loop(self, session_id: int, spec: LiveModelSpec) -> None:
        try:
            from ultralytics import YOLO
            model = YOLO(spec.weights)
            last_sequence = -1
            displayed = 0
            fps_started = time.perf_counter()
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
                annotated = prediction.plot()
                ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if not ok:
                    raise RuntimeError("Could not encode live frame")
                displayed += 1
                elapsed = time.perf_counter() - fps_started
                result = LiveFrameResult(sequence, encoded.tobytes(), inference_ms, (time.perf_counter() - captured_at) * 1000, displayed / elapsed if elapsed > 0 else 0.0, len(prediction.boxes) if prediction.boxes is not None else 0, spec.display_name)
                with self._lock:
                    if session_id == self._session_id:
                        self._result = result
        except Exception as error:
            self._fail(session_id, str(error))

    def _fail(self, session_id: int, message: str) -> None:
        with self._lock:
            if session_id == self._session_id:
                self._state = LiveState.ERROR
                self._error = message
        self._stop.set()
