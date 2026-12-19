import asyncio
import re
from collections.abc import Callable
from dataclasses import field
from enum import Enum
from pathlib import Path

import flet as ft

from src.cv.cards import CardDetector
from src.cv.detector import Detector
from src.cv.classical_rps import ClassicalRpsDetector
from src.cv.live_yolo import LiveState, LiveYoloSession
from src.cv.yolo import YoloCardDetector, YoloGestureDetector
from src.results import DetectionResult


class Mode(Enum):
    ROCK_PAPER_SCISSORS = "Rock Paper Scissors"
    PLAYING_CARDS = "Playing Cards"

DETECTORS: dict[Mode, Detector] = {
    Mode.ROCK_PAPER_SCISSORS: ClassicalRpsDetector(),
    Mode.PLAYING_CARDS: CardDetector(),
}
YOLO_DETECTORS: dict[Mode, Detector] = {
    Mode.ROCK_PAPER_SCISSORS: YoloGestureDetector(),
    Mode.PLAYING_CARDS: YoloCardDetector(),
}
SUIT_ICONS = {"C": "♣", "D": "♦", "H": "♥", "S": "♠"}


def format_suits(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        prefix, suit = match.groups()
        return prefix + SUIT_ICONS[suit]

    return re.sub(r"\b(10|[2-9AJQK]|Suit: )([CDHS])\b", replace, text)


@ft.control(kw_only=True)
class ModeSelector(ft.Column):
    on_mode_change: Callable[[], None] = field(metadata={"skip": True})
    width: int | float | None = 204
    margin: ft.Margin | int | float | None = field(default_factory=lambda: ft.Margin.symmetric(horizontal=4))
    spacing: int | float = 0

    def init(self):
        self._task_options = {
            Mode.ROCK_PAPER_SCISSORS: self._option(Mode.ROCK_PAPER_SCISSORS.value, ft.Icons.FRONT_HAND_OUTLINED, selected=True),
            Mode.PLAYING_CARDS: self._option(Mode.PLAYING_CARDS.value, ft.Icons.STYLE_OUTLINED),
        }
        self._yolo_switch = ft.Switch(
            padding=0,
            tooltip="Use YOLO detection",
            on_change=self.on_mode_change,
        )
        self.controls = [
            *self._task_options.values(),
            ft.Divider(height=16, thickness=1),
            ft.ListTile(
                leading=ft.Icon(ft.Icons.CENTER_FOCUS_STRONG),
                title=ft.Text("YOLO Detection", size=14),
                trailing=self._yolo_switch,
                content_padding=ft.Padding.symmetric(horizontal=8),
                horizontal_spacing=6,
                min_leading_width=28,
                on_click=self._toggle_yolo,
            ),
        ]

    def selected_mode(self) -> Mode:
        return next(mode for mode, option in self._task_options.items() if option.selected)

    @property
    def yolo_enabled(self) -> bool:
        return self._yolo_switch.value

    def _option(self, label: str, icon: ft.IconData, *, selected: bool = False) -> ft.ListTile:
        return ft.ListTile(
            leading=ft.Icon(icon),
            title=ft.Text(label, size=14),
            content_padding=ft.Padding.symmetric(horizontal=8),
            min_leading_width=24,
            selected=selected,
            selected_tile_color=ft.Colors.SECONDARY_CONTAINER,
            selected_color=ft.Colors.ON_SECONDARY_CONTAINER,
            on_click=self._select_mode,
        )

    def _select_mode(self, event: ft.Event[ft.ListTile]):
        if event.control.selected:
            return
        for option in self._task_options.values():
            option.selected = option is event.control
        self.on_mode_change()

    def _toggle_yolo(self):
        self._yolo_switch.value = not self._yolo_switch.value
        self.on_mode_change()


@ft.control(kw_only=True)
class ImageLoader(ft.Row):
    on_image_loaded: Callable[[ft.FilePickerFile], None] = field(metadata={"skip": True})

    def init(self):
        self.selected_file: ft.FilePickerFile | None = None
        self._path_label = ft.Text("No image selected", expand=True)
        self.controls = [
            ft.Button("Load Image", icon=ft.Icons.IMAGE_OUTLINED, on_click=self._load_image),
            self._path_label,
        ]

    async def _load_image(self):
        files = await ft.FilePicker().pick_files(
            initial_directory=str(Path.cwd()),
            file_type=ft.FilePickerFileType.IMAGE,
            allow_multiple=False,
            with_data=True,
        )
        if files:
            self.selected_file = files[0]
            self._path_label.value = self.selected_file.path or self.selected_file.name
            self.on_image_loaded(self.selected_file)


@ft.control(kw_only=True)
class DetectionResultView(ft.Column):
    result: DetectionResult = field(metadata={"skip": True})
    margin: ft.Margin | int | float | None = field(default_factory=lambda: ft.Margin.only(top=12))
    horizontal_alignment: ft.CrossAxisAlignment = ft.CrossAxisAlignment.STRETCH

    def init(self):
        single_step = len(self.result.steps) == 1
        image_height = 360 if single_step else 180
        step_tiles = [
            ft.Column(
                col=1,
                spacing=6,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Image(src=step.image, height=image_height, fit=ft.BoxFit.CONTAIN)
                    if step.image
                    else ft.Container(height=image_height, bgcolor=ft.Colors.GREY_200),
                    ft.Text(format_suits(step.label), text_align=ft.TextAlign.CENTER),
                ],
            )
            for step in self.result.steps
        ]
        steps_view = step_tiles[0] if single_step else ft.ResponsiveRow(
            columns=2,
            spacing=12,
            run_spacing=12,
            controls=step_tiles,
        )
        self.controls = [
            ft.Text(
                f"Verdict: {format_suits(self.result.verdict)}",
                size=20,
                weight=ft.FontWeight.BOLD,
                text_align=ft.TextAlign.CENTER,
            ),
            ft.Text(
                f"Processing time: {self.result.processing_ms:.2f} ms"
                if self.result.processing_ms is not None
                else "Processing time: not measured",
                text_align=ft.TextAlign.CENTER,
            ),
            steps_view,
        ]


def main(page: ft.Page):
    page.padding = ft.Padding.only(top=10, right=10, bottom=10)
    request_id = 0
    live_session = LiveYoloSession(Path(__file__).resolve().parent)

    def start_detection(image: ft.FilePickerFile):
        nonlocal request_id
        live_session.stop()
        request_id += 1
        current_request = request_id

        mode = mode_selector.selected_mode()
        detectors = YOLO_DETECTORS if mode_selector.yolo_enabled else DETECTORS
        detector = detectors.get(mode)
        if detector is None:
            show_result(None, message=f"No detector configured for {mode.value}.")
            return

        image_bytes = image.bytes
        if not image_bytes:
            show_result(None, message="Could not read the selected image.")
            return

        async def run_detection():
            try:
                result = await asyncio.to_thread(detector.detect, image_bytes)
            except Exception as error:
                if current_request == request_id:
                    show_result(None, message=f"Detection failed: {error}")
                    panel_content.update()
                return

            if current_request == request_id:
                show_result(DetectionResultView(result=result))
                panel_content.update()

        show_result(None, message="Detecting objects…")
        page.run_task(run_detection)

    def show_result(result_view: DetectionResultView | None, *, message: str = "Upload an image to start"):
        status_label.value = message
        panel_content.controls = [
            input_controls,
            result_view if result_view is not None else empty_result,
        ]
        panel_content.scroll = ft.ScrollMode.AUTO if result_view is not None else None

    def clear_result():
        nonlocal request_id
        live_session.stop()
        request_id += 1
        show_result(None)

    def start_live():
        nonlocal request_id
        if not mode_selector.yolo_enabled:
            show_result(None, message="Enable YOLO Detection before starting the camera.")
            panel_content.update()
            return
        try:
            camera_index = int(camera_index_input.value or "0")
        except ValueError:
            show_result(None, message="Camera index must be an integer.")
            panel_content.update()
            return
        request_id += 1
        task = "gestures" if mode_selector.selected_mode() == Mode.ROCK_PAPER_SCISSORS else "cards"
        try:
            session_id = live_session.start(task, camera_index, bool(mirror_camera.value))
        except Exception as error:
            show_result(None, message=f"Could not start live detection: {error}")
            panel_content.update()
            return
        live_image.src = None
        live_stats.value = "Opening camera and loading model…"
        panel_content.controls = [input_controls, live_panel]
        panel_content.scroll = ft.ScrollMode.AUTO
        panel_content.update()
        page.run_task(poll_live, session_id)

    def stop_live():
        live_session.stop()
        show_result(None, message="Live camera stopped.")
        panel_content.update()

    async def poll_live(session_id: int):
        last_sequence = -1
        while live_session.is_current(session_id):
            result = live_session.latest_result()
            if result is not None and result.sequence != last_sequence:
                last_sequence = result.sequence
                live_image.src = result.jpeg
                inference_status = "  |  Loading inference…" if result.loading_inference else ""
                live_stats.value = (
                    f"{result.model_name}  |  detections: {result.detections}  |  "
                    f"inference: {result.inference_ms:.1f} ms  |  "
                    f"detection age: {result.end_to_end_ms:.1f} ms  |  {result.fps:.1f} FPS"
                    f"{inference_status}"
                )
                # Update only the changing controls. Updating the full panel at
                # video rate can make Flet briefly rebuild/blank the image.
                page.update(live_image, live_stats)
            await asyncio.sleep(0.04)
        if live_session.state == LiveState.ERROR:
            show_result(None, message=f"Live detection failed: {live_session.error}")
            panel_content.update()

    mode_selector = ModeSelector(on_mode_change=clear_result)
    image_loader = ImageLoader(on_image_loaded=start_detection)
    camera_index_input = ft.TextField(value="0", label="Camera", width=90)
    mirror_camera = ft.Checkbox(label="Mirror", value=True)
    camera_controls = ft.Row(
        controls=[
            ft.Button("Start Camera", icon=ft.Icons.VIDEOCAM_OUTLINED, on_click=start_live),
            ft.Button("Stop", icon=ft.Icons.STOP_CIRCLE_OUTLINED, on_click=stop_live),
            camera_index_input,
            mirror_camera,
        ]
    )
    input_controls = ft.Column(controls=[image_loader, camera_controls], spacing=8)
    # ``gapless_playback`` keeps the previous decoded JPEG on screen while the
    # replacement is transferred and decoded, preventing white-frame flashes.
    live_image = ft.Image(
        src="",
        height=520,
        fit=ft.BoxFit.CONTAIN,
        gapless_playback=True,
        filter_quality=ft.FilterQuality.LOW,
    )
    live_stats = ft.Text(text_align=ft.TextAlign.CENTER)
    live_panel = ft.Column(
        controls=[live_stats, live_image],
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        spacing=8,
    )
    status_label = ft.Text(text_align=ft.TextAlign.CENTER)
    empty_result = ft.Container(
        content=status_label,
        alignment=ft.Alignment.CENTER,
        expand=True,
    )
    panel_content = ft.Column()
    show_result(None)

    right_panel = ft.Container(
        content=panel_content,
        bgcolor=ft.Colors.WHITE,
        padding=ft.Padding.only(left=20, right=20, bottom=20),
        expand=True,
    )

    page.add(
        ft.Row(
            controls=[mode_selector, ft.VerticalDivider(width=1), right_panel],
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
            expand=True,
            spacing=0,
        )
    )


if __name__ == "__main__":
    ft.run(main)
