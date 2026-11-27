from collections.abc import Callable
from dataclasses import field
from enum import Enum
from pathlib import Path

import flet as ft

from src.results import RecognitionResult


class Mode(Enum):
    ROCK_PAPER_SCISSORS = "Rock Paper Scissors"
    PLAYING_CARDS = "Playing Cards"
    YOLO_DETECTION = "YOLO Detection"


@ft.control(kw_only=True)
class ModeSelector(ft.Column):
    on_mode_change: Callable[[], None] = field(metadata={"skip": True})
    width: int | float | None = 182
    margin: ft.Margin | int | float | None = field(
        default_factory=lambda: ft.Margin.symmetric(horizontal=4)
    )
    spacing: int | float = 0

    def init(self):
        self.controls = [
            self._option(Mode.ROCK_PAPER_SCISSORS.value, ft.Icons.FRONT_HAND_OUTLINED, selected=True),
            self._option(Mode.PLAYING_CARDS.value, ft.Icons.STYLE_OUTLINED),
            ft.Divider(height=16, thickness=1),
            self._option(Mode.YOLO_DETECTION.value, ft.Icons.CENTER_FOCUS_STRONG),
        ]

    def selected_mode(self) -> str:
        for option in self.controls:
            if isinstance(option, ft.ListTile) and option.selected:
                return option.title.value
        return ""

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
        for option in self.controls:
            if isinstance(option, ft.ListTile):
                option.selected = option is event.control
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
class RecognitionResultView(ft.Column):
    result: RecognitionResult = field(metadata={"skip": True})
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
                    ft.Text(step.label, text_align=ft.TextAlign.CENTER),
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
                f"Verdict: {self.result.verdict}",
                size=20,
                weight=ft.FontWeight.BOLD,
                text_align=ft.TextAlign.CENTER,
            ),
            steps_view,
        ]


def main(page: ft.Page):
    page.padding = ft.Padding.only(top=10, right=10, bottom=10)

    def start_recognition(image: ft.FilePickerFile):
        mode = Mode(mode_selector.selected_mode())
        # page.run_task(recognize_image, image, mode)

    def show_result(result_view: RecognitionResultView | None):
        panel_content.controls = [
            image_loader,
            result_view if result_view is not None else empty_result,
        ]
        panel_content.scroll = ft.ScrollMode.AUTO if result_view is not None else None

    mode_selector = ModeSelector(on_mode_change=lambda: show_result(None))
    image_loader = ImageLoader(on_image_loaded=start_recognition)
    empty_result = ft.Container(
        content=ft.Text("Upload an image to start", text_align=ft.TextAlign.CENTER),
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
