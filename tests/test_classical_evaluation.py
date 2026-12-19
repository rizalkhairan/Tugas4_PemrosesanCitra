from pathlib import Path

from scripts.evaluate_classical_rps import ground_truth_box, round_robin_examples
from src.cv.rps_geometry import Box


def test_ground_truth_box_reads_yolo_label(tmp_path: Path):
    label = tmp_path / "sample.txt"
    label.write_text("2 0.5 0.5 0.4 0.2\n")
    assert ground_truth_box(label, 100, 200) == Box(30, 80, 70, 120)


def test_example_selection_round_robins_classes():
    candidates = {
        0: [({"image": "a"}, b"a"), ({"image": "b"}, b"b")],
        1: [({"image": "c"}, b"c")],
        2: [({"image": "d"}, b"d")],
    }
    selected = round_robin_examples(candidates, 3)
    assert [item[0]["image"] for item in selected] == ["a", "c", "d"]
