from main import DETECTORS, Mode
from src.cv.cards import CardDetector
from src.cv.classical_rps import ClassicalRpsDetector


def test_classical_detector_registry_covers_both_tasks():
    assert set(DETECTORS) == set(Mode)
    assert isinstance(DETECTORS[Mode.ROCK_PAPER_SCISSORS], ClassicalRpsDetector)
    assert isinstance(DETECTORS[Mode.PLAYING_CARDS], CardDetector)
