import pickle
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..results import DetectionResult, ProcessingStep


MODEL_PATH = Path(__file__).resolve().parents[2] / "model" / "card_svms.pkl"


def card_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 70), (180, 5, 255))

    # The stone background can be as pale as the card, but has more texture.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    mask[cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel) > 3] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    outside = np.pad(mask, 1)
    cv2.floodFill(outside, None, (0, 0), 255)
    return mask | cv2.bitwise_not(outside[1:-1, 1:-1])


def align_card(image: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = stats[:, cv2.CC_STAT_AREA]
    areas[0] = 0
    if areas.max() < mask.size * 0.002:
        return None

    # The artwork on face cards can split the border into separate components.
    keep = areas >= areas.max() * 0.2
    points = cv2.findNonZero(keep[components].astype(np.uint8))
    hull = cv2.convexHull(points)
    if len(hull) < 4 or cv2.contourArea(hull) < mask.size * 0.01:
        return None

    corners = cv2.approxPolyN(hull, 4).reshape(4, 2).astype(np.float32)
    if np.linalg.norm(corners[0] - corners[1]) > np.linalg.norm(corners[1] - corners[2]):
        corners = np.roll(corners, -1, axis=0)

    target = np.float32([[0, 0], [299, 0], [299, 399], [0, 399]])
    transform = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(image, transform, (300, 400))


@dataclass
class CardSymbols:
    rank: np.ndarray
    suit: np.ndarray


def corner_symbols(card: np.ndarray) -> CardSymbols | None:
    corner = card[15:91, 5:37]

    # Both red and black ink contrast with the paper in the green channel.
    green = corner[:, :, 1]
    blurred = cv2.GaussianBlur(green, (3, 3), 0)
    sharp = cv2.addWeighted(green, 1.5, blurred, -0.5, 0)
    _, ink = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    rank, suit = ink[:48], ink[48:]
    if cv2.countNonZero(rank) < 40 or cv2.countNonZero(suit) < 40:
        return None

    # Pad the 28-pixel suit crop to four full rows of HOG cells.
    suit = np.pad(suit, ((2, 2), (0, 0)))
    return CardSymbols(normalize_rank(rank), suit)


def normalize_rank(rank: np.ndarray) -> np.ndarray:
    x, y, width, height = cv2.boundingRect(rank)
    cropped = rank[y : y + height, x : x + width]
    scale = min(28 / width, 44 / height)
    glyph = cv2.resize(cropped, None, fx=scale, fy=scale)

    canvas = np.zeros((48, 32), np.uint8)
    height, width = glyph.shape
    top, left = (48 - height) // 2, (32 - width) // 2
    canvas[top : top + height, left : left + width] = glyph
    return canvas


def hog(glyph: np.ndarray) -> np.ndarray:
    dx = cv2.Sobel(glyph, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(glyph, cv2.CV_32F, 0, 1)
    magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)

    # Split each gradient's vote between adjacent unsigned orientation bins.
    position = angle / 20
    lower = position.astype(int)
    fraction = position - lower
    rows, columns = glyph.shape[0] // 8, glyph.shape[1] // 8
    y, x = np.indices(glyph.shape)
    offsets = ((y // 8) * columns + x // 8) * 9

    def votes(bins, weights):
        indices = (offsets + bins % 9).ravel()
        return np.bincount(indices, weights.ravel(), minlength=rows * columns * 9)

    hist = votes(lower, magnitude * (1 - fraction)) + votes(lower + 1, magnitude * fraction)
    cells = hist.reshape(rows, columns, 9)
    blocks = np.lib.stride_tricks.sliding_window_view(cells, (2, 2), axis=(0, 1))
    blocks = blocks.reshape(-1, 36)
    norms = np.linalg.norm(blocks, axis=1, keepdims=True)
    return (blocks / np.maximum(norms, 1e-6)).ravel()


def _step(label: str, image: np.ndarray) -> ProcessingStep:
    return ProcessingStep(label, cv2.imencode(".png", image)[1].tobytes())


class CardDetector:
    @cached_property
    def _models(self):
        with MODEL_PATH.open("rb") as file:
            return pickle.load(file)

    def detect(self, image: bytes) -> DetectionResult:
        started = perf_counter()
        source = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if source is None:
            raise ValueError("Could not decode the image.")

        mask = card_mask(source)
        card = align_card(source, mask)
        steps = [ProcessingStep("Input image", image), _step("Card mask", mask)]
        if card is None:
            return DetectionResult("No card detected", steps, (perf_counter() - started) * 1000)

        steps.append(_step("Aligned card", card))
        steps.append(_step("Top-left corner", card[:95, :42]))
        symbols = corner_symbols(card)
        if symbols is None:
            return DetectionResult("No card detected", steps, (perf_counter() - started) * 1000)

        rank_model, suit_model = self._models
        rank = rank_model.predict([hog(symbols.rank)])[0]
        suit = suit_model.predict([hog(symbols.suit)])[0]
        steps.append(_step(f"Rank: {rank}", symbols.rank))
        steps.append(_step(f"Suit: {suit}", symbols.suit))
        return DetectionResult(f"{rank}{suit}", steps, (perf_counter() - started) * 1000)
