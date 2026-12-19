import csv
import os
import pickle
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv.cards import MODEL_PATH, align_card, card_mask, corner_symbols, hog


DATASET_ZIP = Path(os.getenv("IF4073_DATASET_ZIP", PROJECT_ROOT / "IF4073-Tugas4-Dataset.zip")).expanduser()
DATASET_ROOT = Path(
    os.getenv(
        "IF4073_CARDS_ROOT",
        PROJECT_ROOT / "data" / "IF4073-Tugas4-Dataset" / "IF4073-Tugas4-Dataset" / "playing-cards",
    )
).expanduser()
CARDS_FOLDER = "IF4073-Tugas4-Dataset/playing-cards"
TRAINING_SIZE = 3640

ROTATIONS = (-4, 4)
SVM_C = 0.01
SEED = 4073
OPENCV_THREADS = 1


def _training_rows(manifest: list[str]):
    rows = [row for row in csv.DictReader(manifest) if row["split"] == "train"]
    rows.sort(key=lambda row: row["image_path"])
    if len(rows) != TRAINING_SIZE or len({row["image_path"] for row in rows}) != TRAINING_SIZE:
        raise ValueError(f"Expected {TRAINING_SIZE:,} distinct training images.")
    return rows


def _decode_sample(row, data):
    path = row["image_path"]
    if sha256(data).hexdigest() != row["sha256_file"]:
        raise ValueError(f"Image does not match the dataset manifest: {path}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    card = align_card(image, card_mask(image))
    symbols = corner_symbols(card) if card is not None else None
    if symbols is None:
        raise ValueError(f"Could not extract rank and suit from {path}")
    return row["class_name"], symbols


def training_samples():
    if DATASET_ZIP.is_file():
        with ZipFile(DATASET_ZIP) as archive:
            manifest = archive.read(f"{CARDS_FOLDER}/manifest.csv").decode().splitlines()
            for row in _training_rows(manifest):
                yield _decode_sample(row, archive.read(f"{CARDS_FOLDER}/{row['image_path']}"))
        return

    manifest_path = DATASET_ROOT / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Playing-card dataset not found at {DATASET_ROOT} and archive not found at {DATASET_ZIP}. "
            "Set IF4073_CARDS_ROOT or IF4073_DATASET_ZIP."
        )
    rows = _training_rows(manifest_path.read_text(encoding="utf-8").splitlines())
    for row in rows:
        yield _decode_sample(row, (DATASET_ROOT / row["image_path"]).read_bytes())


def augmented_features(glyph):
    height, width = glyph.shape
    center = (width / 2, height / 2)
    yield hog(glyph)
    for angle in ROTATIONS:
        rotation = cv2.getRotationMatrix2D(center, angle, 1)
        rotated = cv2.warpAffine(glyph, rotation, (width, height))
        yield hog(rotated)


def fit_svm(name, features, labels):
    start = perf_counter()
    model = make_pipeline(StandardScaler(), LinearSVC(C=SVM_C, dual=False, random_state=SEED))
    model.fit(features, labels)
    print(f"{name} SVM fitted on {len(labels)} samples in {perf_counter() - start:.2f} s")
    return model


def train():
    start = perf_counter()
    cv2.setNumThreads(OPENCV_THREADS)
    ranks, suits = [], []
    rank_features, suit_features = [], []
    cards = 0
    for label, symbols in training_samples():
        rank, suit = label[:-1], label[-1]
        for features in augmented_features(symbols.rank):
            rank_features.append(features)
            ranks.append(rank)
        for features in augmented_features(symbols.suit):
            suit_features.append(features)
            suits.append(suit)
        cards += 1

    print(f"Prepared features from {cards} cards in {perf_counter() - start:.2f} s")
    if len(set(ranks)) != 13 or len(set(suits)) != 4:
        raise ValueError("Training requires all 13 ranks and 4 suits.")

    rank_model = fit_svm("Rank", rank_features, ranks)
    suit_model = fit_svm("Suit", suit_features, suits)
    data = pickle.dumps((rank_model, suit_model), protocol=4)
    MODEL_PATH.write_bytes(data)
    print(f"Model SHA-256: {sha256(data).hexdigest()}")
    print(f"Total training time: {perf_counter() - start:.2f} s")


if __name__ == "__main__":
    train()
