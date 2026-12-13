from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

from .rps_geometry import Box, yolo_to_box


CLASS_NAMES = ("paper", "rock", "scissors")


@dataclass(frozen=True)
class RpsRecord:
    split: str
    image_path: Path
    label_path: Path
    class_id: int
    class_name: str


@dataclass(frozen=True)
class LoadedRecord:
    record: RpsRecord
    image: np.ndarray
    box: Box


def default_dataset_root(project_root: Path) -> Path:
    return (
        project_root
        / "data"
        / "IF4073-Tugas4-Dataset"
        / "IF4073-Tugas4-Dataset"
        / "rock-paper-scissors"
    )


def load_records(dataset_root: Path, split: str) -> list[RpsRecord]:
    manifest = dataset_root / "manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest}")
    records: list[RpsRecord] = []
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != split:
                continue
            image_path = dataset_root / Path(row["image_path"])
            label_path = dataset_root / split / "labels" / f"{image_path.stem}.txt"
            record = RpsRecord(
                split=split,
                image_path=image_path,
                label_path=label_path,
                class_id=int(row["class_id"]),
                class_name=row["class_name"],
            )
            if record.class_name != CLASS_NAMES[record.class_id]:
                raise ValueError(f"Unexpected class mapping in {manifest}: {row}")
            records.append(record)
    return records


def load_record(record: RpsRecord) -> LoadedRecord:
    image = decode_image(record.image_path.read_bytes())
    values = record.label_path.read_text(encoding="utf-8").strip().split()
    if len(values) != 5:
        raise ValueError(f"Expected one YOLO box in {record.label_path}")
    class_id = int(values[0])
    if class_id != record.class_id:
        raise ValueError(f"Manifest/label mismatch for {record.image_path}")
    height, width = image.shape[:2]
    box = yolo_to_box(*map(float, values[1:]), width, height)
    return LoadedRecord(record=record, image=image, box=box)


def decode_image(data: bytes) -> np.ndarray:
    with Image.open(BytesIO(data)) as source:
        corrected = ImageOps.exif_transpose(source).convert("RGB")
        return np.asarray(corrected)


def dataset_fingerprint(records: Iterable[RpsRecord]) -> str:
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: str(item.image_path)):
        digest.update(record.split.encode())
        digest.update(str(record.image_path.name).encode())
        digest.update(record.label_path.read_bytes())
        digest.update(str(record.image_path.stat().st_size).encode())
    return digest.hexdigest()


def audit_dataset(dataset_root: Path) -> dict[str, object]:
    expected = {"train": 483, "valid": 138, "test": 69}
    report: dict[str, object] = {"dataset_root": str(dataset_root), "splits": {}}
    for split, expected_count in expected.items():
        records = load_records(dataset_root, split)
        counts = {name: 0 for name in CLASS_NAMES}
        for record in records:
            if not record.image_path.is_file() or not record.label_path.is_file():
                raise FileNotFoundError(record.image_path)
            loaded = load_record(record)
            if loaded.box.area <= 0:
                raise ValueError(f"Invalid box: {record.label_path}")
            counts[record.class_name] += 1
        if len(records) != expected_count:
            raise ValueError(f"Expected {expected_count} {split} images, found {len(records)}")
        report["splits"][split] = {"count": len(records), "classes": counts}
    report["fingerprint"] = dataset_fingerprint(
        record for split in expected for record in load_records(dataset_root, split)
    )
    return report
