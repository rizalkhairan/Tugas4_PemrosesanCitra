from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib


PACKAGES = ("numpy", "opencv-python-headless", "Pillow", "scikit-image", "scikit-learn", "joblib")


def save_artifact(root: Path, experiment_id: str, bundle: dict, config: dict, metrics: dict, provenance: dict, predictions: list[dict]) -> Path:
    directory = root / "experiments" / experiment_id
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, directory / "model.joblib", compress=3)
    _write_json(directory / "config.json", config)
    _write_json(directory / "metrics.json", metrics)
    _write_json(directory / "run.json", {**environment_info(), **provenance})
    if predictions:
        import csv
        with (directory / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)
    (directory / "NOTES.md").write_text(_notes(experiment_id, config, metrics), encoding="utf-8")
    return directory


def load_artifact(path: Path) -> dict:
    bundle = joblib.load(path)
    if bundle.get("schema_version") != 1:
        raise ValueError(f"Unsupported classical RPS artifact schema: {bundle.get('schema_version')}")
    return bundle


def environment_info() -> dict[str, object]:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"created_at": datetime.now(timezone.utc).isoformat(), "python": sys.version, "platform": platform.platform(), "packages": versions}


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _notes(experiment_id: str, config: dict, metrics: dict) -> str:
    return f"# Experiment {experiment_id}\n\n{config.get('description', '')}\n\n## Configuration\n\n```json\n{json.dumps(config, indent=2, default=str)}\n```\n\n## Validation metrics\n\n```json\n{json.dumps(metrics, indent=2, default=str)}\n```\n"
