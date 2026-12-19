import json
from pathlib import Path

import joblib

from src.cv.classical_rps import ClassicalRpsDetector


def test_classical_detector_loads_selected_end_to_end_bundle(tmp_path: Path):
    artifact = tmp_path / "experiments" / "DEPLOY" / "model.joblib"
    artifact.parent.mkdir(parents=True)
    joblib.dump({"schema_version": 1, "kind": "end_to_end"}, artifact)
    (tmp_path / "selected.json").write_text(
        json.dumps({"schema_version": 1, "artifact": "experiments/DEPLOY/model.joblib"})
    )
    assert ClassicalRpsDetector(tmp_path)._load()["kind"] == "end_to_end"
