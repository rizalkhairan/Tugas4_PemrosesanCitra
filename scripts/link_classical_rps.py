from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.cv.rps_artifacts import load_artifact, save_artifact


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Link completed classical RPS components for GUI deployment without end-to-end evaluation"
    )
    parser.add_argument("--classifier", default="A6")
    parser.add_argument("--detector", default="B3")
    parser.add_argument("--deployment-id", default="DEPLOY-A6-B3")
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "model" / "classical-rps")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    classifier_dir = args.artifact_root / "experiments" / args.classifier
    detector_dir = args.artifact_root / "experiments" / args.detector
    classifier = load_artifact(classifier_dir / "model.joblib")
    detector = load_artifact(detector_dir / "model.joblib")
    if classifier.get("kind") != "classifier":
        raise ValueError(f"{args.classifier} is not a classifier artifact")
    if detector.get("kind") != "detector":
        raise ValueError(f"{args.detector} is not a detector artifact")

    target = args.artifact_root / "experiments" / args.deployment_id / "model.joblib"
    if target.exists() and not args.overwrite:
        raise FileExistsError(f"Deployment exists; pass --overwrite: {target}")

    classifier_metrics = json.loads((classifier_dir / "metrics.json").read_text(encoding="utf-8"))
    detector_metrics = json.loads((detector_dir / "metrics.json").read_text(encoding="utf-8"))
    config = {
        "id": args.deployment_id,
        "stage": "deployment",
        "description": (
            f"GUI deployment linking classifier {args.classifier} and detector {args.detector}; "
            "combined validation was explicitly skipped by user request"
        ),
        "classifier_experiment": args.classifier,
        "detector_experiment": args.detector,
        "end_to_end_validated": False,
    }
    metrics = {
        "end_to_end_validated": False,
        "accuracy": None,
        "macro_f1": None,
        "classifier_validation": classifier_metrics,
        "detector_validation": detector_metrics,
    }
    bundle = {
        "schema_version": 1,
        "kind": "end_to_end",
        "classifier": classifier,
        "detector": detector,
        "classifier_experiment": args.classifier,
        "detector_experiment": args.detector,
        "config": config,
    }
    directory = save_artifact(
        args.artifact_root,
        args.deployment_id,
        bundle,
        config,
        metrics,
        {
            "classifier_experiment": args.classifier,
            "detector_experiment": args.detector,
            "selection_basis": "best completed component validation metrics",
            "end_to_end_validation_skipped": True,
        },
        [],
    )
    pointer = {
        "schema_version": 1,
        "experiment_id": args.deployment_id,
        "artifact": f"experiments/{args.deployment_id}/model.joblib",
        "classifier_experiment": args.classifier,
        "detector_experiment": args.detector,
        "end_to_end_validated": False,
    }
    (args.artifact_root / "selected.json").write_text(
        json.dumps(pointer, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Linked classical RPS deployment: {directory}")
    print(json.dumps(pointer, indent=2))


if __name__ == "__main__":
    main()
