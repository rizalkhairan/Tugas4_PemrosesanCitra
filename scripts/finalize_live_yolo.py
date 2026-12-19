from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import yaml
from sklearn.metrics import accuracy_score, f1_score
from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer

from scripts.train_live_yolo import (
    ROOT,
    TASKS,
    THRESHOLDS,
    records,
    top_predictions,
    update_registry,
)


def training_provenance(output: Path) -> dict[str, int | bool | None]:
    results_path = output / "training" / "results.csv"
    args_path = output / "training" / "args.yaml"
    completed = selected = target = None
    if results_path.is_file():
        with results_path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if rows:
            completed = max(int(row["epoch"]) for row in rows)
            selected = int(max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))["epoch"])
    if args_path.is_file():
        target = int(yaml.safe_load(args_path.read_text(encoding="utf-8"))["epochs"])
    return {
        "training_target_epochs": target,
        "training_completed_epochs": completed,
        "selected_epoch": selected,
        "training_completed": completed is not None and target is not None and completed >= target,
    }


def finalize(args: argparse.Namespace) -> None:
    definition = TASKS[args.task]
    dataset: Path = definition["dataset"]
    output = args.artifact_root / args.task / "experiments" / args.experiment_id
    checkpoint = args.checkpoint or output / "training" / "weights" / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    metrics_path = output / "metrics-validation.json"
    if metrics_path.exists() and not args.overwrite:
        raise FileExistsError(f"Finalized artifact exists; pass --overwrite: {metrics_path}")

    output.mkdir(parents=True, exist_ok=True)
    best_path = output / "best.pt"
    strip_optimizer(checkpoint, str(best_path))
    best = YOLO(best_path)
    validation = records(dataset, "valid")
    raw_labels, raw_scores = top_predictions(
        best, validation, args.imgsz, args.batch, min(THRESHOLDS), args.iou
    )
    truth = [label for _, label in validation]
    threshold_scores: dict[str, float] = {}
    for threshold in THRESHOLDS:
        predicted = [
            label if score >= threshold else -1
            for label, score in zip(raw_labels, raw_scores, strict=True)
        ]
        threshold_scores[str(threshold)] = float(
            f1_score(
                truth,
                predicted,
                labels=list(range(len(best.names))),
                average="macro",
                zero_division=0,
            )
        )
    confidence = float(max(THRESHOLDS, key=lambda value: threshold_scores[str(value)]))
    predicted = [
        label if score >= confidence else -1
        for label, score in zip(raw_labels, raw_scores, strict=True)
    ]
    runtime_yaml = output / "runtime-data.yaml"
    detection = best.val(
        data=str(runtime_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        iou=args.iou,
        plots=True,
        project=str(output),
        name="validation",
        exist_ok=True,
    )
    metrics = {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(
            f1_score(
                truth,
                predicted,
                labels=list(range(len(best.names))),
                average="macro",
                zero_division=0,
            )
        ),
        "missed": int(predicted.count(-1)),
        "mAP50": float(detection.box.map50),
        "mAP50_95": float(detection.box.map),
        "selected_confidence": confidence,
        "threshold_macro_f1": threshold_scores,
    }
    provenance = training_provenance(output)
    config = {
        "schema_version": 1,
        "task": args.task,
        "experiment_id": args.experiment_id,
        "base_model": "yolo26n.pt",
        "train_imgsz": args.imgsz,
        "live_imgsz": int(definition["live_imgsz"]),
        "batch": args.batch,
        "seed": args.seed,
        "iou": args.iou,
        "nms": None,
        "max_det": int(definition["max_det"]),
        **provenance,
    }
    run = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint": hashlib.sha256((dataset / "manifest.csv").read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("ultralytics", "torch", "opencv-python-headless")
        },
        "source_checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (output / "metrics-validation.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    with (output / "predictions-validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image", "truth", "prediction", "confidence"))
        writer.writeheader()
        for (path, target), label, score in zip(validation, predicted, raw_scores, strict=True):
            writer.writerow({"image": path.name, "truth": target, "prediction": label, "confidence": score})
    (output / "NOTES.md").write_text(
        f"# {args.task} {args.experiment_id}\n\n"
        "Finalized YOLO26n checkpoint for live inference.\n\n"
        f"```json\n{json.dumps(config, indent=2)}\n```\n\n"
        f"```json\n{json.dumps(metrics, indent=2)}\n```\n",
        encoding="utf-8",
    )
    update_registry(args.artifact_root, args.task, args.experiment_id, definition, confidence, args.iou)
    print(json.dumps(metrics, indent=2))
    print(f"Finalized {args.task} live model at {best_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize and validate an interrupted live-YOLO checkpoint")
    parser.add_argument("--task", choices=tuple(TASKS), default="cards")
    parser.add_argument("--experiment-id", default="L1")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=4073)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "model" / "yolo-live")
    parser.add_argument("--overwrite", action="store_true")
    finalize(parser.parse_args())


if __name__ == "__main__":
    main()
