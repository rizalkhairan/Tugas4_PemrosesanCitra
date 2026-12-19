from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import accuracy_score, f1_score
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "gestures": {
        "dataset": ROOT / "data" / "IF4073-Tugas4-Dataset" / "IF4073-Tugas4-Dataset" / "rock-paper-scissors",
        "live_imgsz": 512,
        "max_det": 5,
    },
    "cards": {
        "dataset": ROOT / "data" / "IF4073-Tugas4-Dataset" / "IF4073-Tugas4-Dataset" / "playing-cards",
        "live_imgsz": 640,
        "max_det": 50,
    },
}
THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60)


def records(dataset: Path, split: str) -> list[tuple[Path, int]]:
    result = []
    with (dataset / "manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == split:
                result.append((dataset / row["image_path"], int(row["class_id"])))
    return result


def top_predictions(model: YOLO, items: list[tuple[Path, int]], imgsz: int, batch: int, conf: float, iou: float) -> tuple[list[int], list[float]]:
    labels: list[int] = []
    scores: list[float] = []
    paths = [str(path) for path, _ in items]
    for offset in range(0, len(paths), batch):
        results = model.predict(source=paths[offset : offset + batch], stream=True, imgsz=imgsz, batch=batch, conf=conf, iou=iou, verbose=False)
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                labels.append(-1); scores.append(0.0); continue
            top = int(boxes.conf.argmax().item())
            labels.append(int(boxes.cls[top].item())); scores.append(float(boxes.conf[top].item()))
    return labels, scores


def train_task(task: str, args: argparse.Namespace) -> None:
    definition = TASKS[task]
    dataset: Path = definition["dataset"]
    yaml_path = dataset / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(yaml_path)
    output = args.artifact_root / task / "experiments" / args.experiment_id
    output.mkdir(parents=True, exist_ok=True)
    if (output / "best.pt").exists() and not args.overwrite:
        raise FileExistsError(f"Artifact exists; pass --overwrite: {output}")
    source_config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    runtime_yaml = output / "runtime-data.yaml"
    runtime_yaml.write_text(yaml_module_dump({"path": str(dataset.resolve()), "train": "train/images", "val": "valid/images", "test": "test/images", "nc": source_config["nc"], "names": source_config["names"]}), encoding="utf-8")
    model = YOLO(args.base_model)
    model.train(data=str(runtime_yaml), imgsz=args.imgsz, batch=args.batch, epochs=args.epochs, patience=args.patience, optimizer="auto", seed=args.seed, deterministic=True, device=args.device, iou=args.iou, project=str(output), name="training", exist_ok=True, plots=True)
    best_source = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best_source.is_file():
        raise FileNotFoundError(best_source)
    best_path = output / "best.pt"
    shutil.copy2(best_source, best_path)
    best = YOLO(best_path)
    validation = records(dataset, "valid")
    raw_labels, raw_scores = top_predictions(best, validation, args.imgsz, args.batch, min(THRESHOLDS), args.iou)
    truth = [label for _, label in validation]
    threshold_scores = {}
    for threshold in THRESHOLDS:
        predicted = [label if score >= threshold else -1 for label, score in zip(raw_labels, raw_scores, strict=True)]
        threshold_scores[str(threshold)] = float(f1_score(truth, predicted, labels=list(range(len(best.names))), average="macro", zero_division=0))
    confidence = float(max(THRESHOLDS, key=lambda item: threshold_scores[str(item)]))
    predicted = [label if score >= confidence else -1 for label, score in zip(raw_labels, raw_scores, strict=True)]
    detection = best.val(data=str(runtime_yaml), split="val", imgsz=args.imgsz, batch=args.batch, device=args.device, iou=args.iou, plots=True, project=str(output), name="validation", exist_ok=True)
    metrics = {"accuracy": float(accuracy_score(truth, predicted)), "macro_f1": float(f1_score(truth, predicted, labels=list(range(len(best.names))), average="macro", zero_division=0)), "missed": int(predicted.count(-1)), "mAP50": float(detection.box.map50), "mAP50_95": float(detection.box.map), "selected_confidence": confidence, "threshold_macro_f1": threshold_scores}
    config = {"schema_version": 1, "task": task, "experiment_id": args.experiment_id, "base_model": args.base_model, "train_imgsz": args.imgsz, "live_imgsz": int(definition["live_imgsz"]), "batch": args.batch, "epochs": args.epochs, "patience": args.patience, "seed": args.seed, "iou": args.iou, "nms": None, "max_det": int(definition["max_det"])}
    fingerprint = hashlib.sha256((dataset / "manifest.csv").read_bytes()).hexdigest()
    run = {"created_at": datetime.now(timezone.utc).isoformat(), "dataset_fingerprint": fingerprint, "platform": platform.platform(), "packages": {name: importlib.metadata.version(name) for name in ("ultralytics", "torch", "opencv-python-headless")}, "checkpoint_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest()}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "metrics-validation.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    with (output / "predictions-validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image", "truth", "prediction", "confidence")); writer.writeheader()
        for (path, target), label, score in zip(validation, predicted, raw_scores, strict=True): writer.writerow({"image": path.name, "truth": target, "prediction": label, "confidence": score})
    (output / "NOTES.md").write_text(f"# {task} {args.experiment_id}\n\nYOLO26n live candidate trained from `{args.base_model}`.\n\n```json\n{json.dumps(config, indent=2)}\n```\n\n```json\n{json.dumps(metrics, indent=2)}\n```\n")
    update_registry(args.artifact_root, task, args.experiment_id, definition, confidence, args.iou)
    print(json.dumps(metrics, indent=2)); print(f"Saved {task} live model to {output}")


def update_registry(root: Path, task: str, experiment_id: str, definition: dict, confidence: float, iou: float) -> None:
    registry_path = root / "selected-live.json"
    registry = json.loads(registry_path.read_text()) if registry_path.is_file() else {"schema_version": 1}
    registry[task] = {"experiment_id": experiment_id, "weights": f"{task}/experiments/{experiment_id}/best.pt", "backend": "pytorch", "imgsz": int(definition["live_imgsz"]), "conf": confidence, "iou": iou, "nms": None, "max_det": int(definition["max_det"])}
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")


def yaml_module_dump(value: dict) -> str:
    return yaml.safe_dump(value, sort_keys=False, allow_unicode=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26n live models")
    parser.add_argument("--task", choices=["gestures", "cards", "all"], default="all")
    parser.add_argument("--base-model", default="yolo26n.pt")
    parser.add_argument("--experiment-id", default="L1")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=4073)
    parser.add_argument("--device", default="0")
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "model" / "yolo-live")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for task in TASKS if args.task == "all" else (args.task,): train_task(task, args)


if __name__ == "__main__": main()
