from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt

from scripts.train_classical_rps import ROOT, limited, score_metrics
from src.cv.rps_artifacts import load_artifact
from src.cv.rps_data import CLASS_NAMES, dataset_fingerprint, decode_image, default_dataset_root, load_records
from src.cv.rps_detection import Detection, detect_hand
from src.cv.rps_features import FeatureConfig, crop_box, extract_features, hog_visualization, normalize_roi
from src.cv.rps_geometry import Box, intersection_over_union, yolo_to_box


FAILURE_LABEL = "failure"


def ground_truth_box(label_path: Path, width: int, height: int) -> Box:
    values = label_path.read_text(encoding="utf-8").strip().split()
    if len(values) != 5:
        raise ValueError(f"Expected one YOLO box in {label_path}")
    return yolo_to_box(*map(float, values[1:]), width, height)


def draw_box(image: np.ndarray, box: Box, color: tuple[int, int, int], label: str, thickness: int = 3) -> None:
    x1, y1, x2, y2 = box.as_int()
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(image, label, (x1, max(22, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)


def render_example(source: np.ndarray, truth_box: Box, detection: Detection | None, feature: FeatureConfig, row: dict[str, object]) -> bytes:
    annotated = source.copy()
    draw_box(annotated, truth_box, (40, 120, 255), "ground truth (evaluation only)", 2)
    normalized = hog_image = None
    if detection is not None:
        color = (30, 180, 30) if row["correct"] else (220, 50, 50)
        draw_box(annotated, detection.box, color, f"detected {detection.score:.2f}")
        roi = crop_box(source, detection.box)
        normalized = normalize_roi(roi, feature)
        hog_image = hog_visualization(roi, feature)

    figure, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    axes[0].imshow(source); axes[0].set_title("Input image")
    axes[1].imshow(annotated); axes[1].set_title(f"Localization (IoU={row['iou']:.3f})")
    if normalized is not None:
        axes[2].imshow(normalized); axes[2].set_title("Normalized detected ROI")
        axes[3].imshow(hog_image, cmap="gray"); axes[3].set_title("HOG visualization")
    else:
        axes[2].text(0.5, 0.5, "No hand detected", ha="center", va="center")
        axes[3].text(0.5, 0.5, "No HOG features", ha="center", va="center")
    for axis in axes: axis.axis("off")
    figure.suptitle(
        f"Truth: {row['truth_label']} | Prediction: {row['prediction_label']} | Processing: {row['processing_ms']:.1f} ms",
        fontsize=12,
    )
    figure.tight_layout()
    with BytesIO() as stream:
        figure.savefig(stream, format="png", dpi=150, bbox_inches="tight")
        result = stream.getvalue()
    plt.close(figure)
    return result


def round_robin_examples(candidates: dict[int, list[tuple[dict[str, object], bytes]]], count: int) -> list[tuple[dict[str, object], bytes]]:
    selected: list[tuple[dict[str, object], bytes]] = []
    offset = 0
    while len(selected) < count:
        added = False
        for class_id in range(len(CLASS_NAMES)):
            items = candidates.get(class_id, [])
            if offset < len(items):
                selected.append(items[offset]); added = True
                if len(selected) == count: break
        if not added: break
        offset += 1
    return selected


def save_examples(output: Path, correct: dict[int, list[tuple[dict[str, object], bytes]]], incorrect: dict[int, list[tuple[dict[str, object], bytes]]], count: int) -> list[dict[str, object]]:
    example_dir = output / "examples"; example_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for outcome, candidates in (("correct", correct), ("incorrect", incorrect)):
        for index, (row, image) in enumerate(round_robin_examples(candidates, count), start=1):
            filename = f"{outcome}-{index:02d}-{Path(str(row['image'])).stem}.png"
            (example_dir / filename).write_bytes(image)
            manifest.append({"outcome": outcome, "file": f"examples/{filename}", "image": row["image"], "truth": row["truth_label"], "prediction": row["prediction_label"], "iou": row["iou"], "processing_ms": row["processing_ms"]})
    with (output / "examples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]) if manifest else ["outcome", "file"])
        writer.writeheader(); writer.writerows(manifest)
    return manifest


def save_confusion_matrix(output: Path, truth: list[int], predicted: list[int]) -> list[list[int]]:
    prediction_ids = [0, 1, 2, -1]
    matrix = [[0 for _ in prediction_ids] for _ in CLASS_NAMES]
    for target, prediction in zip(truth, predicted, strict=True):
        matrix[target][prediction_ids.index(prediction) if prediction in prediction_ids else 3] += 1
    prediction_names = [*CLASS_NAMES, FAILURE_LABEL]
    with (output / "confusion-matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream); writer.writerow(["truth/prediction", *prediction_names])
        for class_name, values in zip(CLASS_NAMES, matrix, strict=True): writer.writerow([class_name, *values])
    figure, axis = plt.subplots(figsize=(7, 5)); image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(prediction_names)), prediction_names); axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_xlabel("Predicted class"); axis.set_ylabel("True class")
    for row_index, values in enumerate(matrix):
        for column_index, value in enumerate(values): axis.text(column_index, row_index, str(value), ha="center", va="center")
    figure.colorbar(image, ax=axis); figure.tight_layout(); figure.savefig(output / "confusion-matrix.png", dpi=180); plt.close(figure)
    return matrix


def analysis_markdown(metrics: dict[str, object], rows: list[dict[str, object]], examples: list[dict[str, object]]) -> str:
    incorrect = [row for row in rows if not row["correct"]]
    poor = [row for row in incorrect if float(row["iou"]) < 0.3]
    zero = [row for row in incorrect if float(row["iou"]) == 0.0]
    lines = [
        f"# Classical RPS evaluation: {metrics['experiment']}", "",
        f"- Split: **{metrics['split']}**", f"- Images: **{metrics['count']}**",
        f"- Accuracy: **{metrics['accuracy']:.4f}**", f"- Macro F1: **{metrics['macro_f1']:.4f}**",
        f"- Recognition failures: **{metrics['failures']}**",
        f"- Mean processing time: **{metrics['mean_processing_ms']:.2f} ms/image**",
        f"- Median processing time: **{metrics['median_processing_ms']:.2f} ms/image**",
        f"- P95 processing time: **{metrics['p95_processing_ms']:.2f} ms/image**", "",
        "Timing includes image decoding, preprocessing, hand localization, HOG extraction, and classification. It excludes disk reads, ground-truth parsing, model loading, plotting, and training.", "",
        "## Per-class results", "", "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|",
    ]
    for name in CLASS_NAMES:
        value = metrics["per_class"][name]
        lines.append(f"| {name} | {value['precision']:.4f} | {value['recall']:.4f} | {value['f1']:.4f} | {value['support']} |")
    lines += [
        "", "## Error diagnostics", "",
        f"There were **{len(incorrect)}** incorrect predictions. Of these, **{len(poor)}** had localization IoU below 0.3 and **{len(zero)}** had zero overlap with the annotated hand. Low IoU is evidence that localization contributed; errors with adequate IoU are more consistent with feature or classifier confusion.", "",
        "Use the saved panels to discuss background texture, hand scale, box alignment, gesture silhouette, illumination, and HOG similarity. Do not infer a cause from aggregate metrics alone.", "",
        "## Saved examples", "", "| Outcome | Source image | Truth | Prediction | IoU | Panel |", "|---|---|---|---|---:|---|",
    ]
    for example in examples:
        lines.append(f"| {example['outcome']} | {example['image']} | {example['truth']} | {example['prediction']} | {float(example['iou']):.3f} | [{Path(str(example['file'])).name}]({example['file']}) |")
    lines += ["", "## Reproducibility warning", "", "This output comes from the frozen artifact and split recorded in `run.json`. Do not tune parameters from test results or repeatedly replace the final test evaluation.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a frozen classical RPS artifact")
    parser.add_argument("--experiment"); parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--dataset-root", type=Path, default=default_dataset_root(ROOT))
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "model" / "classical-rps")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "classical-rps")
    parser.add_argument("--max-images", type=int, help="Class-balanced smoke-test limit; never a final result")
    parser.add_argument("--examples-per-outcome", type=int, default=3); parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_final_test: raise SystemExit("Test evaluation requires --confirm-final-test after configuration is frozen.")
    if args.split == "test" and args.max_images: raise SystemExit("Do not combine --max-images with final test evaluation. Use --split valid for smoke tests.")
    if args.examples_per_outcome < 0: raise ValueError("--examples-per-outcome must be non-negative")

    if args.experiment:
        experiment = args.experiment.upper(); artifact_path = args.artifact_root / "experiments" / experiment / "model.joblib"
    else:
        pointer = json.loads((args.artifact_root / "selected.json").read_text(encoding="utf-8"))
        experiment = pointer["experiment_id"]; artifact_path = args.artifact_root / pointer["artifact"]
    output_label = args.split if not args.max_images else f"{args.split}-smoke-{args.max_images}"
    output = args.output_root / experiment / output_label
    if (output / "metrics.json").exists() and not args.overwrite: raise FileExistsError(f"Evaluation already exists; pass --overwrite deliberately: {output}")
    output.mkdir(parents=True, exist_ok=True)

    bundle = load_artifact(artifact_path)
    if bundle["kind"] != "end_to_end": raise ValueError("Evaluation requires an end-to-end deployment artifact")
    classifier_bundle, detector_bundle = bundle["classifier"], bundle["detector"]
    classifier_feature = FeatureConfig(**classifier_bundle["feature"]); detector_feature = FeatureConfig(**detector_bundle["feature"])
    all_records = load_records(args.dataset_root, args.split); records = limited(all_records, args.max_images) if args.max_images else all_records
    warm = np.zeros((256, 256, 3), dtype=np.uint8)
    detect_hand(warm, detector_bundle["model"], detector_feature, detector_bundle["scan"])
    classifier_bundle["model"].predict(extract_features(warm, classifier_feature).reshape(1, -1))

    truth: list[int] = []; predicted: list[int] = []; rows: list[dict[str, object]] = []; times: list[float] = []
    correct_candidates: dict[int, list[tuple[dict[str, object], bytes]]] = defaultdict(list)
    incorrect_candidates: dict[int, list[tuple[dict[str, object], bytes]]] = defaultdict(list)
    evaluation_started = time.perf_counter()
    for index, record in enumerate(records, start=1):
        image_bytes = record.image_path.read_bytes()
        started = time.perf_counter(); source = decode_image(image_bytes)
        detection, _ = detect_hand(source, detector_bundle["model"], detector_feature, detector_bundle["scan"]); value = -1
        if detection is not None:
            roi = crop_box(source, detection.box)
            value = int(classifier_bundle["model"].predict(extract_features(roi, classifier_feature).reshape(1, -1))[0])
        processing_ms = (time.perf_counter() - started) * 1000
        annotated_box = ground_truth_box(record.label_path, source.shape[1], source.shape[0])
        overlap = intersection_over_union(detection.box, annotated_box) if detection else 0.0; is_correct = value == record.class_id
        row: dict[str, object] = {"image": record.image_path.name, "truth": record.class_id, "truth_label": record.class_name, "prediction": value, "prediction_label": CLASS_NAMES[value] if value >= 0 else FAILURE_LABEL, "correct": int(is_correct), "failure": int(value < 0), "detected": int(detection is not None), "detection_score": float(detection.score) if detection else "", "iou": float(overlap), "processing_ms": float(processing_ms)}
        truth.append(record.class_id); predicted.append(value); times.append(processing_ms); rows.append(row)
        group = correct_candidates if is_correct else incorrect_candidates
        if len(group[record.class_id]) < args.examples_per_outcome:
            group[record.class_id].append((row, render_example(source, annotated_box, detection, classifier_feature, row)))
        elapsed = time.perf_counter() - evaluation_started; eta = elapsed / index * (len(records) - index)
        print(f"[{index:>3}/{len(records)}] {record.image_path.name}: {row['truth_label']} -> {row['prediction_label']} | {processing_ms:.0f} ms | ETA {eta / 60:.1f} min", flush=True)

    metrics = score_metrics(truth, predicted); overlaps = np.asarray([float(row["iou"]) for row in rows])
    metrics.update({"experiment": experiment, "classifier_experiment": bundle.get("classifier_experiment"), "detector_experiment": bundle.get("detector_experiment"), "split": args.split, "count": len(rows), "is_smoke_test": bool(args.max_images), "mean_processing_ms": float(np.mean(times)), "median_processing_ms": float(np.median(times)), "p95_processing_ms": float(np.percentile(times, 95)), "localization_recall_iou_0_3": float(np.mean(overlaps >= 0.3)), "localization_recall_iou_0_5": float(np.mean(overlaps >= 0.5)), "mean_iou": float(np.mean(overlaps)), "timing_scope": "image decoding + preprocessing + hand localization + HOG extraction + classification; excludes disk I/O, ground-truth parsing, model loading, plotting, and training"})
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    matrix = save_confusion_matrix(output, truth, predicted)
    examples = save_examples(output, correct_candidates, incorrect_candidates, args.examples_per_outcome)
    (output / "evaluation-summary.md").write_text(analysis_markdown(metrics, rows, examples), encoding="utf-8")
    run = {"experiment": experiment, "split": args.split, "count": len(records), "dataset_fingerprint": dataset_fingerprint(records), "artifact": str(artifact_path), "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(), "confusion_matrix": matrix, "command_guard": "--confirm-final-test required for test split"}
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2)); print(f"Saved complete evaluation to {output}")


if __name__ == "__main__": main()
