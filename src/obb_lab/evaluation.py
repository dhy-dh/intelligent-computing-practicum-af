from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import yaml

from .detector import OBBDetector
from .geometry import RotatedBox, read_yolo_obb_labels, rotated_iou


@dataclass(slots=True)
class ImageEvaluation:
    image_path: Path
    ground_truth: list[RotatedBox]
    predictions: list[RotatedBox]


def dataset_split(yaml_path: Path, split: str = "val") -> tuple[list[Path], Path, dict[int, str]]:
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(payload.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    value = payload[split]
    if isinstance(value, list):
        image_paths = []
        for item in value:
            image_paths.extend(_resolve_images(root, item))
    else:
        image_paths = _resolve_images(root, value)
    label_root = root / "labels" / split
    names_value = payload["names"]
    names = {int(key): str(name) for key, name in names_value.items()} if isinstance(names_value, dict) else dict(enumerate(names_value))
    return sorted(image_paths), label_root, names


def collect_evaluations(
    detector: OBBDetector,
    yaml_path: Path,
    split: str = "val",
    conf: float = 0.001,
    nms_iou: float = 0.7,
    imgsz: int = 1024,
    device: str | None = None,
) -> tuple[list[ImageEvaluation], dict[int, str]]:
    image_paths, label_root, names = dataset_split(yaml_path, split)
    evaluations = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        height, width = image.shape[:2]
        ground_truth = read_yolo_obb_labels(label_root / f"{image_path.stem}.txt", width, height)
        predictions, _ = detector.predict(image_path, conf, nms_iou, imgsz, device)
        evaluations.append(ImageEvaluation(image_path, ground_truth, predictions))
    return evaluations, names


def match_image(
    ground_truth: list[RotatedBox], predictions: list[RotatedBox], iou_threshold: float = 0.5
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    matches = []
    remaining_gt = set(range(len(ground_truth)))
    sorted_predictions = sorted(range(len(predictions)), key=lambda index: predictions[index].confidence, reverse=True)
    false_positive = []
    for prediction_index in sorted_predictions:
        prediction = predictions[prediction_index]
        candidates = [
            (gt_index, rotated_iou(ground_truth[gt_index], prediction))
            for gt_index in remaining_gt
            if ground_truth[gt_index].class_id == prediction.class_id
        ]
        if not candidates:
            false_positive.append(prediction_index)
            continue
        gt_index, best_iou = max(candidates, key=lambda item: item[1])
        if best_iou >= iou_threshold:
            remaining_gt.remove(gt_index)
            matches.append((gt_index, prediction_index, best_iou))
        else:
            false_positive.append(prediction_index)
    return matches, false_positive, sorted(remaining_gt)


def rotated_map(
    evaluations: Iterable[ImageEvaluation],
    class_names: dict[int, str],
    thresholds: Iterable[float] = tuple(np.arange(0.5, 0.96, 0.05)),
) -> dict:
    evaluations = list(evaluations)
    thresholds = [round(float(value), 2) for value in thresholds]
    per_class = {}
    aps_by_threshold = defaultdict(list)
    for class_id, class_name in class_names.items():
        class_result = {}
        for threshold in thresholds:
            total_gt = sum(sum(box.class_id == class_id for box in item.ground_truth) for item in evaluations)
            predictions = []
            gt_by_image = {}
            for image_index, item in enumerate(evaluations):
                gt_by_image[image_index] = [box for box in item.ground_truth if box.class_id == class_id]
                predictions.extend(
                    (box.confidence, image_index, box)
                    for box in item.predictions
                    if box.class_id == class_id
                )
            predictions.sort(key=lambda item: item[0], reverse=True)
            used = {index: set() for index in gt_by_image}
            tp, fp = [], []
            for _, image_index, prediction in predictions:
                candidates = [
                    (gt_index, rotated_iou(gt_box, prediction))
                    for gt_index, gt_box in enumerate(gt_by_image[image_index])
                    if gt_index not in used[image_index]
                ]
                if candidates:
                    gt_index, best_iou = max(candidates, key=lambda item: item[1])
                else:
                    gt_index, best_iou = -1, 0.0
                if best_iou >= threshold:
                    used[image_index].add(gt_index)
                    tp.append(1.0)
                    fp.append(0.0)
                else:
                    tp.append(0.0)
                    fp.append(1.0)
            ap, precision, recall = _average_precision(tp, fp, total_gt)
            class_result[f"AP{int(threshold * 100):02d}"] = ap
            class_result[f"P{int(threshold * 100):02d}"] = precision
            class_result[f"R{int(threshold * 100):02d}"] = recall
            if total_gt > 0:
                aps_by_threshold[threshold].append(ap)
        valid_aps = [class_result[f"AP{int(value * 100):02d}"] for value in thresholds]
        class_result["AP50_95"] = float(np.mean(valid_aps)) if valid_aps else 0.0
        per_class[str(class_id)] = {"name": class_name, **class_result}
    map_by_threshold = {
        f"mAP{int(threshold * 100):02d}": float(np.mean(values)) if values else 0.0
        for threshold, values in aps_by_threshold.items()
    }
    return {
        "metric": "101-point interpolated AP using exact convex-polygon rotated IoU",
        **map_by_threshold,
        "mAP50_95": float(np.mean(list(map_by_threshold.values()))) if map_by_threshold else 0.0,
        "per_class": per_class,
        "images": len(evaluations),
    }


def evaluate_model(
    weights: str | Path,
    yaml_path: Path,
    output_dir: Path,
    split: str = "val",
    conf: float = 0.001,
    nms_iou: float = 0.7,
    imgsz: int = 1024,
    device: str | None = None,
) -> dict:
    detector = OBBDetector(weights)
    evaluations, names = collect_evaluations(detector, yaml_path, split, conf, nms_iou, imgsz, device)
    metrics = rotated_map(evaluations, names)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rotated_map.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def _average_precision(tp: list[float], fp: list[float], total_gt: int) -> tuple[float, float, float]:
    if total_gt <= 0:
        return 0.0, 0.0, 0.0
    if not tp:
        return 0.0, 0.0, 0.0
    tp_cumulative = np.cumsum(tp)
    fp_cumulative = np.cumsum(fp)
    recall = tp_cumulative / total_gt
    precision = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1e-12)
    recall_points = np.linspace(0.0, 1.0, 101)
    interpolated = [float(np.max(precision[recall >= point])) if np.any(recall >= point) else 0.0 for point in recall_points]
    return float(np.mean(interpolated)), float(precision[-1]), float(recall[-1])


def _resolve_images(root: Path, value: str) -> list[Path]:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    if path.is_dir():
        return [item for item in path.iterdir() if item.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}]
    if path.suffix.lower() == ".txt":
        return [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [path]

