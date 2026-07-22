from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .datasets import IMAGE_SUFFIXES, validate_dataset_yaml, write_dataset_yaml, write_manifest
from .geometry import RotatedBox, parse_yolo_obb_line, polygon_area, yolo_obb_line
from .reliability import atomic_write_json, sha256_file


def clean_yolo_obb_dataset(yaml_path: Path, report_path: Path | None = None) -> dict[str, Any]:
    """Read-only integrity, annotation, resolution and duplicate audit."""
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(payload["path"])
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    report: dict[str, Any] = {"dataset": str(yaml_path.resolve()), "splits": {}, "errors": [], "duplicates": []}
    hashes: dict[str, str] = {}
    for split in ("train", "val", "test"):
        if split not in payload:
            continue
        image_dir = root / payload[split]
        label_dir = root / str(payload[split]).replace("images", "labels", 1)
        class_counts: Counter[int] = Counter()
        resolutions: Counter[str] = Counter()
        image_count = object_count = empty_count = 0
        for image_path in sorted(path for path in image_dir.glob("*.*") if path.suffix.lower() in IMAGE_SUFFIXES):
            image = cv2.imread(str(image_path))
            if image is None:
                report["errors"].append({"type": "corrupt_image", "path": str(image_path)})
                continue
            image_count += 1
            height, width = image.shape[:2]
            resolutions[f"{width}x{height}"] += 1
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in hashes:
                report["duplicates"].append({"first": hashes[digest], "duplicate": str(image_path), "sha256": digest})
            else:
                hashes[digest] = str(image_path)
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                report["errors"].append({"type": "missing_label", "path": str(label_path)})
                continue
            local_objects = 0
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    class_id, polygon = parse_yolo_obb_line(line, width, height)
                    if polygon_area(polygon) < 4.0:
                        raise ValueError("polygon area below 4 pixels")
                except ValueError as error:
                    report["errors"].append(
                        {"type": "invalid_label", "path": str(label_path), "line": line_number, "error": str(error)}
                    )
                    continue
                class_counts[class_id] += 1
                object_count += 1
                local_objects += 1
            empty_count += int(local_objects == 0)
        report["splits"][split] = {
            "images": image_count,
            "objects": object_count,
            "empty_images": empty_count,
            "class_counts": dict(class_counts),
            "resolutions": dict(resolutions.most_common()),
        }
    report["valid"] = not report["errors"]
    if report_path is not None:
        atomic_write_json(report_path, report)
    return report


def augment_yolo_obb_dataset(
    yaml_path: Path,
    output_root: Path,
    copies_per_image: int = 2,
    seed: int = 42,
) -> Path:
    """Albumentations ReplayCompose pipeline with synchronized OBB corner transforms and provenance."""
    try:
        import albumentations as A
    except ImportError as error:
        raise RuntimeError("Install albumentations to run task E") from error

    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    source_root = Path(payload["path"])
    if not source_root.is_absolute():
        source_root = (yaml_path.parent / source_root).resolve()
    names_value = payload["names"]
    names = list(names_value.values()) if isinstance(names_value, dict) else list(names_value)
    output_root.mkdir(parents=True, exist_ok=True)
    runtime = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "opencv": cv2.__version__,
        "albumentations": A.__version__,
    }
    transform = A.ReplayCompose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.15),
            A.Affine(scale=(0.85, 1.15), translate_percent=(-0.08, 0.08), rotate=(-45, 45), shear=(-8, 8), p=0.9),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
            A.HueSaturationValue(hue_shift_limit=12, sat_shift_limit=25, val_shift_limit=18, p=0.4),
            A.ToGray(p=0.15),
            A.GaussNoise(p=0.2),
        ],
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )
    metadata_path = output_root / "provenance.jsonl"
    rng = np.random.default_rng(seed)
    temporary_metadata = metadata_path.with_suffix(metadata_path.suffix + f".{os.getpid()}.tmp")
    with temporary_metadata.open("w", encoding="utf-8", newline="\n") as metadata_stream:
        for split in ("train", "val", "test"):
            if split not in payload:
                continue
            source_images = source_root / payload[split]
            source_labels = source_root / str(payload[split]).replace("images", "labels", 1)
            destination_images = output_root / "images" / split
            destination_labels = output_root / "labels" / split
            destination_images.mkdir(parents=True, exist_ok=True)
            destination_labels.mkdir(parents=True, exist_ok=True)
            for image_path in sorted(path for path in source_images.glob("*.*") if path.suffix.lower() in IMAGE_SUFFIXES):
                label_path = source_labels / f"{image_path.stem}.txt"
                _hardlink_or_copy(image_path, destination_images / image_path.name)
                if label_path.exists():
                    _hardlink_or_copy(label_path, destination_labels / label_path.name)
                if split != "train":
                    continue
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                height, width = image.shape[:2]
                boxes = []
                if label_path.exists():
                    for line in label_path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            class_id, polygon = parse_yolo_obb_line(line, width, height)
                            boxes.append((class_id, polygon))
                flat_keypoints = [tuple(point) for _, polygon in boxes for point in polygon]
                for copy_index in range(copies_per_image):
                    local_seed = int(rng.integers(0, 2**31 - 1))
                    np.random.seed(local_seed)
                    transform.set_random_seed(local_seed)
                    transformed = transform(image=image, keypoints=flat_keypoints)
                    augmented = transformed["image"]
                    aug_height, aug_width = augmented.shape[:2]
                    points = (
                        np.asarray(transformed["keypoints"], dtype=np.float32).reshape(-1, 4, 2)
                        if boxes
                        else np.empty((0, 4, 2), np.float32)
                    )
                    labels = []
                    kept = 0
                    for (class_id, _), polygon in zip(boxes, points):
                        polygon[:, 0] = np.clip(polygon[:, 0], 0, aug_width - 1)
                        polygon[:, 1] = np.clip(polygon[:, 1], 0, aug_height - 1)
                        if polygon_area(polygon) < 9.0:
                            continue
                        box = RotatedBox.from_polygon(polygon, class_id)
                        labels.append(yolo_obb_line(class_id, box.polygon(), aug_width, aug_height))
                        kept += 1
                    suffix = f"_aug{copy_index + 1:02d}"
                    output_image = destination_images / f"{image_path.stem}{suffix}.jpg"
                    output_label = destination_labels / f"{image_path.stem}{suffix}.txt"
                    if not cv2.imwrite(str(output_image), augmented, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise OSError(f"Failed to write augmented image: {output_image}")
                    output_label.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
                    record = {
                        "schema_version": 1,
                        "output_image": str(output_image.resolve()),
                        "output_label": str(output_label.resolve()),
                        "output_image_sha256": sha256_file(output_image),
                        "source_image": str(image_path.resolve()),
                        "source_image_sha256": sha256_file(image_path),
                        "source_label": str(label_path.resolve()),
                        "source_label_sha256": sha256_file(label_path) if label_path.exists() else None,
                        "source_dataset": str(yaml_path.resolve()),
                        "seed": local_seed,
                        "objects_before": len(boxes),
                        "objects_after": kept,
                        "transform_replay": _compact_replay(transformed["replay"]),
                        "runtime": runtime,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                    metadata_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    metadata_stream.flush()
    os.replace(temporary_metadata, metadata_path)
    output_yaml = write_dataset_yaml(output_root / "data.yaml", output_root, names)
    validate_dataset_yaml(output_yaml)
    write_manifest(output_root, output_yaml)
    export_yolo_obb_to_coco(output_yaml, output_root / "annotations_train.coco.json", "train")
    create_augmentation_preview(metadata_path, output_root / "augmentation_preview.png")
    return output_yaml


def export_yolo_obb_to_coco(yaml_path: Path, output_path: Path, split: str = "train") -> Path:
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(payload["path"])
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    image_dir = root / payload[split]
    label_dir = root / str(payload[split]).replace("images", "labels", 1)
    names_value = payload["names"]
    names = {int(key): value for key, value in names_value.items()} if isinstance(names_value, dict) else dict(enumerate(names_value))
    coco: dict[str, Any] = {
        "info": {"description": "YOLO OBB dataset converted to COCO polygon format"},
        "images": [],
        "annotations": [],
        "categories": [{"id": class_id + 1, "name": name} for class_id, name in names.items()],
    }
    annotation_id = 1
    for image_id, image_path in enumerate(sorted(path for path in image_dir.glob("*.*") if path.suffix.lower() in IMAGE_SUFFIXES), 1):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        coco["images"].append({"id": image_id, "file_name": image_path.name, "width": width, "height": height})
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id, polygon = parse_yolo_obb_line(line, width, height)
            x_min, y_min = polygon.min(axis=0)
            x_max, y_max = polygon.max(axis=0)
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": class_id + 1,
                    "segmentation": [polygon.reshape(-1).round(3).tolist()],
                    "bbox": [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)],
                    "area": polygon_area(polygon),
                    "iscrowd": 0,
                }
            )
            annotation_id += 1
    atomic_write_json(output_path, coco)
    return output_path


def create_augmentation_preview(
    metadata_path: Path,
    output_path: Path,
    max_items: int = 6,
    panel_size: tuple[int, int] = (420, 280),
) -> Path:
    """Render original/augmented pairs with synchronized OBB annotations."""
    records = []
    with metadata_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
            if len(records) >= max_items:
                break
    if not records:
        raise ValueError(f"No provenance records found in {metadata_path}")
    rows = [render_augmentation_pair(record, panel_size) for record in records]
    grid = np.concatenate(rows, axis=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Failed to write augmentation preview: {output_path}")
    return output_path


def render_augmentation_pair(
    record: dict[str, Any],
    panel_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Render one provenance record as original/augmented panels with synchronized OBBs."""
    source = _draw_yolo_obb(Path(record["source_image"]), Path(record["source_label"]), (0, 255, 0))
    augmented = _draw_yolo_obb(
        Path(record["output_image"]),
        Path(record["output_label"]),
        (255, 220, 0),
    )
    rendered = []
    for title, image in (("Original + OBB", source), ("Augmented + synchronized OBB", augmented)):
        panel = cv2.resize(image, panel_size, interpolation=cv2.INTER_AREA) if panel_size else image
        panel = cv2.copyMakeBorder(panel, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(32, 33, 36))
        cv2.putText(panel, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)
        rendered.append(panel)
    common_height = max(panel.shape[0] for panel in rendered)
    normalized = [
        cv2.resize(panel, (round(panel.shape[1] * common_height / panel.shape[0]), common_height))
        if panel.shape[0] != common_height
        else panel
        for panel in rendered
    ]
    return np.concatenate(normalized, axis=1)


def _draw_yolo_obb(image_path: Path, label_path: Path, color: tuple[int, int, int]) -> np.ndarray:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(image_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            _, polygon = parse_yolo_obb_line(line, width, height)
            cv2.polylines(rgb, [np.rint(polygon).astype(np.int32)], True, color, 2, cv2.LINE_AA)
    return rgb


def _hardlink_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _json_safe(value: Any) -> Any:
    """Convert Albumentations replay payloads into portable JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _compact_replay(value: Any) -> Any:
    """Keep replay parameters useful for audit without embedding per-pixel noise arrays."""
    if isinstance(value, dict):
        return {str(key): _compact_replay(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_compact_replay(item) for item in value]
    if isinstance(value, np.ndarray):
        if value.size <= 64:
            return value.tolist()
        contiguous = np.ascontiguousarray(value)
        return {
            "array_summary": True,
            "shape": list(contiguous.shape),
            "dtype": str(contiguous.dtype),
            "min": float(np.min(contiguous)),
            "max": float(np.max(contiguous)),
            "mean": float(np.mean(contiguous)),
            "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        }
    return _json_safe(value)
