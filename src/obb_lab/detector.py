from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from .geometry import RotatedBox
from .visualization import draw_rotated_boxes, save_rgb


LOGGER = logging.getLogger(__name__)


class OBBDetector:
    """Thin, stable adapter around Ultralytics Rotated YOLO models."""

    def __init__(self, weights: str | Path = "yolov8n-obb.pt") -> None:
        self.weights = str(weights)
        self.model = YOLO(self.weights, task="obb")

    @property
    def names(self) -> dict[int, str] | list[str]:
        return self.model.names

    def train(
        self,
        data: str | Path,
        epochs: int = 50,
        imgsz: int = 1024,
        batch: int = 4,
        device: str = "0",
        project: str | Path = "runs/obb",
        name: str = "train",
        seed: int = 42,
        workers: int = 0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        result = self.model.train(
            data=str(data),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=str(Path(project).resolve()),
            name=name,
            seed=seed,
            workers=workers,
            task="obb",
            **kwargs,
        )
        return _serializable_metrics(result)

    def validate(
        self,
        data: str | Path,
        split: str = "val",
        imgsz: int = 1024,
        batch: int = 4,
        device: str = "0",
        project: str | Path = "runs/obb",
        name: str = "val",
        **kwargs: Any,
    ) -> dict[str, Any]:
        metrics = self.model.val(
            data=str(data),
            split=split,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=str(Path(project).resolve()),
            name=name,
            task="obb",
            **kwargs,
        )
        payload = _serializable_metrics(metrics)
        output = Path(project) / name / "framework_metrics.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    def predict(
        self,
        source: str | Path | np.ndarray,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 1024,
        device: str | None = None,
        verbose: bool = False,
    ) -> tuple[list[RotatedBox], Any]:
        results = self.model.predict(
            source=source,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            verbose=verbose,
            task="obb",
        )
        if not results:
            return [], None
        result = results[0]
        boxes = result_to_boxes(result)
        return boxes, result

    def predict_and_save(
        self,
        source: str | Path,
        output: Path,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 1024,
        device: str | None = None,
    ) -> dict[str, Any]:
        boxes, result = self.predict(source, conf, iou, imgsz, device)
        if result is None:
            raise RuntimeError("Model returned no result")
        image_rgb = result.orig_img[:, :, ::-1]
        rendered = draw_rotated_boxes(image_rgb, boxes, self.names)
        save_rgb(output, rendered)
        payload = {
            "source": str(Path(source).resolve()),
            "output": str(output.resolve()),
            "representation": "cx, cy, w, h, angle_radians",
            "detections": [
                {
                    "class_id": box.class_id,
                    "class_name": _name(self.names, box.class_id),
                    "confidence": box.confidence,
                    "xywhr": list(box.as_xywhr()),
                    "polygon": box.polygon().tolist(),
                }
                for box in boxes
            ],
        }
        output.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload


def result_to_boxes(result: Any) -> list[RotatedBox]:
    if result.obb is None or len(result.obb) == 0:
        return []
    xywhr = result.obb.xywhr.detach().cpu().numpy()
    confidences = result.obb.conf.detach().cpu().numpy()
    classes = result.obb.cls.detach().cpu().numpy().astype(int)
    return [
        RotatedBox(float(x), float(y), float(w), float(h), float(angle), int(class_id), float(confidence))
        for (x, y, w, h, angle), confidence, class_id in zip(xywhr, confidences, classes)
    ]


def _serializable_metrics(value: Any) -> dict[str, Any]:
    if hasattr(value, "results_dict"):
        return {str(key): _number(item) for key, item in value.results_dict.items()}
    if isinstance(value, dict):
        return {str(key): _number(item) for key, item in value.items()}
    return {"result": str(value)}


def _number(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _name(names: dict[int, str] | list[str], class_id: int) -> str:
    return names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
