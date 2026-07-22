from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Mapping

import cv2
import numpy as np
from PIL import Image

from .geometry import RotatedBox


DEFAULT_PALETTE = [
    (62, 205, 255),
    (255, 112, 67),
    (102, 187, 106),
    (171, 71, 188),
    (255, 202, 40),
    (38, 198, 218),
]


def draw_rotated_boxes(
    image_rgb: np.ndarray,
    boxes: Iterable[RotatedBox],
    names: Mapping[int, str] | list[str] | None = None,
    color: tuple[int, int, int] | None = None,
    thickness: int = 2,
    show_confidence: bool = True,
    show_angle: bool = True,
) -> np.ndarray:
    canvas = image_rgb.copy()
    for box in boxes:
        selected = color or DEFAULT_PALETTE[box.class_id % len(DEFAULT_PALETTE)]
        polygon = np.rint(box.polygon()).astype(np.int32)
        cv2.polylines(canvas, [polygon], True, selected, thickness, cv2.LINE_AA)
        label = _class_name(names, box.class_id)
        if show_confidence:
            label += f" {box.confidence:.2f}"
        if show_angle:
            label += f" {math.degrees(box.angle):.1f}deg"
        anchor = tuple(polygon[np.argmin(polygon[:, 1])])
        _draw_label(canvas, label, anchor, selected)
    return canvas


def draw_case(
    image_rgb: np.ndarray,
    ground_truth: Iterable[RotatedBox],
    true_positive: Iterable[RotatedBox],
    false_positive: Iterable[RotatedBox],
    false_negative: Iterable[RotatedBox],
) -> np.ndarray:
    canvas = draw_rotated_boxes(image_rgb, ground_truth, color=(60, 220, 80), show_confidence=False)
    canvas = draw_rotated_boxes(canvas, true_positive, color=(60, 160, 255))
    canvas = draw_rotated_boxes(canvas, false_positive, color=(255, 70, 70))
    canvas = draw_rotated_boxes(canvas, false_negative, color=(255, 190, 50), show_confidence=False)
    legend = "GT green | TP blue | FP red | FN yellow"
    _draw_label(canvas, legend, (12, 26), (35, 35, 35))
    return canvas


def save_rgb(path: Path, image_rgb: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image_rgb.astype(np.uint8)).save(path)
    return path


def _class_name(names: Mapping[int, str] | list[str] | None, class_id: int) -> str:
    if names is None:
        return str(class_id)
    if isinstance(names, Mapping):
        return str(names.get(class_id, class_id))
    return str(names[class_id]) if 0 <= class_id < len(names) else str(class_id)


def _draw_label(image: np.ndarray, text: str, anchor: tuple[int, int], color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(image.shape[:2]) / 1400.0)
    (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
    x = max(0, min(int(anchor[0]), image.shape[1] - width - 4))
    y = max(height + 4, min(int(anchor[1]), image.shape[0] - baseline - 2))
    cv2.rectangle(image, (x, y - height - 4), (x + width + 4, y + baseline), color, -1)
    cv2.putText(image, text, (x + 2, y - 2), font, scale, (255, 255, 255), 1, cv2.LINE_AA)

