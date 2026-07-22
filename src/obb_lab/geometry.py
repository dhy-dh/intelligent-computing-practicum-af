from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass(slots=True)
class RotatedBox:
    """Canonical rotated box with angle in radians and optional prediction metadata."""

    cx: float
    cy: float
    width: float
    height: float
    angle: float
    class_id: int = 0
    confidence: float = 1.0

    def polygon(self) -> np.ndarray:
        """Return four clockwise vertices as float32 pixel coordinates."""
        cos_a, sin_a = math.cos(self.angle), math.sin(self.angle)
        ux = np.array([cos_a, sin_a], dtype=np.float32) * (self.width / 2.0)
        vx = np.array([-sin_a, cos_a], dtype=np.float32) * (self.height / 2.0)
        center = np.array([self.cx, self.cy], dtype=np.float32)
        return np.stack(
            [center - ux - vx, center + ux - vx, center + ux + vx, center - ux + vx]
        ).astype(np.float32)

    @classmethod
    def from_polygon(
        cls,
        polygon: Sequence[Sequence[float]],
        class_id: int = 0,
        confidence: float = 1.0,
    ) -> "RotatedBox":
        points = np.asarray(polygon, dtype=np.float32).reshape(4, 2)
        (cx, cy), (width, height), angle_degrees = cv2.minAreaRect(points)
        angle = math.radians(angle_degrees)
        return cls(float(cx), float(cy), float(width), float(height), angle, class_id, confidence)

    def as_xywhr(self) -> tuple[float, float, float, float, float]:
        return self.cx, self.cy, self.width, self.height, self.angle


def polygon_area(polygon: np.ndarray) -> float:
    return float(abs(cv2.contourArea(np.asarray(polygon, dtype=np.float32))))


def rotated_iou(first: np.ndarray | RotatedBox, second: np.ndarray | RotatedBox) -> float:
    """Exact polygon IoU for convex oriented rectangles."""
    poly_a = first.polygon() if isinstance(first, RotatedBox) else np.asarray(first, np.float32)
    poly_b = second.polygon() if isinstance(second, RotatedBox) else np.asarray(second, np.float32)
    area_a, area_b = polygon_area(poly_a), polygon_area(poly_b)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(poly_a, poly_b)
    union = area_a + area_b - float(intersection)
    if union <= 0.0:
        return 0.0
    value = max(0.0, min(1.0, float(intersection) / union))
    # OpenCV uses float32 polygon arithmetic, so identical non-axis-aligned
    # rectangles can differ from 1 by a few ulps. Canonicalise that numerical
    # noise; this is also helpful when assigning detections at IoU=1.
    return 1.0 if value > 1.0 - 1e-6 else value


def xml_obb_to_polygon(cx: float, cy: float, width: float, height: float, angle: float) -> np.ndarray:
    return RotatedBox(cx, cy, width, height, angle).polygon()


def normalize_polygon(polygon: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    result = np.asarray(polygon, dtype=np.float32).copy()
    result[:, 0] /= float(image_width)
    result[:, 1] /= float(image_height)
    return np.clip(result, 0.0, 1.0)


def denormalize_polygon(polygon: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    result = np.asarray(polygon, dtype=np.float32).copy()
    result[:, 0] *= float(image_width)
    result[:, 1] *= float(image_height)
    return result


def parse_yolo_obb_line(line: str, image_width: int, image_height: int) -> tuple[int, np.ndarray]:
    values = line.strip().split()
    if len(values) != 9:
        raise ValueError(f"YOLO OBB label must contain 9 fields, got {len(values)}: {line!r}")
    class_id = int(float(values[0]))
    normalized = np.asarray([float(value) for value in values[1:]], dtype=np.float32).reshape(4, 2)
    if np.any(normalized < -1e-6) or np.any(normalized > 1.0 + 1e-6):
        raise ValueError(f"Normalized OBB coordinates outside [0, 1]: {line!r}")
    return class_id, denormalize_polygon(normalized, image_width, image_height)


def read_yolo_obb_labels(path: Path, image_width: int, image_height: int) -> list[RotatedBox]:
    if not path.exists():
        return []
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_id, polygon = parse_yolo_obb_line(line, image_width, image_height)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        boxes.append(RotatedBox.from_polygon(polygon, class_id=class_id))
    return boxes


def yolo_obb_line(class_id: int, polygon: np.ndarray, image_width: int, image_height: int) -> str:
    normalized = normalize_polygon(polygon, image_width, image_height).reshape(-1)
    return f"{class_id} " + " ".join(f"{float(value):.8f}" for value in normalized)


def polygon_mask(shape: tuple[int, int], polygons: Iterable[np.ndarray]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    contours = [np.rint(np.asarray(polygon)).astype(np.int32) for polygon in polygons]
    if contours:
        cv2.fillPoly(mask, contours, 1)
    return mask.astype(bool)
