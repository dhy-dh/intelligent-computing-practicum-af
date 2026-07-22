from __future__ import annotations

import math

import numpy as np

from obb_lab.geometry import RotatedBox, parse_yolo_obb_line, rotated_iou, yolo_obb_line


def test_rotated_iou_identity_and_disjoint() -> None:
    box = RotatedBox(50, 40, 30, 10, math.radians(27), 0)
    assert rotated_iou(box, box) == 1.0
    assert rotated_iou(box, RotatedBox(200, 200, 30, 10, 0, 0)) == 0.0


def test_rotated_iou_partial_overlap() -> None:
    first = RotatedBox(50, 50, 40, 20, 0, 0)
    second = RotatedBox(60, 50, 40, 20, 0, 0)
    assert np.isclose(rotated_iou(first, second), 0.6, atol=1e-5)


def test_yolo_obb_roundtrip_polygon() -> None:
    polygon = RotatedBox(80, 60, 42, 18, math.radians(33), 3).polygon()
    encoded = yolo_obb_line(3, polygon, 160, 120)
    class_id, decoded = parse_yolo_obb_line(encoded, 160, 120)
    assert class_id == 3
    assert rotated_iou(polygon, decoded) > 0.9999

