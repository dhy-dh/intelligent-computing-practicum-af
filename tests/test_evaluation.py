from __future__ import annotations

from pathlib import Path

from obb_lab.analysis import _case_category
from obb_lab.evaluation import ImageEvaluation, match_image, rotated_map
from obb_lab.geometry import RotatedBox


def test_matching_reports_tp_fp_fn() -> None:
    gt = [RotatedBox(50, 50, 20, 10, 0, 0), RotatedBox(100, 100, 20, 10, 0, 0)]
    predictions = [
        RotatedBox(50, 50, 20, 10, 0, 0, 0.9),
        RotatedBox(180, 180, 20, 10, 0, 0, 0.8),
    ]
    matches, fp, fn = match_image(gt, predictions)
    assert len(matches) == 1
    assert fp == [1]
    assert fn == [1]


def test_perfect_predictions_have_perfect_map() -> None:
    box = RotatedBox(50, 50, 20, 10, 0.25, 0, 0.9)
    result = rotated_map([ImageEvaluation(Path("demo.jpg"), [box], [box])], {0: "object"})
    assert result["mAP50"] == 1.0
    assert result["mAP50_95"] == 1.0


def test_single_image_error_categories_are_explicit() -> None:
    assert _case_category([], [], [], labeled=True) == "background_correct"
    assert _case_category([(0, 0, 1.0)], [], [], labeled=True) == "correct"
    assert _case_category([], [0], [], labeled=True) == "false_positive"
    assert _case_category([], [], [0], labeled=True) == "false_negative"
    assert _case_category([], [0], [0], labeled=True) == "mixed_error"
    assert _case_category([], [0], [], labeled=False) == "unlabeled"
