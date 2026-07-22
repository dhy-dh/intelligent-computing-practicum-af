from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from obb_lab.segmentation import (
    ForegroundSegmenter,
    SegmentationResult,
    alpha_composite,
    evaluate_mask_obb_proxy,
    feather_mask,
    segmentation_comparison,
)


def test_alpha_composite_extremes() -> None:
    foreground = np.full((8, 8, 3), 240, np.uint8)
    background = np.full((8, 8, 3), 10, np.uint8)
    assert np.array_equal(alpha_composite(foreground, background, np.ones((8, 8))), foreground)
    assert np.array_equal(alpha_composite(foreground, background, np.zeros((8, 8))), background)


def test_feather_mask_is_soft_and_bounded() -> None:
    mask = np.zeros((32, 32), np.uint8)
    mask[8:24, 8:24] = 255
    result = feather_mask(mask, radius=7, morphology=0)
    assert result.min() >= 0.0
    assert result.max() <= 1.0
    assert np.any((result > 0.0) & (result < 1.0))


def test_comparison_and_manifest_expose_actual_background(tmp_path: Path) -> None:
    original = np.full((12, 16, 3), (200, 20, 20), np.uint8)
    background = np.full((12, 16, 3), (20, 80, 180), np.uint8)
    alpha = np.zeros((12, 16), np.float32)
    alpha[:, 4:12] = 1.0
    foreground = np.dstack([original, np.rint(alpha * 255).astype(np.uint8)])
    composite = alpha_composite(original, background, alpha)
    result = SegmentationResult(
        original_rgb=original,
        foreground_probability=alpha,
        alpha=alpha,
        foreground_rgba=foreground,
        background_rgb=background,
        composite_rgb=composite,
        elapsed_ms=1.0,
        gpu_memory_mb=0.0,
    )

    comparison = segmentation_comparison(result)
    manifest = ForegroundSegmenter.save_result(object.__new__(ForegroundSegmenter), result, tmp_path)

    assert comparison.shape == (50, 80, 3)
    assert Path(manifest["files"]["background"]).is_file()
    saved_background = np.asarray(Image.open(manifest["files"]["background"]).convert("RGB"))
    assert np.array_equal(saved_background, background)


def test_evaluate_mask_obb_proxy_reports_exact_overlap(tmp_path) -> None:
    mask = np.zeros((20, 20), np.uint8)
    polygon = np.asarray([[4, 4], [16, 4], [16, 16], [4, 16]], np.int32)
    cv2.fillPoly(mask, [polygon], 255)
    mask_path = tmp_path / "mask.png"
    label_path = tmp_path / "label.txt"
    output_path = tmp_path / "quality.json"
    Image.fromarray(mask).save(mask_path)
    label_path.write_text("0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n", encoding="utf-8")

    metrics = evaluate_mask_obb_proxy(mask_path, label_path, output_path)

    assert metrics["objects"] == 1
    assert metrics["mask_precision_inside_obb"] == 1.0
    assert metrics["obb_area_coverage"] == 1.0
    assert metrics["mask_obb_iou"] == 1.0
    assert output_path.exists()
