from __future__ import annotations

import numpy as np
from PIL import Image

from obb_lab.style_transfer import (
    blend_spatial_styles,
    create_style_comparison_grid,
    inject_content_features,
    style_triptych,
)


def test_style_triptych_accepts_pil_and_numpy_inputs() -> None:
    original = Image.fromarray(np.full((20, 30, 3), 20, dtype=np.uint8))
    reference = Image.fromarray(np.full((10, 20, 3), 120, dtype=np.uint8))
    styled = np.full((20, 40, 3), 220, dtype=np.uint8)

    result = style_triptych(original, reference, styled)

    assert result.shape == (20, 110, 3)
    assert result.dtype == np.uint8


def test_spatial_multi_style_uses_mask_regions() -> None:
    primary = np.full((16, 20, 3), (255, 0, 0), dtype=np.uint8)
    secondary = np.full((16, 20, 3), (0, 0, 255), dtype=np.uint8)
    mask = np.zeros((16, 20), dtype=np.uint8)
    mask[:, :10] = 255

    result = blend_spatial_styles(primary, secondary, mask, feather_sigma=0)

    assert np.array_equal(result[:, :10], primary[:, :10])
    assert np.array_equal(result[:, 10:], secondary[:, 10:])


def test_content_feature_levels_preserve_more_structure() -> None:
    original = np.zeros((64, 64, 3), dtype=np.uint8)
    original[:, 32:] = 255
    styled = np.full_like(original, 127)

    disabled = inject_content_features(styled, original, amount=1.0, levels=0)
    injected = inject_content_features(styled, original, amount=1.0, levels=3)

    assert np.array_equal(disabled, styled)
    assert float(injected.std()) > float(disabled.std())


def test_batch_comparison_grid_is_written(tmp_path) -> None:  # type: ignore[no-untyped-def]
    source = tmp_path / "source.png"
    output = tmp_path / "output.png"
    reference = tmp_path / "reference.png"
    Image.fromarray(np.full((20, 30, 3), 10, dtype=np.uint8)).save(source)
    Image.fromarray(np.full((20, 30, 3), 220, dtype=np.uint8)).save(output)
    Image.fromarray(np.full((20, 30, 3), 100, dtype=np.uint8)).save(reference)

    grid = create_style_comparison_grid(
        [{"source": str(source), "output": str(output)}],
        tmp_path / "grid.png",
        reference=reference,
    )

    assert grid.is_file()
    assert Image.open(grid).size == (256 * 3, (192 + 28))
