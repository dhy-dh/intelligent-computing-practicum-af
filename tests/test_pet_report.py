from __future__ import annotations

import json
from pathlib import Path

from scripts import update_pet_report


def _write_json(root: Path, relative: str, payload: dict[str, object]) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload), encoding="utf-8")


def test_pet_report_uses_complete_measured_manifests(tmp_path: Path, monkeypatch) -> None:
    _write_json(
        tmp_path,
        "runs/segmentation/oxford_pet_evaluation/metrics.json",
        {
            "images": 1468,
            "foreground_iou": 0.88,
            "background_iou": 0.94,
            "mean_iou": 0.91,
            "dice": 0.93,
            "precision": 0.92,
            "recall": 0.94,
            "pixel_accuracy": 0.95,
            "boundary_f1": 0.78,
        },
    )
    common = {
        "backend": "ONNX Runtime CUDA",
        "mean_elapsed_ms": 4.1,
        "median_elapsed_ms": 4.0,
        "p95_elapsed_ms": 5.0,
    }
    _write_json(
        tmp_path,
        "runs/style/oxford_pet_train_mosaic/style_manifest.json",
        {**common, "count": 5913},
    )
    _write_json(
        tmp_path,
        "runs/style/oxford_pet_val_mosaic/style_manifest.json",
        {**common, "count": 1477},
    )
    _write_json(
        tmp_path,
        "runs/style/oxford_pet_demo/style_manifest.json",
        {"inference_backend": "ONNX Runtime CUDA"},
    )
    generated = tmp_path / "output/report/generated"
    monkeypatch.setattr(update_pet_report, "ROOT", tmp_path)
    monkeypatch.setattr(update_pet_report, "GENERATED", generated)

    assert update_pet_report.main() == 0
    a_text = (generated / "oxford_pet_a_results.tex").read_text(encoding="utf-8")
    b_text = (generated / "oxford_pet_b_results.tex").read_text(encoding="utf-8")
    assert "0.9100" in a_text
    assert "Boundary F1" in a_text
    assert "5913" in b_text and "1477" in b_text and "7390" in b_text
    assert "ONNX Runtime CUDA" in b_text
