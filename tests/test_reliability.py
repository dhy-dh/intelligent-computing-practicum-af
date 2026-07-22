from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from obb_lab.reliability import IntegrityError, atomic_write_json, robust_download, sha256_file
from obb_lab.augmentation import _compact_replay, render_augmentation_pair


def test_sha256_and_atomic_json(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"industrial-check")
    assert sha256_file(artifact) == hashlib.sha256(b"industrial-check").hexdigest()

    output = atomic_write_json(tmp_path / "nested" / "result.json", {"ok": True})
    assert output.read_text(encoding="utf-8").strip().startswith("{")
    assert not list(output.parent.glob("*.tmp"))


def test_robust_download_validates_hash(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"verified-content")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "cache" / "model.bin"
    assert robust_download(source.as_uri(), destination, sha256_prefix=expected[:8]) == destination
    assert destination.read_bytes() == source.read_bytes()

    with pytest.raises(RuntimeError) as error:
        robust_download(source.as_uri(), tmp_path / "bad.bin", sha256_prefix="00000000", retries=1)
    assert isinstance(error.value.__cause__, IntegrityError)


def test_compact_replay_summarizes_large_arrays() -> None:
    import numpy as np

    value = _compact_replay({"matrix": np.eye(3), "noise_map": np.zeros((512, 512, 3), np.float32)})
    assert value["matrix"] == np.eye(3).tolist()
    assert value["noise_map"]["array_summary"] is True
    assert value["noise_map"]["shape"] == [512, 512, 3]
    assert len(value["noise_map"]["sha256"]) == 64


def test_render_augmentation_pair_shows_both_synchronized_annotations(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    source_image = tmp_path / "source.png"
    output_image = tmp_path / "augmented.png"
    source_label = tmp_path / "source.txt"
    output_label = tmp_path / "augmented.txt"
    assert cv2.imwrite(str(source_image), np.zeros((60, 80, 3), dtype=np.uint8))
    assert cv2.imwrite(str(output_image), np.full((60, 80, 3), 32, dtype=np.uint8))
    source_label.write_text("0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n", encoding="utf-8")
    output_label.write_text("0 0.20 0.30 0.70 0.20 0.80 0.70 0.30 0.80\n", encoding="utf-8")

    pair = render_augmentation_pair(
        {
            "source_image": str(source_image),
            "source_label": str(source_label),
            "output_image": str(output_image),
            "output_label": str(output_label),
        }
    )

    assert pair.shape == (96, 160, 3)
    assert pair[:, :80, 1].max() == 255  # source OBB is green
    assert pair[:, 80:, 0].max() == 255  # augmented OBB is yellow in RGB
    assert pair[:, 80:, 1].max() >= 220
