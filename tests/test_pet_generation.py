import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

import pytest

import obb_lab.pet_generation as pet_generation
from obb_lab.pet_generation import (
    PET_BASE_MODEL_SHA256,
    _child_python_executable,
    _prepare_pet_image,
    build_pet_model_lineage,
    sha256_file,
    species_for_breed,
    verify_pet_base_model,
)


def test_species_mapping_matches_oxford_pet_taxonomy() -> None:
    assert species_for_breed("Abyssinian") == "cat"
    assert species_for_breed("Sphynx") == "cat"
    assert species_for_breed("beagle") == "dog"
    assert species_for_breed("yorkshire_terrier") == "dog"


@pytest.mark.skipif(os.name != "nt", reason="pythonw.exe is Windows-specific")
def test_child_python_switches_from_pythonw_to_console_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console_executable = tmp_path / "python.exe"
    window_executable = tmp_path / "pythonw.exe"
    console_executable.touch()
    window_executable.touch()
    monkeypatch.setattr(pet_generation.sys, "executable", str(window_executable))

    assert Path(_child_python_executable()) == console_executable


def test_prepare_pet_image_uses_foreground_trimap_and_writes_square_png(tmp_path: Path) -> None:
    source = np.zeros((60, 100, 3), dtype=np.uint8)
    source[:, :] = (20, 40, 60)
    source[15:50, 35:75] = (210, 120, 80)
    mask = np.full((60, 100), 2, dtype=np.uint8)
    mask[15:50, 35:75] = 1
    image_path = tmp_path / "pet.jpg"
    mask_path = tmp_path / "pet.png"
    output_path = tmp_path / "prepared" / "pet.png"
    Image.fromarray(source).save(image_path)
    Image.fromarray(mask).save(mask_path)

    result, crop_box, crop_strategy = _prepare_pet_image(image_path, mask_path, output_path, 256, 0.1)

    assert result == output_path
    assert crop_box[0] < 35 and crop_box[1] < 15
    assert crop_box[2] > 75 and crop_box[3] > 50
    assert crop_strategy == "trimap_foreground_bbox"
    with Image.open(result) as prepared:
        assert prepared.size == (256, 256)
        assert prepared.mode == "RGB"


def test_prepare_pet_image_falls_back_when_trimap_has_no_foreground(tmp_path: Path) -> None:
    image_path = tmp_path / "pet.jpg"
    mask_path = tmp_path / "pet.png"
    output_path = tmp_path / "prepared.png"
    Image.new("RGB", (80, 40), (10, 20, 30)).save(image_path)
    Image.new("L", (80, 40), 2).save(mask_path)

    _, crop_box, crop_strategy = _prepare_pet_image(image_path, mask_path, output_path, 256, 0.18)

    assert crop_box == [0, 0, 80, 40]
    assert crop_strategy == "full_image_fallback"


def test_verify_pet_base_model_rejects_incomplete_weight(tmp_path: Path) -> None:
    weight = tmp_path / "afhqcat.pkl"
    weight.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_pet_base_model(weight, "cat")
    result = verify_pet_base_model(weight, "cat", actual_hash=PET_BASE_MODEL_SHA256["cat"])
    assert result["verified"] is True


def test_build_pet_model_lineage_links_online_base_and_local_dataset(tmp_path: Path) -> None:
    checkpoint = tmp_path / "network-snapshot-000001.pkl"
    checkpoint.write_bytes(b"fine-tuned")
    checkpoint_hash = sha256_file(checkpoint)
    provenance = {
        "operation": "transfer_learning",
        "base_model": "afhqcat.pkl",
        "base_model_origin": "https://example.test/afhqcat.pkl",
        "base_model_sha256": "base-hash",
        "dataset_zip": "oxford_cat_512.zip",
        "dataset_zip_sha256": "dataset-hash",
        "fine_tuned_checkpoint_sha256": checkpoint_hash,
        "configuration": {"total_kimg": 1},
        "stylegan_repository": {"commit": "abc123"},
        "completed_at": "2026-01-01T00:00:00+00:00",
    }
    (tmp_path / "fine_tune_provenance.json").write_text(
        json.dumps(provenance), encoding="utf-8"
    )

    lineage = build_pet_model_lineage(checkpoint, species="cat", checkpoint_hash=checkpoint_hash)

    assert lineage["operation"] == "transfer_learning"
    assert lineage["online_base_model_origin"] == "https://example.test/afhqcat.pkl"
    assert lineage["local_training_dataset_sha256"] == "dataset-hash"
    assert lineage["configuration"]["total_kimg"] == 1
    assert lineage["fine_tune_provenance_sha256"]
