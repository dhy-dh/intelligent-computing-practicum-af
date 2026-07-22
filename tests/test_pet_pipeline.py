from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from obb_lab.pet_data import prepare_oxford_pet_dataset
from obb_lab.pet_segmentation import OxfordPetSegmentationDataset, _boundary_counts


def _encoded_image(array: np.ndarray, image_format: str) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format=image_format)
    return buffer.getvalue()


def test_prepare_pet_dataset_and_trimap_mapping(tmp_path: Path) -> None:
    image_archive = tmp_path / "pets.zip"
    annotation_archive = tmp_path / "annotations.tar.gz"
    rgb = np.full((20, 24, 3), 120, dtype=np.uint8)
    trimap = np.full((20, 24), 2, dtype=np.uint8)
    trimap[4:16, 6:18] = 1
    trimap[:2] = 3

    with zipfile.ZipFile(image_archive, "w") as archive:
        archive.writestr("train/Test_Breed/pet_1.jpg", _encoded_image(rgb, "JPEG"))
        archive.writestr("val/Test_Breed/pet_2.jpg", _encoded_image(rgb, "JPEG"))
    with tarfile.open(annotation_archive, "w:gz") as archive:
        for stem in ("pet_1", "pet_2"):
            payload = _encoded_image(trimap, "PNG")
            info = tarfile.TarInfo(f"annotations/trimaps/{stem}.png")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))

    output = tmp_path / "processed"
    summary = prepare_oxford_pet_dataset(image_archive, annotation_archive, output)

    assert summary["images"] == 2
    assert summary["splits"] == {"train": 1, "val": 1}
    assert summary["breeds"] == 1
    assert summary["segmentation"]["splits"] == {"train": 1, "val": 1}
    assert summary["segmentation"]["excluded_images"] == 0
    dataset = OxfordPetSegmentationDataset(output, "val", 32, training=False)
    image_tensor, target = dataset[0]
    assert image_tensor.shape == (3, 32, 32)
    assert set(target.unique().tolist()) == {0, 1, 255}


def test_boundary_counts_is_exact_for_identical_masks() -> None:
    target = np.zeros((32, 32), dtype=np.int64)
    target[8:24, 8:24] = 1
    matched_prediction, predicted, matched_truth, truth = _boundary_counts(target, target)
    assert matched_prediction == predicted
    assert matched_truth == truth
