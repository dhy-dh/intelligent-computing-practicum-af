from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from obb_lab.generation import (
    ConditionalDiscriminator,
    ConditionalGenerator,
    Discriminator,
    Generator,
    _batch_diversity,
    _generated_image_files,
    diff_augment,
    prepare_ship_crop_dataset,
    record_human_score,
)


def test_gan_tensor_shapes_and_augment_gradients() -> None:
    generator = Generator(latent_dim=16, base_channels=8)
    discriminator = Discriminator(base_channels=8)
    noise = torch.randn(2, 16, 1, 1, requires_grad=True)
    images = generator(noise)
    assert images.shape == (2, 3, 64, 64)
    scores = discriminator(diff_augment(images))
    assert scores.shape == (2,)
    scores.mean().backward()
    assert noise.grad is not None


def test_128_gan_tensor_shapes() -> None:
    generator = Generator(latent_dim=16, base_channels=8, image_size=128)
    discriminator = Discriminator(base_channels=8, image_size=128)
    noise = torch.randn(2, 16, 1, 1)
    images = generator(noise)
    assert images.shape == (2, 3, 128, 128)
    assert discriminator(images).shape == (2,)


def test_batch_diversity_detects_constant_collapse() -> None:
    collapsed = torch.full((8, 3, 64, 64), 0.5)
    assert _batch_diversity(collapsed)["mode_collapse_gate_passed"] is False
    varied = torch.rand(8, 3, 64, 64)
    assert _batch_diversity(varied)["mode_collapse_gate_passed"] is True


def test_conditional_gan_uses_condition_labels() -> None:
    generator = ConditionalGenerator(
        latent_dim=16,
        base_channels=8,
        condition_classes=3,
        condition_embedding_dim=4,
    )
    discriminator = ConditionalDiscriminator(base_channels=8, condition_classes=3)
    noise = torch.randn(3, 16, 1, 1, requires_grad=True)
    conditions = torch.tensor([0, 1, 2])

    images = generator(noise, conditions)
    scores = discriminator(images, conditions)

    assert images.shape == (3, 3, 64, 64)
    assert scores.shape == (3,)
    scores.mean().backward()
    assert noise.grad is not None


def test_prepare_ship_crop_dataset_centres_obb_and_writes_provenance(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    output = tmp_path / "crops"
    images.mkdir()
    labels.mkdir()
    array = np.zeros((80, 100, 3), dtype=np.uint8)
    array[30:50, 35:65] = 240
    Image.fromarray(array).save(images / "sample.png")
    labels.joinpath("sample.txt").write_text(
        "0 0.35 0.375 0.65 0.375 0.65 0.625 0.35 0.625\n",
        encoding="utf-8",
    )

    summary = prepare_ship_crop_dataset(images, labels, output, output_size=128, context=0.25)

    assert summary["images"] == 1
    assert (output / "sample_obj000.png").is_file()
    assert Image.open(output / "sample_obj000.png").size == (128, 128)
    assert (output / "crop_provenance.jsonl").is_file()
    assert (output / "crop_preview.png").is_file()


def test_generated_image_listing_and_score_organization_are_auditable(tmp_path: Path) -> None:
    generated = tmp_path / "generated"
    generated.mkdir()
    sample = generated / "generated_00000.png"
    Image.fromarray(np.full((16, 16, 3), 127, dtype=np.uint8)).save(sample)
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(generated / "generated_grid.png")

    assert _generated_image_files(generated) == [sample]
    review_root = generated / "reviewed_by_score"
    first = record_human_score(
        review_root,
        sample,
        1,
        "结构异常",
        provenance={"seed": 42, "checkpoint_sha256": "abc"},
        quality={"single_image_metrics": {"nearest_real_SSIM": 0.12}},
    )
    rejected_copy = Path(str(first["organized_copy"]))
    assert rejected_copy.is_file()
    assert rejected_copy.with_suffix(".png.json").is_file()

    second = record_human_score(review_root, sample, 5, "人工复核通过")
    accepted_copy = Path(str(second["organized_copy"]))
    assert accepted_copy.is_file()
    assert not rejected_copy.exists()
    manifest = [
        json.loads(line)
        for line in (review_root / "review_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(manifest) == 1
    assert manifest[0]["score"] == 5
    assert manifest[0]["decision"] == "accepted"
    assert (review_root / "human_scores.csv").is_file()
