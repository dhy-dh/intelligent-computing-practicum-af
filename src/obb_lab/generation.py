from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3
from torchvision.utils import make_grid, save_image
import yaml

from .reliability import atomic_write_json, ensure_torchvision_weight, sha256_file


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(slots=True)
class GANConfig:
    image_size: int = 64
    latent_dim: int = 128
    base_channels: int = 64
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 2e-4
    beta1: float = 0.0
    beta2: float = 0.99
    r1_gamma: float = 2.0
    r1_interval: int = 16
    ema_decay: float = 0.999
    ema_warmup: bool = True
    condition_classes: int = 3
    condition_embedding_dim: int = 16
    seed: int = 42


class ImageFolderDataset(Dataset):
    def __init__(self, root: Path, image_size: int = 64, with_conditions: bool = False) -> None:
        self.root = Path(root)
        self.files = _image_files(self.root)
        if not self.files:
            raise ValueError(f"No images found under {root}")
        self.with_conditions = with_conditions
        self.condition_names = ["dark", "mid-tone", "bright"]
        self.conditions = [0] * len(self.files)
        if with_conditions:
            luminance = []
            for path in self.files:
                with Image.open(path) as image:
                    gray = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32)
                luminance.append(float(gray.mean()))
            lower, upper = np.quantile(luminance, [1 / 3, 2 / 3])
            self.conditions = [int(value > lower) + int(value > upper) for value in luminance]
            self.condition_thresholds = [float(lower), float(upper)]
        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.files[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        if self.with_conditions:
            return tensor, torch.tensor(self.conditions[index], dtype=torch.long)
        return tensor


def prepare_ship_crop_dataset(
    image_dir: Path,
    label_dir: Path,
    output_dir: Path,
    *,
    output_size: int = 256,
    context: float = 0.35,
    max_per_image: int = 0,
) -> dict[str, object]:
    """Build a reproducible ship-centred GAN dataset from YOLO OBB labels.

    The GAN still synthesizes images directly from noise.  This preprocessing
    only prevents the real training distribution from being dominated by
    arbitrary centre crops in which the labelled ship is partly or completely
    outside the crop.
    """
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    if output_size < 64:
        raise ValueError("output_size must be at least 64")
    if context < 0:
        raise ValueError("context must be non-negative")
    if max_per_image < 0:
        raise ValueError("max_per_image must be non-negative")

    output_dir.mkdir(parents=True, exist_ok=True)
    image_by_stem = {
        path.stem: path
        for path in sorted(image_dir.rglob("*.*"))
        if path.suffix.lower() in IMAGE_SUFFIXES
    }
    records: list[dict[str, object]] = []
    generated_paths: list[Path] = []

    for label_path in sorted(label_dir.rglob("*.txt")):
        image_path = image_by_stem.get(label_path.stem)
        if image_path is None:
            continue
        objects: list[tuple[int, int, np.ndarray, float]] = []
        for object_index, line in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
            fields = line.split()
            if len(fields) != 9:
                continue
            try:
                class_id = int(float(fields[0]))
                polygon = np.asarray([float(value) for value in fields[1:]], dtype=np.float64).reshape(4, 2)
            except ValueError:
                continue
            area = 0.5 * abs(
                float(
                    np.dot(polygon[:, 0], np.roll(polygon[:, 1], 1))
                    - np.dot(polygon[:, 1], np.roll(polygon[:, 0], 1))
                )
            )
            if area > 0:
                objects.append((object_index, class_id, polygon, area))
        objects.sort(key=lambda item: item[3], reverse=True)
        if max_per_image:
            objects = objects[:max_per_image]

        with Image.open(image_path) as source_image:
            source = source_image.convert("RGB")
            width, height = source.size
            for object_index, class_id, normalized_polygon, _ in objects:
                polygon = normalized_polygon * np.asarray([width, height], dtype=np.float64)
                x_min, y_min = polygon.min(axis=0)
                x_max, y_max = polygon.max(axis=0)
                center_x = float((x_min + x_max) / 2)
                center_y = float((y_min + y_max) / 2)
                side = max(float(x_max - x_min), float(y_max - y_min)) * (1.0 + 2.0 * context)
                side = min(max(side, 32.0), float(width), float(height))
                left = min(max(center_x - side / 2, 0.0), width - side)
                top = min(max(center_y - side / 2, 0.0), height - side)
                crop_box = (
                    int(round(left)),
                    int(round(top)),
                    int(round(left + side)),
                    int(round(top + side)),
                )
                crop = source.crop(crop_box).resize(
                    (output_size, output_size), Image.Resampling.LANCZOS
                )
                output_path = output_dir / f"{image_path.stem}_obj{object_index:03d}.png"
                crop.save(output_path, format="PNG", optimize=True)
                generated_paths.append(output_path)
                records.append(
                    {
                        "source_image": str(image_path.resolve()),
                        "source_label": str(label_path.resolve()),
                        "source_image_sha256": sha256_file(image_path),
                        "source_label_sha256": sha256_file(label_path),
                        "class_id": class_id,
                        "object_index": object_index,
                        "normalized_polygon": normalized_polygon.tolist(),
                        "crop_box_xyxy": list(crop_box),
                        "context_ratio": context,
                        "output_size": output_size,
                        "output_image": str(output_path.resolve()),
                        "output_sha256": sha256_file(output_path),
                    }
                )

    if not generated_paths:
        raise ValueError(f"No valid image/OBB pairs found in {image_dir} and {label_dir}")
    manifest_path = output_dir / "crop_provenance.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    preview_tensors = []
    for path in generated_paths[:64]:
        with Image.open(path) as preview_image:
            preview_tensors.append(transforms.ToTensor()(preview_image.convert("RGB")))
    save_image(make_grid(torch.stack(preview_tensors), nrow=8), output_dir / "crop_preview.png")
    summary: dict[str, object] = {
        "images": len(generated_paths),
        "source_images": len({record["source_image"] for record in records}),
        "output_size": output_size,
        "context_ratio": context,
        "max_per_image": max_per_image,
        "manifest": str(manifest_path.resolve()),
        "preview": str((output_dir / "crop_preview.png").resolve()),
    }
    atomic_write_json(output_dir / "crop_summary.json", summary)
    return summary


class Generator(nn.Module):
    def __init__(self, latent_dim: int = 128, base_channels: int = 64, image_size: int = 64) -> None:
        super().__init__()
        if image_size not in (64, 128):
            raise ValueError("Generator image_size must be 64 or 128")
        channels = base_channels
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(latent_dim, channels * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(channels * 8),
            nn.ReLU(True),
        ]
        spatial_size = 4
        multiplier = 8
        while spatial_size < image_size // 2:
            next_multiplier = max(multiplier // 2, 1)
            layers.extend(
                [
                    nn.ConvTranspose2d(
                        channels * multiplier,
                        channels * next_multiplier,
                        4,
                        2,
                        1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(channels * next_multiplier),
                    nn.ReLU(True),
                ]
            )
            spatial_size *= 2
            multiplier = next_multiplier
        layers.extend(
            [
                nn.ConvTranspose2d(channels * multiplier, 3, 4, 2, 1, bias=False),
                nn.Tanh(),
            ]
        )
        self.network = nn.Sequential(*layers)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.network(latent)


class Discriminator(nn.Module):
    def __init__(self, base_channels: int = 64, image_size: int = 64) -> None:
        super().__init__()
        if image_size not in (64, 128):
            raise ValueError("Discriminator image_size must be 64 or 128")
        spectral = nn.utils.spectral_norm
        channels = base_channels
        layers: list[nn.Module] = [
            spectral(nn.Conv2d(3, channels, 4, 2, 1)),
            nn.LeakyReLU(0.2, True),
        ]
        spatial_size = image_size // 2
        multiplier = 1
        while spatial_size > 4:
            next_multiplier = min(multiplier * 2, 8)
            layers.extend(
                [
                    spectral(nn.Conv2d(channels * multiplier, channels * next_multiplier, 4, 2, 1)),
                    nn.LeakyReLU(0.2, True),
                ]
            )
            spatial_size //= 2
            multiplier = next_multiplier
        layers.append(spectral(nn.Conv2d(channels * multiplier, 1, 4, 1, 0)))
        self.network = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.network(image).flatten()


class ConditionalGenerator(nn.Module):
    def __init__(
        self,
        latent_dim: int = 128,
        base_channels: int = 64,
        condition_classes: int = 3,
        condition_embedding_dim: int = 16,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(condition_classes, condition_embedding_dim)
        self.generator = Generator(latent_dim + condition_embedding_dim, base_channels, image_size)

    def forward(self, latent: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(condition).unsqueeze(-1).unsqueeze(-1)
        return self.generator(torch.cat([latent, embedded], dim=1))


class ConditionalDiscriminator(nn.Module):
    def __init__(
        self,
        base_channels: int = 64,
        condition_classes: int = 3,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        spectral = nn.utils.spectral_norm
        channels = base_channels
        self.condition_classes = condition_classes
        layers: list[nn.Module] = [
            spectral(nn.Conv2d(3 + condition_classes, channels, 4, 2, 1)),
            nn.LeakyReLU(0.2, True),
        ]
        spatial_size = image_size // 2
        multiplier = 1
        while spatial_size > 4:
            next_multiplier = min(multiplier * 2, 8)
            layers.extend(
                [
                    spectral(nn.Conv2d(channels * multiplier, channels * next_multiplier, 4, 2, 1)),
                    nn.LeakyReLU(0.2, True),
                ]
            )
            spatial_size //= 2
            multiplier = next_multiplier
        layers.append(spectral(nn.Conv2d(channels * multiplier, 1, 4, 1, 0)))
        self.network = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        one_hot = F.one_hot(condition, self.condition_classes).to(image.dtype)
        maps = one_hot[:, :, None, None].expand(-1, -1, image.shape[2], image.shape[3])
        return self.network(torch.cat([image, maps], dim=1)).flatten()


def diff_augment(images: torch.Tensor) -> torch.Tensor:
    """Differentiable color and translation augmentation for small-data GAN stability."""
    batch = images.shape[0]
    brightness = (torch.rand(batch, 1, 1, 1, device=images.device) - 0.5) * 0.2
    images = images + brightness
    mean_channel = images.mean(dim=1, keepdim=True)
    saturation = torch.rand(batch, 1, 1, 1, device=images.device) * 0.8 + 0.6
    images = (images - mean_channel) * saturation + mean_channel
    mean_all = images.mean(dim=(1, 2, 3), keepdim=True)
    contrast = torch.rand(batch, 1, 1, 1, device=images.device) * 0.8 + 0.6
    images = (images - mean_all) * contrast + mean_all
    shift_x = torch.randint(-2, 3, (batch,), device=images.device)
    shift_y = torch.randint(-2, 3, (batch,), device=images.device)
    translated = torch.stack(
        [torch.roll(image, (int(dy), int(dx)), dims=(1, 2)) for image, dx, dy in zip(images, shift_x, shift_y)]
    )
    return translated.clamp(-1.0, 1.0)


def train_gan(
    image_dir: Path,
    output_dir: Path,
    config: GANConfig | None = None,
    device: str | None = None,
    resume: Path | None = None,
) -> Path:
    config = config or GANConfig()
    _seed_everything(config.seed)
    selected_device = _torch_device(device)
    # Always deserialize a training checkpoint on CPU first.  Mapping the whole
    # payload to CUDA also moves the saved CPU RNG ByteTensor to CUDA, which
    # makes ``torch.set_rng_state`` fail during a real resume.  Model and
    # optimizer state are moved to the selected device by PyTorch when their
    # state dictionaries are restored below.
    resume_payload = torch.load(resume, map_location="cpu", weights_only=False) if resume is not None else None
    conditional = resume_payload is None or resume_payload.get("model_family") == "ConditionalStableDCGAN"
    dataset = ImageFolderDataset(image_dir, config.image_size, with_conditions=conditional)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, drop_last=len(dataset) >= config.batch_size)
    if conditional:
        generator: nn.Module = ConditionalGenerator(
            config.latent_dim,
            config.base_channels,
            config.condition_classes,
            config.condition_embedding_dim,
            config.image_size,
        ).to(selected_device)
        discriminator: nn.Module = ConditionalDiscriminator(
            config.base_channels, config.condition_classes, config.image_size
        ).to(selected_device)
    else:
        generator = Generator(config.latent_dim, config.base_channels, config.image_size).to(selected_device)
        discriminator = Discriminator(config.base_channels, config.image_size).to(selected_device)
    ema_generator = deepcopy(generator).eval().requires_grad_(False)
    generator.apply(_init_weights)
    discriminator.apply(_init_weights)
    ema_generator.load_state_dict(generator.state_dict())
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=config.learning_rate, betas=(config.beta1, config.beta2))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=config.learning_rate, betas=(config.beta1, config.beta2))
    fixed_noise = torch.randn(64, config.latent_dim, 1, 1, device=selected_device)
    fixed_conditions = torch.arange(64, device=selected_device) % config.condition_classes
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_metrics.csv"
    global_step = 0
    start_epoch = 1
    if resume_payload is not None:
        payload = resume_payload
        saved_config = GANConfig(**payload["config"])
        requested_architecture = (
            config.image_size,
            config.latent_dim,
            config.base_channels,
            config.condition_classes if conditional else 0,
        )
        saved_architecture = (
            saved_config.image_size,
            saved_config.latent_dim,
            saved_config.base_channels,
            saved_config.condition_classes if conditional else 0,
        )
        if requested_architecture != saved_architecture:
            raise ValueError(
                f"Resume architecture mismatch: requested={requested_architecture}, saved={saved_architecture}"
            )
        generator.load_state_dict(payload["generator"])
        discriminator.load_state_dict(payload["discriminator"])
        ema_generator.load_state_dict(payload["ema_generator"])
        if "optimizer_g" in payload:
            optimizer_g.load_state_dict(payload["optimizer_g"])
        if "optimizer_d" in payload:
            optimizer_d.load_state_dict(payload["optimizer_d"])
        global_step = int(payload.get("step", 0))
        start_epoch = int(payload.get("epoch", 0)) + 1
        _restore_rng_state(payload.get("rng_state"))
    mode = "a" if start_epoch > 1 and log_path.exists() else "w"
    with log_path.open(mode, newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=["epoch", "step", "d_loss", "g_loss", "r1", "elapsed_s"])
        if mode == "w":
            writer.writeheader()
        started = time.perf_counter()
        for epoch in range(start_epoch, config.epochs + 1):
            for batch in loader:
                if conditional:
                    real, condition = batch
                    condition = condition.to(selected_device)
                else:
                    real = batch
                    condition = None
                real = real.to(selected_device)
                batch_size = real.shape[0]
                global_step += 1
                noise = torch.randn(batch_size, config.latent_dim, 1, 1, device=selected_device)
                fake = _generator_forward(generator, noise, condition)

                optimizer_d.zero_grad(set_to_none=True)
                real_aug = diff_augment(real)
                fake_aug = diff_augment(fake.detach())
                real_score = _discriminator_forward(discriminator, real_aug, condition)
                fake_score = _discriminator_forward(discriminator, fake_aug, condition)
                d_loss = F.relu(1.0 - real_score).mean() + F.relu(1.0 + fake_score).mean()
                r1_value = torch.tensor(0.0, device=selected_device)
                if global_step % config.r1_interval == 0:
                    real_r1 = real.detach().requires_grad_(True)
                    score_r1 = _discriminator_forward(discriminator, diff_augment(real_r1), condition).sum()
                    gradient = torch.autograd.grad(score_r1, real_r1, create_graph=True)[0]
                    r1_value = gradient.square().flatten(1).sum(1).mean()
                    d_loss = d_loss + config.r1_gamma * 0.5 * config.r1_interval * r1_value
                d_loss.backward()
                optimizer_d.step()

                optimizer_g.zero_grad(set_to_none=True)
                noise = torch.randn(batch_size, config.latent_dim, 1, 1, device=selected_device)
                generated = _generator_forward(generator, noise, condition)
                g_loss = -_discriminator_forward(discriminator, diff_augment(generated), condition).mean()
                g_loss.backward()
                optimizer_g.step()
                _update_ema(ema_generator, generator, config.ema_decay, global_step, config.ema_warmup)

                writer.writerow(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        "d_loss": float(d_loss.detach()),
                        "g_loss": float(g_loss.detach()),
                        "r1": float(r1_value.detach()),
                        "elapsed_s": time.perf_counter() - started,
                    }
                )
            with torch.inference_mode():
                sample = (
                    _generator_forward(
                        ema_generator,
                        fixed_noise,
                        fixed_conditions if conditional else None,
                    ).cpu()
                    + 1.0
                ) / 2.0
            save_image(make_grid(sample, nrow=8), output_dir / f"samples_epoch_{epoch:04d}.png")
            _save_checkpoint(
                output_dir / "last.pt",
                generator,
                discriminator,
                ema_generator,
                optimizer_g,
                optimizer_d,
                config,
                epoch,
                global_step,
                image_dir,
                conditional,
                dataset.condition_names if conditional else None,
                getattr(dataset, "condition_thresholds", None),
            )
            if epoch == 1 or epoch % 10 == 0 or epoch == config.epochs:
                _save_checkpoint(
                    output_dir / f"epoch_{epoch:04d}.pt",
                    generator,
                    discriminator,
                    ema_generator,
                    optimizer_g,
                    optimizer_d,
                    config,
                    epoch,
                    global_step,
                    image_dir,
                    conditional,
                    dataset.condition_names if conditional else None,
                    getattr(dataset, "condition_thresholds", None),
                )
    return output_dir / "last.pt"


def generate_images(
    checkpoint: Path,
    output_dir: Path,
    count: int = 64,
    seed: int = 42,
    device: str | None = None,
) -> Path:
    selected_device = _torch_device(device)
    payload = torch.load(checkpoint, map_location=selected_device, weights_only=False)
    config = GANConfig(**payload["config"])
    conditional = payload.get("model_family") == "ConditionalStableDCGAN"
    if conditional:
        generator: nn.Module = ConditionalGenerator(
            config.latent_dim,
            config.base_channels,
            config.condition_classes,
            config.condition_embedding_dim,
            config.image_size,
        ).to(selected_device)
    else:
        generator = Generator(config.latent_dim, config.base_channels, config.image_size).to(selected_device)
    generator.load_state_dict(payload["ema_generator"])
    generator.eval()
    torch_generator = torch.Generator(device=selected_device).manual_seed(seed)
    noise = torch.randn(count, config.latent_dim, 1, 1, generator=torch_generator, device=selected_device)
    conditions = torch.arange(count, device=selected_device) % config.condition_classes if conditional else None
    started = time.perf_counter()
    with torch.inference_mode():
        images = (_generator_forward(generator, noise, conditions).cpu() + 1.0) / 2.0
    elapsed = time.perf_counter() - started
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    records = []
    diversity = _batch_diversity(images)
    for index, tensor in enumerate(images):
        path = output_dir / f"generated_{index:05d}.png"
        save_image(tensor, path)
        condition_payload = (
            {
                "type": "scene_luminance_quantile",
                "class_id": int(conditions[index].item()),
                "class_name": payload.get("condition_names", ["dark", "mid-tone", "bright"])[
                    int(conditions[index].item())
                ],
                "thresholds": payload.get("condition_thresholds"),
            }
            if conditional
            else "unconditional legacy StableDCGAN"
        )
        architecture = (
            "ConditionalStableDCGAN with spectral norm, DiffAugment, R1 and EMA"
            if conditional
            else "legacy StableDCGAN with spectral norm, DiffAugment, R1 and EMA"
        )
        latent = np.ascontiguousarray(noise[index].detach().cpu().numpy())
        records.append(
            {
                "schema_version": 2,
                "output": str(path.resolve()),
                "output_sha256": sha256_file(path),
                "source_training_dataset": payload.get("training_dataset"),
                "generation_condition": condition_payload,
                "model": architecture,
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": checkpoint_hash,
                "seed": seed,
                "sample_index": index,
                "latent_dim": config.latent_dim,
                "latent_sha256": hashlib.sha256(latent.tobytes()).hexdigest(),
                "generation_parameters": {
                    "batch_seed": seed,
                    "sample_index": index,
                    "latent_shape": list(latent.shape),
                    "latent_distribution": "torch.randn standard normal",
                    "condition": condition_payload,
                    "image_size": config.image_size,
                },
                "model_information": {
                    "architecture": architecture,
                    "checkpoint": str(checkpoint.resolve()),
                    "checkpoint_sha256": checkpoint_hash,
                    "checkpoint_epoch": payload.get("epoch"),
                    "checkpoint_step": payload.get("step"),
                    "training_dataset": payload.get("training_dataset"),
                    "config": payload["config"],
                },
                "runtime": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "torch": torch.__version__,
                    "device": str(selected_device),
                    "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(),
                    "gpu": torch.cuda.get_device_name(selected_device) if selected_device.type == "cuda" else None,
                },
                "postprocess": "generator tanh mapped to RGB [0,255]; PNG encoding",
                "postprocess_chain": [
                    "EMA generator forward pass",
                    "tanh output mapped from [-1,1] to [0,1]",
                    "clamped RGB tensor converted to 8-bit PNG",
                ],
                "elapsed_ms_per_image": elapsed * 1000.0 / count,
                "batch_quality": diversity,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    metadata = output_dir / "generation_metadata.jsonl"
    metadata.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8")
    save_image(make_grid(images, nrow=max(1, round(math.sqrt(count)))), output_dir / "generated_grid.png")
    return metadata


def generate_style_augmented_dataset(
    yaml_path: Path,
    model_path: Path,
    output_root: Path,
    copies_per_image: int = 1,
    min_strength: float = 0.35,
    max_strength: float = 0.70,
    max_images: int = 0,
    seed: int = 42,
) -> Path:
    """High-fidelity generative expansion that preserves OBB geometry and labels."""
    from .datasets import IMAGE_SUFFIXES, validate_dataset_yaml, write_dataset_yaml, write_manifest
    from .style_transfer import FastStyleTransfer

    if copies_per_image < 1:
        raise ValueError("copies_per_image must be at least 1")
    if not 0.0 <= min_strength <= max_strength <= 1.0:
        raise ValueError("style strengths must satisfy 0 <= min <= max <= 1")
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    source_root = Path(payload["path"])
    if not source_root.is_absolute():
        source_root = (yaml_path.parent / source_root).resolve()
    names_value = payload["names"]
    names = list(names_value.values()) if isinstance(names_value, dict) else list(names_value)
    engine = FastStyleTransfer(model_path)
    rng = np.random.default_rng(seed)
    output_root.mkdir(parents=True, exist_ok=True)
    metadata = output_root / "generation_metadata.jsonl"
    temporary = metadata.with_suffix(metadata.suffix + f".{os.getpid()}.tmp")
    model_digest = sha256_file(model_path)
    preview_tensors: list[torch.Tensor] = []

    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for split in ("train", "val", "test"):
            if split not in payload:
                continue
            source_images = source_root / payload[split]
            source_labels = source_root / str(payload[split]).replace("images", "labels", 1)
            destination_images = output_root / "images" / split
            destination_labels = output_root / "labels" / split
            destination_images.mkdir(parents=True, exist_ok=True)
            destination_labels.mkdir(parents=True, exist_ok=True)
            sources = sorted(path for path in source_images.glob("*.*") if path.suffix.lower() in IMAGE_SUFFIXES)
            for image_path in sources:
                label_path = source_labels / f"{image_path.stem}.txt"
                _link_or_copy(image_path, destination_images / image_path.name)
                if label_path.exists():
                    _link_or_copy(label_path, destination_labels / label_path.name)
            if split != "train":
                continue
            selected = sources[:max_images] if max_images > 0 else sources
            for image_path in selected:
                label_path = source_labels / f"{image_path.stem}.txt"
                for copy_index in range(copies_per_image):
                    strength = float(rng.uniform(min_strength, max_strength))
                    result = engine.transfer(image_path, strength=strength, content_preserve=0.30)
                    stem = f"{image_path.stem}_style{copy_index + 1:02d}"
                    output_image = destination_images / f"{stem}.png"
                    output_label = destination_labels / f"{stem}.txt"
                    Image.fromarray(result.styled_rgb).save(output_image, format="PNG", optimize=True)
                    if label_path.exists():
                        shutil.copy2(label_path, output_label)
                    else:
                        output_label.write_text("", encoding="utf-8")
                    record = {
                        "schema_version": 1,
                        "method": "feed-forward neural style transfer with geometry-preserving label reuse",
                        "source_image": str(image_path.resolve()),
                        "source_image_sha256": sha256_file(image_path),
                        "source_label": str(label_path.resolve()),
                        "output_image": str(output_image.resolve()),
                        "output_image_sha256": sha256_file(output_image),
                        "output_label": str(output_label.resolve()),
                        "output_label_sha256": sha256_file(output_label),
                        "style_model": str(model_path.resolve()),
                        "style_model_sha256": model_digest,
                        "style_strength": strength,
                        "content_preserve": 0.30,
                        "content_levels": 2,
                        "generation_condition": {
                            "source_content_image": str(image_path.resolve()),
                            "style_strength": strength,
                            "style_model": engine.model_name,
                        },
                        "geometry_transform": "identity; OBB labels copied exactly",
                        "seed": seed,
                        "sample_index": copy_index,
                        "elapsed_ms": result.elapsed_ms,
                        "runtime": {
                            "python": platform.python_version(),
                            "platform": platform.platform(),
                            "inference_backend": result.inference_backend,
                            "gpu_memory_mb": result.gpu_memory_mb,
                            "gpu_memory_scope": result.gpu_memory_scope,
                        },
                        "postprocess": "multi-scale content feature injection; PNG encoding; exact OBB label copy",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    if len(preview_tensors) < 32:
                        preview = Image.fromarray(result.styled_rgb).resize((128, 128))
                        preview_tensors.append(transforms.ToTensor()(preview))
    os.replace(temporary, metadata)
    if preview_tensors:
        save_image(make_grid(torch.stack(preview_tensors), nrow=8), output_root / "generated_preview.png")
    output_yaml = write_dataset_yaml(output_root / "data.yaml", output_root, names)
    validate_dataset_yaml(output_yaml)
    write_manifest(output_root, output_yaml)
    return output_yaml


def evaluate_generation_quality(
    real_dir: Path,
    generated_dir: Path,
    output_path: Path,
    max_images: int = 1000,
    batch_size: int = 32,
    device: str | None = None,
) -> dict[str, float | int | str]:
    try:
        from skimage.metrics import structural_similarity
    except ImportError as error:
        raise RuntimeError("Install scikit-image for FID/KID/SSIM") from error
    selected_device = _torch_device(device)
    real_files = _image_files(real_dir)[:max_images]
    fake_files = _generated_image_files(generated_dir)[:max_images]
    if len(real_files) < 2 or len(fake_files) < 2:
        raise ValueError("FID/KID require at least two real and two generated images")
    inception_weights = Inception_V3_Weights.DEFAULT
    ensure_torchvision_weight(inception_weights.url, sha256_prefix="0cc3c7bd")
    feature_model = inception_v3(weights=inception_weights).to(selected_device).eval()
    feature_model.fc = nn.Identity()
    real_features = _inception_features(real_files, feature_model, selected_device, batch_size)
    fake_features = _inception_features(fake_files, feature_model, selected_device, batch_size)
    mu_real, mu_fake = real_features.mean(0), fake_features.mean(0)
    real_centered = real_features - mu_real
    fake_centered = fake_features - mu_fake
    real_variance_trace = float(np.sum(real_centered**2) / (len(real_features) - 1))
    fake_variance_trace = float(np.sum(fake_centered**2) / (len(fake_features) - 1))
    # Exact low-rank identity for empirical covariance matrices:
    # tr(sqrt(C_r C_f)) equals the nuclear norm of X_r X_f^T divided by
    # sqrt((n_r - 1)(n_f - 1)). This avoids a slow and unstable 2048x2048
    # sqrtm when the number of evaluation images is smaller than the feature
    # dimension, while retaining the standard 2048-D Inception feature space.
    cross_gram = real_centered @ fake_centered.T
    covariance_root_trace = float(
        np.linalg.svd(cross_gram, compute_uv=False).sum()
        / np.sqrt((len(real_features) - 1) * (len(fake_features) - 1))
    )
    fid = float(
        np.sum((mu_real - mu_fake) ** 2)
        + real_variance_trace
        + fake_variance_trace
        - 2.0 * covariance_root_trace
    )
    kid = float(_polynomial_mmd(real_features, fake_features))
    # FID and KID are distribution-level metrics.  The per-image audit therefore
    # records their batch context plus honest single-image diagnostics instead of
    # mislabelling a non-existent "per-image FID/KID".
    real_squared_norm = np.sum(real_features**2, axis=1)
    fake_squared_norm = np.sum(fake_features**2, axis=1)
    feature_distance_squared = np.maximum(
        fake_squared_norm[:, None]
        + real_squared_norm[None, :]
        - 2.0 * (fake_features @ real_features.T),
        0.0,
    )
    nearest_feature_indices = np.argmin(feature_distance_squared, axis=1)
    nearest_feature_l2 = np.sqrt(
        feature_distance_squared[np.arange(len(fake_features)), nearest_feature_indices]
    )
    centroid_l2 = np.linalg.norm(fake_features - mu_real[None, :], axis=1)
    dimension = real_features.shape[1]
    kernel_similarity = np.mean((fake_features @ real_features.T / dimension + 1.0) ** 3, axis=1)

    ssim_reference_files = real_files[: min(200, len(real_files))]
    ssim_reference_arrays = []
    for path in ssim_reference_files:
        with Image.open(path) as image:
            ssim_reference_arrays.append(np.asarray(image.convert("RGB").resize((128, 128))))
    ssim_values: list[float] = []
    per_image_records: list[dict[str, object]] = []
    evaluated_at = datetime.now(timezone.utc).isoformat()
    for index, fake_path in enumerate(fake_files):
        with Image.open(fake_path) as image:
            fake = np.asarray(image.convert("RGB").resize((128, 128)))
        comparisons = np.asarray(
            [
                structural_similarity(real, fake, channel_axis=2, data_range=255)
                for real in ssim_reference_arrays
            ],
            dtype=np.float64,
        )
        nearest_ssim_index = int(np.argmax(comparisons))
        nearest_ssim = float(comparisons[nearest_ssim_index])
        ssim_values.append(nearest_ssim)
        per_image_records.append(
            {
                "schema_version": 1,
                "image": str(fake_path.resolve()),
                "image_sha256": sha256_file(fake_path),
                "sample_index": _generated_sample_index(fake_path),
                "distribution_context": {"FID": fid, "KID": kid},
                "single_image_metrics": {
                    "nearest_real_SSIM": nearest_ssim,
                    "nearest_real_SSIM_image": str(ssim_reference_files[nearest_ssim_index].resolve()),
                    "SSIM_reference_scope": len(ssim_reference_files),
                    "inception_nearest_real_L2": float(nearest_feature_l2[index]),
                    "inception_nearest_real_image": str(real_files[int(nearest_feature_indices[index])].resolve()),
                    "inception_real_centroid_L2": float(centroid_l2[index]),
                    "KID_polynomial_kernel_similarity_to_real_mean": float(kernel_similarity[index]),
                },
                "metric_semantics": {
                    "FID_KID": "batch distribution metrics; repeated only as context, not per-image scores",
                    "SSIM": "maximum SSIM against the recorded real-image reference scope",
                    "inception_distances": "lower is closer to the real distribution in Inception feature space",
                    "kernel_similarity": "higher is more similar; diagnostic only, not single-image KID",
                },
                "evaluated_at": evaluated_at,
            }
        )
    per_image_path = output_path.parent / "image_quality_metrics.jsonl"
    _atomic_write_jsonl(per_image_path, per_image_records)
    metrics: dict[str, float | int | str] = {
        "FID": fid,
        "KID": kid,
        "SSIM_nearest_mean": float(np.mean(ssim_values)),
        "real_images": len(real_files),
        "generated_images": len(fake_files),
        "per_image_metrics": str(per_image_path.resolve()),
        "per_image_metrics_count": len(per_image_records),
        "SSIM_reference_images": len(ssim_reference_files),
        "metric_semantics": "FID/KID are batch distribution metrics; per-image diagnostics are stored separately",
        "feature_extractor": "torchvision Inception-v3 pool features",
        "fid_covariance_method": "exact low-rank empirical covariance trace",
    }
    atomic_write_json(output_path, metrics)
    return metrics


def evaluate_paired_style_quality(
    metadata_path: Path,
    output_path: Path,
    max_images: int = 200,
) -> dict[str, float | int | bool | str]:
    """Paired fidelity and exact-label audit for geometry-preserving style generation."""
    try:
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    except ImportError as error:
        raise RuntimeError("Install scikit-image for paired style quality evaluation") from error
    records = [json.loads(line) for line in metadata_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = records[:max_images] if max_images > 0 else records
    if not selected:
        raise ValueError(f"No provenance records found in {metadata_path}")
    ssim_values: list[float] = []
    psnr_values: list[float] = []
    exact_labels = 0
    for record in selected:
        with Image.open(record["source_image"]) as source_image, Image.open(record["output_image"]) as output_image:
            source = np.asarray(source_image.convert("RGB"))
            generated = np.asarray(output_image.convert("RGB").resize((source.shape[1], source.shape[0])))
        ssim_values.append(float(structural_similarity(source, generated, channel_axis=2, data_range=255)))
        psnr_values.append(float(peak_signal_noise_ratio(source, generated, data_range=255)))
        source_label = Path(record["source_label"])
        output_label = Path(record["output_label"])
        exact_labels += int(
            source_label.exists()
            and output_label.exists()
            and sha256_file(source_label) == sha256_file(output_label)
        )
    label_rate = exact_labels / len(selected)
    ssim_mean = float(np.mean(ssim_values))
    ssim_p05 = float(np.percentile(ssim_values, 5))
    metrics: dict[str, float | int | bool | str] = {
        "method": "paired full-resolution SSIM/PSNR plus exact OBB label hash audit",
        "images_evaluated": len(selected),
        "paired_SSIM_mean": ssim_mean,
        "paired_SSIM_p05": ssim_p05,
        "paired_PSNR_mean_db": float(np.mean(psnr_values)),
        "exact_label_matches": exact_labels,
        "exact_label_match_rate": label_rate,
        "quality_gate_passed": bool(label_rate == 1.0 and ssim_mean >= 0.35 and ssim_p05 >= 0.15),
    }
    atomic_write_json(output_path, metrics)
    return metrics


def record_human_review(review_csv: Path, image_path: Path, accepted: bool, note: str = "") -> Path:
    review_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = review_csv.exists()
    with review_csv.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "accepted", "note", "reviewed_at"])
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "image": str(image_path.resolve()),
                "accepted": int(accepted),
                "note": note,
                "reviewed_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    return review_csv


SCORE_DIRECTORIES = {
    1: "score_1_rejected",
    2: "score_2_rejected",
    3: "score_3_review",
    4: "score_4_accepted",
    5: "score_5_accepted",
}


def record_human_score(
    review_root: Path,
    image_path: Path,
    score: int,
    note: str = "",
    *,
    provenance: dict[str, object] | None = None,
    quality: dict[str, object] | None = None,
) -> dict[str, object]:
    """Upsert a 1--5 review and organize a non-destructive copy by score."""
    if score not in SCORE_DIRECTORIES:
        raise ValueError("Human score must be an integer from 1 to 5")
    image_path = image_path.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    review_root = review_root.resolve()
    review_root.mkdir(parents=True, exist_ok=True)
    destination_dir = review_root / SCORE_DIRECTORIES[score]
    destination_dir.mkdir(parents=True, exist_ok=True)

    # A rescore moves only the managed review copy; the original generation is immutable.
    for folder in SCORE_DIRECTORIES.values():
        candidate = review_root / folder / image_path.name
        candidate_sidecar = candidate.with_suffix(candidate.suffix + ".json")
        if candidate.is_file() and candidate.parent != destination_dir:
            candidate.unlink()
        if candidate_sidecar.is_file() and candidate_sidecar.parent != destination_dir:
            candidate_sidecar.unlink()
    destination = destination_dir / image_path.name
    shutil.copy2(image_path, destination)
    decision = "rejected" if score <= 2 else "review" if score == 3 else "accepted"
    record: dict[str, object] = {
        "schema_version": 1,
        "source_image": str(image_path),
        "source_image_sha256": sha256_file(image_path),
        "score": score,
        "decision": decision,
        "note": note,
        "organized_copy": str(destination.resolve()),
        "generation_provenance": provenance or {},
        "objective_quality": quality or {},
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(destination.with_suffix(destination.suffix + ".json"), record)

    manifest_path = review_root / "review_manifest.jsonl"
    existing: dict[str, dict[str, object]] = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                existing[str(Path(str(item["source_image"])).resolve())] = item
    existing[str(image_path)] = record
    ordered = sorted(existing.values(), key=lambda item: str(item["source_image"]))
    _atomic_write_jsonl(manifest_path, ordered)

    csv_path = review_root / "human_scores.csv"
    temporary = csv_path.with_suffix(csv_path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        fields = ["source_image", "score", "decision", "note", "organized_copy", "reviewed_at"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for item in ordered:
            writer.writerow({field: item.get(field, "") for field in fields})
    os.replace(temporary, csv_path)
    return record


def _save_checkpoint(
    path: Path,
    generator: nn.Module,
    discriminator: nn.Module,
    ema_generator: nn.Module,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    config: GANConfig,
    epoch: int,
    step: int,
    image_dir: Path,
    conditional: bool,
    condition_names: list[str] | None,
    condition_thresholds: list[float] | None,
) -> None:
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    torch.save(
        {
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "ema_generator": ema_generator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),
            "config": asdict(config),
            "epoch": epoch,
            "step": step,
            "training_dataset": str(image_dir.resolve()),
            "model_family": "ConditionalStableDCGAN" if conditional else "StableDCGAN",
            "condition_names": condition_names,
            "condition_thresholds": condition_thresholds,
            "rng_state": _capture_rng_state(),
        },
        temporary,
    )
    os.replace(temporary, path)


def _generator_forward(
    model: nn.Module,
    noise: torch.Tensor,
    condition: torch.Tensor | None,
) -> torch.Tensor:
    if isinstance(model, ConditionalGenerator):
        if condition is None:
            raise ValueError("Conditional generator requires condition labels")
        return model(noise, condition)
    return model(noise)


def _discriminator_forward(
    model: nn.Module,
    image: torch.Tensor,
    condition: torch.Tensor | None,
) -> torch.Tensor:
    if isinstance(model, ConditionalDiscriminator):
        if condition is None:
            raise ValueError("Conditional discriminator requires condition labels")
        return model(image, condition)
    return model(image)


def _image_files(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*.*")
        if path.suffix.lower() in IMAGE_SUFFIXES
        and "reviewed_by_score" not in path.parts
        and not any(token in path.stem.lower() for token in ("grid", "preview", "comparison"))
    )


def _generated_sample_index(path: Path) -> int | None:
    match = re.fullmatch(r"generated_(\d+)", path.stem)
    return int(match.group(1)) if match else None


def _generated_image_files(root: Path) -> list[Path]:
    """Return generated samples without grids, previews, or scored review copies."""
    direct = sorted(
        (path for path in root.glob("generated_*.*") if _generated_sample_index(path) is not None),
        key=lambda path: (_generated_sample_index(path) or 0, path.name),
    )
    if direct:
        return direct
    excluded_parts = {"reviewed_by_score"}
    return sorted(
        path
        for path in root.rglob("*.*")
        if path.suffix.lower() in IMAGE_SUFFIXES
        and not excluded_parts.intersection(path.parts)
        and not any(token in path.stem.lower() for token in ("grid", "preview", "comparison"))
    )


def _atomic_write_jsonl(path: Path, records: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, path)
    return path


def _link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _inception_features(files: list[Path], model: nn.Module, device: torch.device, batch_size: int) -> np.ndarray:
    preprocess = Inception_V3_Weights.DEFAULT.transforms()
    output = []
    for start in range(0, len(files), batch_size):
        tensors = []
        for path in files[start : start + batch_size]:
            with Image.open(path) as image:
                tensors.append(preprocess(image.convert("RGB")))
        batch = torch.stack(tensors).to(device)
        with torch.inference_mode():
            output.append(model(batch).cpu().numpy())
    return np.concatenate(output, axis=0).astype(np.float64)


def _polynomial_mmd(first: np.ndarray, second: np.ndarray) -> float:
    dimension = first.shape[1]
    kernel_xx = (first @ first.T / dimension + 1.0) ** 3
    kernel_yy = (second @ second.T / dimension + 1.0) ** 3
    kernel_xy = (first @ second.T / dimension + 1.0) ** 3
    n, m = len(first), len(second)
    xx = (kernel_xx.sum() - np.trace(kernel_xx)) / max(n * (n - 1), 1)
    yy = (kernel_yy.sum() - np.trace(kernel_yy)) / max(m * (m - 1), 1)
    return float(xx + yy - 2.0 * kernel_xy.mean())


def _update_ema(ema: nn.Module, source: nn.Module, decay: float, step: int, warmup: bool = True) -> None:
    effective_decay = min(decay, (1.0 + step) / (10.0 + step)) if warmup else decay
    with torch.no_grad():
        ema_parameters = dict(ema.named_parameters())
        for name, parameter in source.named_parameters():
            ema_parameters[name].mul_(effective_decay).add_(parameter, alpha=1.0 - effective_decay)
        ema_buffers = dict(ema.named_buffers())
        for name, buffer in source.named_buffers():
            ema_buffers[name].copy_(buffer)


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _torch_device(value: str | None) -> torch.device:
    if value is None:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    normalized = f"cuda:{value}" if value.isdigit() else value
    return torch.device(normalized)


def _capture_rng_state() -> dict[str, object]:
    state: dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, object] | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_state = state["torch"]
    if isinstance(torch_state, torch.Tensor):
        torch_state = torch_state.detach().to(device="cpu", dtype=torch.uint8)
    torch.set_rng_state(torch_state)
    if torch.cuda.is_available() and "cuda" in state:
        cuda_states = state["cuda"]
        if isinstance(cuda_states, (list, tuple)):
            cuda_states = [
                item.detach().to(device="cpu", dtype=torch.uint8) if isinstance(item, torch.Tensor) else item
                for item in cuda_states
            ]
        torch.cuda.set_rng_state_all(cuda_states)


def _batch_diversity(images: torch.Tensor) -> dict[str, float | bool]:
    """Record a cheap mode-collapse gate with every generated batch."""
    normalized = images.detach().float().clamp(0.0, 1.0)
    inter_sample_std = float(normalized.std(dim=0).mean())
    per_image_std = float(normalized.flatten(1).std(dim=1).mean())
    passed = inter_sample_std >= 0.05 and per_image_std >= 0.08
    return {
        "inter_sample_std": inter_sample_std,
        "mean_within_image_std": per_image_std,
        "mode_collapse_gate_passed": passed,
    }
