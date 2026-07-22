from __future__ import annotations

import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as torch_f
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50
from torchvision.transforms import ColorJitter, InterpolationMode, RandomResizedCrop
from torchvision.transforms import functional as vision_f

from .reliability import atomic_write_json, ensure_torchvision_weight, sha256_file
from .segmentation import (
    ForegroundSegmenter,
    SegmentationResult,
    _fit_background,
    _as_rgb,
    alpha_composite,
    feather_mask,
    poisson_composite,
)


@dataclass(slots=True)
class PetSegmentationConfig:
    image_size: int = 320
    batch_size: int = 8
    epochs: int = 10
    learning_rate: float = 2e-4
    backbone_learning_rate: float = 2e-5
    weight_decay: float = 1e-4
    freeze_backbone_epochs: int = 1
    workers: int = 0
    seed: int = 42


class OxfordPetSegmentationDataset(Dataset):
    def __init__(self, root: Path, split: str, image_size: int, training: bool) -> None:
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.training = training
        segmentation_manifest = self.root / "segmentation_manifest.jsonl"
        if segmentation_manifest.is_file():
            records = [
                json.loads(line)
                for line in segmentation_manifest.read_text(encoding="utf-8").splitlines()
                if line
            ]
            self.samples = [
                (Path(record["image"]), Path(record["mask"]))
                for record in records
                if record["split"] == split
            ]
        else:
            image_dir = self.root / "images" / split
            mask_dir = self.root / "masks" / split
            self.samples = [
                (image, mask_dir / f"{image.stem}.png")
                for image in sorted(image_dir.glob("*.jpg"))
                if (mask_dir / f"{image.stem}.png").is_file()
            ]
        if not self.samples:
            raise ValueError(f"No paired Oxford Pet images/masks under {self.root} split={split}")
        self.color_jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source_mask:
            mask = source_mask.convert("L")

        if self.training:
            top, left, height, width = RandomResizedCrop.get_params(
                image, scale=(0.72, 1.0), ratio=(0.75, 1.3333333333)
            )
            image = vision_f.resized_crop(
                image,
                top,
                left,
                height,
                width,
                (self.image_size, self.image_size),
                InterpolationMode.BILINEAR,
                antialias=True,
            )
            mask = vision_f.resized_crop(
                mask,
                top,
                left,
                height,
                width,
                (self.image_size, self.image_size),
                InterpolationMode.NEAREST,
            )
            if random.random() < 0.5:
                image = vision_f.hflip(image)
                mask = vision_f.hflip(mask)
            image = self.color_jitter(image)
        else:
            image = vision_f.resize(
                image,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            mask = vision_f.resize(mask, [self.image_size, self.image_size], InterpolationMode.NEAREST)

        image_tensor = vision_f.pil_to_tensor(image).float().div_(255.0)
        image_tensor = vision_f.normalize(
            image_tensor,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        trimap = np.asarray(mask, dtype=np.uint8)
        target = np.full(trimap.shape, 255, dtype=np.int64)
        target[trimap == 2] = 0
        target[trimap == 1] = 1
        return image_tensor, torch.from_numpy(target)


def train_pet_segmenter(
    data_root: Path,
    output_dir: Path,
    config: PetSegmentationConfig | None = None,
    device: str | None = None,
    resume: Path | None = None,
) -> Path:
    config = config or PetSegmentationConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_device = _device(device)
    _seed(config.seed)
    if selected_device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_dataset = OxfordPetSegmentationDataset(data_root, "train", config.image_size, True)
    val_dataset = OxfordPetSegmentationDataset(data_root, "val", config.image_size, False)
    loader_kwargs = {
        "num_workers": config.workers,
        "pin_memory": selected_device.type == "cuda",
        "persistent_workers": config.workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    model = _build_model(pretrained=resume is None).to(selected_device)
    if selected_device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": config.backbone_learning_rate},
            {"params": model.classifier.parameters(), "lr": config.learning_rate},
            {"params": model.aux_classifier.parameters(), "lr": config.learning_rate},
        ],
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=selected_device.type == "cuda")
    start_epoch = 1
    best_miou = -1.0
    if resume is not None:
        payload = torch.load(resume, map_location="cpu", weights_only=False)
        saved = PetSegmentationConfig(**payload["config"])
        if saved.image_size != config.image_size:
            raise ValueError(f"Resume image_size mismatch: {saved.image_size} != {config.image_size}")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        if payload.get("scaler"):
            scaler.load_state_dict(payload["scaler"])
        start_epoch = int(payload["epoch"]) + 1
        best_miou = float(payload.get("best_miou", -1.0))

    log_path = output_dir / "training_metrics.csv"
    append = start_epoch > 1 and log_path.is_file()
    with log_path.open("a" if append else "w", newline="", encoding="utf-8") as log_handle:
        fieldnames = [
            "epoch",
            "train_loss",
            "val_loss",
            "foreground_iou",
            "mean_iou",
            "dice",
            "precision",
            "recall",
            "pixel_accuracy",
            "boundary_f1",
            "elapsed_s",
        ]
        writer = csv.DictWriter(log_handle, fieldnames=fieldnames)
        if not append:
            writer.writeheader()
        for epoch in range(start_epoch, config.epochs + 1):
            freeze_backbone = epoch <= config.freeze_backbone_epochs
            model.backbone.requires_grad_(not freeze_backbone)
            model.train()
            total_loss = 0.0
            batches = 0
            started = time.perf_counter()
            for images, targets in train_loader:
                images = images.to(selected_device, non_blocking=True)
                targets = targets.to(selected_device, non_blocking=True)
                if selected_device.type == "cuda":
                    images = images.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=selected_device.type,
                    dtype=torch.float16,
                    enabled=selected_device.type == "cuda",
                ):
                    output = model(images)
                    loss = torch_f.cross_entropy(output["out"], targets, ignore_index=255)
                    if "aux" in output:
                        loss = loss + 0.4 * torch_f.cross_entropy(output["aux"], targets, ignore_index=255)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.detach())
                batches += 1

            metrics = evaluate_pet_model(model, val_loader, selected_device)
            metrics["epoch"] = epoch
            metrics["train_loss"] = total_loss / max(batches, 1)
            metrics["elapsed_s"] = time.perf_counter() - started
            writer.writerow({key: metrics[key] for key in fieldnames})
            log_handle.flush()
            os.fsync(log_handle.fileno())
            is_best = float(metrics["mean_iou"]) > best_miou
            best_miou = max(best_miou, float(metrics["mean_iou"]))
            checkpoint = {
                "model_family": "OxfordPetDeepLabV3ResNet50",
                "epoch": epoch,
                "config": asdict(config),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "best_miou": best_miou,
                "metrics": metrics,
                "dataset": str(Path(data_root).resolve()),
            }
            _atomic_torch_save(output_dir / "last.pt", checkpoint)
            if is_best:
                _atomic_torch_save(output_dir / "best.pt", checkpoint)
                _save_validation_preview(model, val_dataset, output_dir / "best_preview.png", selected_device)
                atomic_write_json(output_dir / "best_metrics.json", metrics)
            print(json.dumps(metrics, ensure_ascii=False), flush=True)
    return output_dir / "best.pt"


@torch.inference_mode()
def evaluate_pet_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    confusion = np.zeros((2, 2), dtype=np.int64)
    boundary_counts = np.zeros(4, dtype=np.int64)
    total_loss = 0.0
    batches = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets_device = targets.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.contiguous(memory_format=torch.channels_last)
        logits = model(images)["out"]
        total_loss += float(torch_f.cross_entropy(logits, targets_device, ignore_index=255))
        batches += 1
        predictions = logits.argmax(dim=1).cpu().numpy()
        target_numpy = targets.numpy()
        valid = target_numpy != 255
        encoded = target_numpy[valid] * 2 + predictions[valid]
        confusion += np.bincount(encoded, minlength=4).reshape(2, 2)
        for prediction, target in zip(predictions, target_numpy, strict=True):
            boundary_counts += np.asarray(_boundary_counts(prediction, target), dtype=np.int64)

    true_negative, false_positive, false_negative, true_positive = confusion.ravel()
    foreground_iou = _ratio(true_positive, true_positive + false_positive + false_negative)
    background_iou = _ratio(true_negative, true_negative + false_positive + false_negative)
    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    dice = _ratio(2 * true_positive, 2 * true_positive + false_positive + false_negative)
    pixel_accuracy = _ratio(true_positive + true_negative, confusion.sum())
    pred_match, pred_count, gt_match, gt_count = boundary_counts
    boundary_precision = _ratio(pred_match, pred_count)
    boundary_recall = _ratio(gt_match, gt_count)
    boundary_f1 = _ratio(2 * boundary_precision * boundary_recall, boundary_precision + boundary_recall)
    return {
        "images": len(loader.dataset),
        "val_loss": total_loss / max(batches, 1),
        "foreground_iou": foreground_iou,
        "background_iou": background_iou,
        "mean_iou": (foreground_iou + background_iou) / 2,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "pixel_accuracy": pixel_accuracy,
        "boundary_f1": boundary_f1,
        "tp_pixels": int(true_positive),
        "fp_pixels": int(false_positive),
        "fn_pixels": int(false_negative),
        "tn_pixels": int(true_negative),
    }


def evaluate_pet_checkpoint(
    checkpoint: Path,
    data_root: Path,
    output_path: Path,
    device: str | None = None,
) -> dict[str, float | int | str]:
    selected_device = _device(device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = PetSegmentationConfig(**payload["config"])
    model = _build_model(pretrained=False).to(selected_device)
    model.load_state_dict(payload["model"])
    dataset = OxfordPetSegmentationDataset(data_root, "val", config.image_size, False)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.workers,
        pin_memory=selected_device.type == "cuda",
    )
    metrics = evaluate_pet_model(model, loader, selected_device)
    result: dict[str, float | int | str] = {
        **metrics,
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_sha256": sha256_file(Path(checkpoint)),
        "dataset": str(Path(data_root).resolve()),
        "metric_scope": "Oxford-IIIT Pet validation split; trimap value 3 ignored",
    }
    atomic_write_json(output_path, result)
    _save_validation_preview(model, dataset, Path(output_path).with_name("evaluation_preview.png"), selected_device)
    return result


class PetForegroundSegmenter(ForegroundSegmenter):
    def __init__(self, checkpoint: str | Path, device: str | None = None) -> None:
        self.device = _device(device)
        self.checkpoint = Path(checkpoint)
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.config = PetSegmentationConfig(**payload["config"])
        self.model = _build_model(pretrained=False).to(self.device).eval()
        self.model.load_state_dict(payload["model"])
        self.checkpoint_hash = sha256_file(self.checkpoint)

    @torch.inference_mode()
    def segment(
        self,
        image: str | Path | Image.Image | np.ndarray,
        background: str | Path | Image.Image | np.ndarray | None = None,
        threshold: float = 0.5,
        feather_radius: int = 9,
        morphology: int = 3,
        blend_mode: str = "alpha",
        class_ids: Any = None,
    ) -> SegmentationResult:
        del class_ids
        original = _as_rgb(image)
        resized = cv2.resize(
            original,
            (self.config.image_size, self.config.image_size),
            interpolation=cv2.INTER_AREA,
        )
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div_(255.0)
        tensor = vision_f.normalize(tensor, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        tensor = tensor.unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        logits = self.model(tensor)["out"]
        probability_tensor = logits.softmax(dim=1)[:, 1:2]
        probability_tensor = torch_f.interpolate(
            probability_tensor,
            size=original.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        gpu_memory = (
            torch.cuda.max_memory_allocated(self.device) / (1024**2) if self.device.type == "cuda" else 0.0
        )
        probability = probability_tensor.cpu().numpy()
        alpha = feather_mask((probability >= threshold).astype(np.float32), feather_radius, morphology)
        rgba = np.dstack([original, np.rint(alpha * 255).astype(np.uint8)])
        if background is None:
            background_rgb = np.full_like(original, (236, 225, 210))
        else:
            background_rgb = _as_rgb(background)
        fitted_background = _fit_background(background_rgb, original.shape[1], original.shape[0])
        if blend_mode == "alpha":
            composite = alpha_composite(original, fitted_background, alpha)
        elif blend_mode == "poisson":
            composite = poisson_composite(original, fitted_background, alpha)
        else:
            raise ValueError("blend_mode must be 'alpha' or 'poisson'")
        return SegmentationResult(
            original_rgb=original,
            foreground_probability=probability,
            alpha=alpha,
            foreground_rgba=rgba,
            background_rgb=fitted_background,
            composite_rgb=composite,
            elapsed_ms=elapsed_ms,
            gpu_memory_mb=gpu_memory,
        )

    def save_result(self, result: SegmentationResult, output_dir: Path) -> dict[str, str | float]:
        manifest = super().save_result(result, output_dir)
        manifest.update(
            {
                "backend": "OxfordPetDeepLabV3ResNet50",
                "checkpoint": str(self.checkpoint.resolve()),
                "checkpoint_sha256": self.checkpoint_hash,
                "input_size": self.config.image_size,
            }
        )
        atomic_write_json(Path(output_dir) / "manifest.json", manifest)
        return manifest


def _build_model(pretrained: bool) -> nn.Module:
    if pretrained:
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        ensure_torchvision_weight(weights.url, sha256_prefix="cd0a2569")
        model = deeplabv3_resnet50(weights=weights)
        model.classifier[-1] = nn.Conv2d(256, 2, 1)
        model.aux_classifier[-1] = nn.Conv2d(256, 2, 1)
        return model
    return deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,
        num_classes=2,
        aux_loss=True,
    )


def _boundary_counts(prediction: np.ndarray, target: np.ndarray, tolerance: int = 2) -> tuple[int, ...]:
    valid = target != 255
    predicted = ((prediction == 1) & valid).astype(np.uint8)
    truth = ((target == 1) & valid).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    predicted_boundary = predicted ^ cv2.erode(predicted, kernel)
    truth_boundary = truth ^ cv2.erode(truth, kernel)
    tolerance_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1)
    )
    truth_dilated = cv2.dilate(truth_boundary, tolerance_kernel)
    predicted_dilated = cv2.dilate(predicted_boundary, tolerance_kernel)
    return (
        int(np.logical_and(predicted_boundary, truth_dilated).sum()),
        int(predicted_boundary.sum()),
        int(np.logical_and(truth_boundary, predicted_dilated).sum()),
        int(truth_boundary.sum()),
    )


@torch.inference_mode()
def _save_validation_preview(
    model: nn.Module,
    dataset: OxfordPetSegmentationDataset,
    output_path: Path,
    device: torch.device,
    count: int = 4,
) -> None:
    model.eval()
    rows = []
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    for index in np.linspace(0, len(dataset) - 1, min(count, len(dataset)), dtype=int):
        image_tensor, target_tensor = dataset[int(index)]
        logits = model(image_tensor.unsqueeze(0).to(device))["out"]
        prediction = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        image = image_tensor.permute(1, 2, 0).numpy() * std + mean
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
        target = target_tensor.numpy()
        gt = np.zeros_like(prediction, dtype=np.uint8)
        gt[target == 1] = 255
        predicted = prediction * 255
        overlay = image.copy()
        overlay[prediction == 1] = (
            0.55 * overlay[prediction == 1] + 0.45 * np.asarray([46, 210, 90])
        ).astype(np.uint8)
        panels = [image, cv2.cvtColor(gt, cv2.COLOR_GRAY2RGB), cv2.cvtColor(predicted, cv2.COLOR_GRAY2RGB), overlay]
        rows.append(np.concatenate(panels, axis=1))
    grid = np.concatenate(rows, axis=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(output_path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _ratio(numerator: float | int, denominator: float | int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _device(value: str | None) -> torch.device:
    if value is None:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(f"cuda:{value}" if value.isdigit() else value)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
