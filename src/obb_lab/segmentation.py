from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

from .reliability import atomic_write_json, ensure_torchvision_weight


@dataclass(slots=True)
class SegmentationResult:
    original_rgb: np.ndarray
    foreground_probability: np.ndarray
    alpha: np.ndarray
    foreground_rgba: np.ndarray
    background_rgb: np.ndarray
    composite_rgb: np.ndarray | None
    elapsed_ms: float
    gpu_memory_mb: float


def _fit_background(background_rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    source_height, source_width = background_rgb.shape[:2]
    scale = max(width / source_width, height / source_height)
    resized = cv2.resize(
        background_rgb,
        (max(width, round(source_width * scale)), max(height, round(source_height * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    top = (resized.shape[0] - height) // 2
    left = (resized.shape[1] - width) // 2
    return resized[top : top + height, left : left + width]


def feather_mask(mask: np.ndarray, radius: int = 9, morphology: int = 3) -> np.ndarray:
    binary = (mask > 0.5).astype(np.uint8)
    if morphology > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * morphology + 1,) * 2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    if radius <= 0:
        return binary.astype(np.float32)
    kernel_size = max(3, radius * 2 + 1)
    return cv2.GaussianBlur(binary.astype(np.float32), (kernel_size, kernel_size), 0).clip(0.0, 1.0)


def alpha_composite(foreground_rgb: np.ndarray, background_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    fitted = _fit_background(background_rgb, foreground_rgb.shape[1], foreground_rgb.shape[0])
    alpha_3 = alpha[..., None].astype(np.float32)
    result = foreground_rgb.astype(np.float32) * alpha_3 + fitted.astype(np.float32) * (1.0 - alpha_3)
    return np.clip(result, 0, 255).astype(np.uint8)


def poisson_composite(foreground_rgb: np.ndarray, background_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    fitted = _fit_background(background_rgb, foreground_rgb.shape[1], foreground_rgb.shape[0])
    mask = np.rint(alpha * 255).astype(np.uint8)
    if not np.any(mask):
        return fitted
    center = (foreground_rgb.shape[1] // 2, foreground_rgb.shape[0] // 2)
    source_bgr = cv2.cvtColor(foreground_rgb, cv2.COLOR_RGB2BGR)
    target_bgr = cv2.cvtColor(fitted, cv2.COLOR_RGB2BGR)
    blended = cv2.seamlessClone(source_bgr, target_bgr, mask, center, cv2.NORMAL_CLONE)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


def evaluate_mask_obb_proxy(
    mask_path: str | Path,
    label_path: str | Path,
    output_path: str | Path,
    threshold: int = 127,
) -> dict[str, float | int | str]:
    """Audit a semantic mask against the union of normalized YOLO-OBB polygons.

    HRSC2016 has rotated detection boxes rather than pixel masks, so this is a
    conservative geometric proxy, not a semantic-segmentation benchmark.
    """
    mask_file, label_file = Path(mask_path), Path(label_path)
    mask = np.asarray(Image.open(mask_file).convert("L")) > threshold
    height, width = mask.shape
    obb_union = np.zeros((height, width), dtype=np.uint8)
    object_count = 0
    for line_number, raw_line in enumerate(label_file.read_text(encoding="utf-8").splitlines(), start=1):
        values = raw_line.split()
        if not values:
            continue
        if len(values) != 9:
            raise ValueError(f"Invalid YOLO-OBB label at {label_file}:{line_number}")
        coordinates = np.asarray([float(value) for value in values[1:]], dtype=np.float64).reshape(4, 2)
        coordinates[:, 0] *= width
        coordinates[:, 1] *= height
        cv2.fillPoly(obb_union, [np.rint(coordinates).astype(np.int32)], 1)
        object_count += 1
    if object_count == 0:
        raise ValueError(f"No OBB objects found in {label_file}")
    obb_mask = obb_union.astype(bool)
    intersection = int(np.logical_and(mask, obb_mask).sum())
    union = int(np.logical_or(mask, obb_mask).sum())
    mask_pixels = int(mask.sum())
    obb_pixels = int(obb_mask.sum())
    metrics: dict[str, float | int | str] = {
        "metric_type": "OBB geometric proxy; not pixel-level ground truth",
        "mask": str(mask_file.resolve()),
        "labels": str(label_file.resolve()),
        "objects": object_count,
        "mask_pixels": mask_pixels,
        "obb_union_pixels": obb_pixels,
        "intersection_pixels": intersection,
        "mask_precision_inside_obb": intersection / mask_pixels if mask_pixels else 0.0,
        "obb_area_coverage": intersection / obb_pixels if obb_pixels else 0.0,
        "mask_obb_iou": intersection / union if union else 0.0,
    }
    atomic_write_json(Path(output_path), metrics)
    return metrics


class ForegroundSegmenter:
    """DeepLabV3 semantic foreground extractor using pretrained COCO/VOC classes."""

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.weights = DeepLabV3_ResNet50_Weights.DEFAULT
        ensure_torchvision_weight(self.weights.url, sha256_prefix="cd0a2569")
        self.model = deeplabv3_resnet50(weights=self.weights).to(self.device).eval()
        self.preprocess = self.weights.transforms()

    @torch.inference_mode()
    def segment(
        self,
        image: str | Path | Image.Image | np.ndarray,
        background: str | Path | Image.Image | np.ndarray | None = None,
        threshold: float = 0.45,
        feather_radius: int = 9,
        morphology: int = 3,
        blend_mode: str = "alpha",
        class_ids: Iterable[int] | None = None,
    ) -> SegmentationResult:
        original = _as_rgb(image)
        pil = Image.fromarray(original)
        tensor = self.preprocess(pil).unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        logits = self.model(tensor)["out"]
        probabilities = logits.softmax(dim=1)[0]
        if class_ids is None:
            foreground = 1.0 - probabilities[0]
        else:
            selected = [value for value in class_ids if 0 <= value < probabilities.shape[0]]
            foreground = probabilities[selected].sum(dim=0) if selected else torch.zeros_like(probabilities[0])
        foreground = torch.nn.functional.interpolate(
            foreground[None, None], size=original.shape[:2], mode="bilinear", align_corners=False
        )[0, 0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        gpu_memory = (
            torch.cuda.max_memory_allocated(self.device) / (1024**2) if self.device.type == "cuda" else 0.0
        )
        probability = foreground.float().cpu().numpy()
        alpha = feather_mask((probability >= threshold).astype(np.float32), feather_radius, morphology)
        rgba = np.dstack([original, np.rint(alpha * 255).astype(np.uint8)])
        if background is None:
            y = np.linspace(0.0, 1.0, original.shape[0], dtype=np.float32)[:, None, None]
            top = np.asarray([42, 82, 145], dtype=np.float32)[None, None]
            bottom = np.asarray([230, 190, 125], dtype=np.float32)[None, None]
            background_rgb = np.broadcast_to(top * (1.0 - y) + bottom * y, original.shape).astype(np.uint8)
        else:
            background_rgb = _as_rgb(background)
        fitted_background = _fit_background(background_rgb, original.shape[1], original.shape[0])
        if blend_mode == "poisson":
            composite = poisson_composite(original, fitted_background, alpha)
        elif blend_mode == "alpha":
            composite = alpha_composite(original, fitted_background, alpha)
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
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            "original": output_dir / "original.png",
            "background": output_dir / "background.png",
            "mask": output_dir / "mask.png",
            "foreground": output_dir / "foreground.png",
            "composite": output_dir / "composite.png",
            "comparison": output_dir / "comparison.png",
        }
        Image.fromarray(result.original_rgb).save(paths["original"])
        Image.fromarray(result.background_rgb).save(paths["background"])
        Image.fromarray(np.rint(result.alpha * 255).astype(np.uint8)).save(paths["mask"])
        Image.fromarray(result.foreground_rgba, mode="RGBA").save(paths["foreground"])
        if result.composite_rgb is not None:
            Image.fromarray(result.composite_rgb).save(paths["composite"])
        comparison = segmentation_comparison(result)
        Image.fromarray(comparison).save(paths["comparison"])
        manifest = {
            "elapsed_ms": result.elapsed_ms,
            "gpu_memory_mb": result.gpu_memory_mb,
            "files": {name: str(path.resolve()) for name, path in paths.items() if path.exists()},
        }
        atomic_write_json(output_dir / "manifest.json", manifest)
        return manifest


class PromptedSAMSegmenter(ForegroundSegmenter):
    """High-accuracy SAM masks prompted automatically by a trained OBB detector."""

    def __init__(
        self,
        detector_weights: str | Path,
        sam_weights: str | Path = "mobile_sam.pt",
        device: str | None = None,
        detector_conf: float = 0.15,
        imgsz: int = 1024,
    ) -> None:
        from ultralytics import SAM

        from .detector import OBBDetector

        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.detector = OBBDetector(detector_weights)
        self.sam = SAM(str(sam_weights))
        self.detector_conf = detector_conf
        self.imgsz = imgsz

    @torch.inference_mode()
    def segment(
        self,
        image: str | Path | Image.Image | np.ndarray,
        background: str | Path | Image.Image | np.ndarray | None = None,
        threshold: float = 0.5,
        feather_radius: int = 9,
        morphology: int = 3,
        blend_mode: str = "alpha",
        class_ids: Iterable[int] | None = None,
    ) -> SegmentationResult:
        del class_ids
        original = _as_rgb(image)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        boxes, _ = self.detector.predict(
            original,
            conf=self.detector_conf,
            imgsz=self.imgsz,
            device=str(self.device),
        )
        if not boxes:
            raise RuntimeError("The OBB detector found no foreground prompt; lower --det-conf or use DeepLab")
        height, width = original.shape[:2]
        prompts = []
        point_prompts = []
        point_labels = []
        for box in boxes:
            polygon = box.polygon()
            x_min, y_min = polygon.min(axis=0)
            x_max, y_max = polygon.max(axis=0)
            pad_x = max(3.0, (x_max - x_min) * 0.04)
            pad_y = max(3.0, (y_max - y_min) * 0.04)
            prompts.append(
                [
                    max(0.0, float(x_min - pad_x)),
                    max(0.0, float(y_min - pad_y)),
                    min(float(width - 1), float(x_max + pad_x)),
                    min(float(height - 1), float(y_max + pad_y)),
                ]
            )
            major = np.asarray([np.cos(box.angle), np.sin(box.angle)], dtype=np.float32)
            minor = np.asarray([-np.sin(box.angle), np.cos(box.angle)], dtype=np.float32)
            center = np.asarray([box.cx, box.cy], dtype=np.float32)
            points = [
                center,
                center - major * box.width * 0.28,
                center + major * box.width * 0.28,
                center - minor * box.height * 0.60,
                center + minor * box.height * 0.60,
                center - major * box.width * 0.54,
                center + major * box.width * 0.54,
            ]
            clipped = [
                [float(np.clip(point[0], 0, width - 1)), float(np.clip(point[1], 0, height - 1))]
                for point in points
            ]
            point_prompts.append(clipped)
            point_labels.append([1, 1, 1, 0, 0, 0, 0])
        sam_results = self.sam.predict(
            original,
            bboxes=prompts,
            points=point_prompts,
            labels=point_labels,
            device=str(self.device),
            imgsz=self.imgsz,
            verbose=False,
        )
        if not sam_results or sam_results[0].masks is None:
            raise RuntimeError("SAM returned no masks for the detector prompts")
        sam_masks = sam_results[0].masks.data.float()
        sam_masks = torch.nn.functional.interpolate(
            sam_masks[:, None], size=(height, width), mode="bilinear", align_corners=False
        )[:, 0]
        constrained_masks = []
        for index, box in enumerate(boxes[: sam_masks.shape[0]]):
            polygon = box.polygon()
            center = polygon.mean(axis=0, keepdims=True)
            expanded = center + (polygon - center) * 1.08
            rotated_prior = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(rotated_prior, [np.rint(expanded).astype(np.int32)], 1)
            # Apply the OBB prior before component analysis. SAM can connect a ship
            # to a quay outside the prompt box; clipping first breaks that bridge
            # and lets us retain only the component containing the ship centre.
            binary = (sam_masks[index].detach().cpu().numpy() >= threshold).astype(np.uint8)
            binary *= rotated_prior
            component_count, component_labels = cv2.connectedComponents(binary)
            keep_components = set()
            center_x, center_y = point_prompts[index][0]
            component_id = int(component_labels[round(center_y), round(center_x)])
            if component_id > 0:
                keep_components.add(component_id)
            if not keep_components and component_count > 1:
                sizes = np.bincount(component_labels.ravel())
                keep_components.add(int(np.argmax(sizes[1:]) + 1))
            component_prior = np.isin(component_labels, list(keep_components)).astype(np.uint8)
            prior_tensor = torch.from_numpy(component_prior).to(sam_masks.device, dtype=sam_masks.dtype)
            constrained_masks.append(sam_masks[index] * prior_tensor)
        if not constrained_masks:
            raise RuntimeError("SAM masks could not be matched to detector prompts")
        probability = torch.stack(constrained_masks).amax(dim=0)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        gpu_memory = (
            torch.cuda.max_memory_allocated(self.device) / (1024**2) if self.device.type == "cuda" else 0.0
        )
        probability_np = probability.cpu().numpy()
        alpha = feather_mask((probability_np >= threshold).astype(np.float32), feather_radius, morphology)
        rgba = np.dstack([original, np.rint(alpha * 255).astype(np.uint8)])
        background_rgb = _default_background(original) if background is None else _as_rgb(background)
        fitted_background = _fit_background(background_rgb, original.shape[1], original.shape[0])
        if blend_mode == "poisson":
            composite = poisson_composite(original, fitted_background, alpha)
        elif blend_mode == "alpha":
            composite = alpha_composite(original, fitted_background, alpha)
        else:
            raise ValueError("blend_mode must be 'alpha' or 'poisson'")
        return SegmentationResult(
            original_rgb=original,
            foreground_probability=probability_np,
            alpha=alpha,
            foreground_rgba=rgba,
            background_rgb=fitted_background,
            composite_rgb=composite,
            elapsed_ms=elapsed_ms,
            gpu_memory_mb=gpu_memory,
        )


def segmentation_comparison(result: SegmentationResult) -> np.ndarray:
    mask = cv2.cvtColor(np.rint(result.alpha * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    checker = np.full_like(result.original_rgb, 235)
    foreground = alpha_composite(result.original_rgb, checker, result.alpha)
    composite = result.composite_rgb if result.composite_rgb is not None else foreground
    panels = [
        ("Original", result.original_rgb),
        ("Background", result.background_rgb),
        ("Mask", mask),
        ("Foreground", foreground),
        ("Composite", composite),
    ]
    height = max(panel.shape[0] for _, panel in panels)
    labelled = []
    for label, panel in panels:
        resized = cv2.resize(panel, (round(panel.shape[1] * height / panel.shape[0]), height))
        canvas = cv2.copyMakeBorder(resized, 38, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28, 28, 28))
        cv2.putText(
            canvas,
            label,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        labelled.append(canvas)
    return np.concatenate(labelled, axis=1)


def _as_rgb(value: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(value, (str, Path)):
        return np.asarray(Image.open(value).convert("RGB"))
    if isinstance(value, Image.Image):
        return np.asarray(value.convert("RGB"))
    array = np.asarray(value)
    if array.ndim == 2:
        array = cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if array.shape[2] == 4:
        array = array[:, :, :3]
    return array.astype(np.uint8)


def _default_background(original: np.ndarray) -> np.ndarray:
    y = np.linspace(0.0, 1.0, original.shape[0], dtype=np.float32)[:, None, None]
    top = np.asarray([42, 82, 145], dtype=np.float32)[None, None]
    bottom = np.asarray([230, 190, 125], dtype=np.float32)[None, None]
    return np.broadcast_to(top * (1.0 - y) + bottom * y, original.shape).astype(np.uint8)
