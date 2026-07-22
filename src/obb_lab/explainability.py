from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from .geometry import RotatedBox, polygon_mask


class EigenCAM:
    """Gradient-free Eigen-CAM for an Ultralytics OBB detector."""

    def __init__(self, detector: Any, layer_index: int = -2) -> None:
        self.detector = detector
        layers = detector.model.model.model
        self.layer_index = layer_index
        self.layer = layers[layer_index]
        self.activation: torch.Tensor | None = None
        self.handle = self.layer.register_forward_hook(self._capture)

    def close(self) -> None:
        self.handle.remove()

    def __enter__(self) -> "EigenCAM":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _capture(self, _module: Any, _inputs: Any, output: Any) -> None:
        tensor = _largest_feature_tensor(output)
        if tensor is not None:
            self.activation = tensor.detach()

    def generate(
        self,
        image: str | Path | np.ndarray,
        conf: float = 0.25,
        imgsz: int = 1024,
        device: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[RotatedBox]]:
        boxes, result = self.detector.predict(image, conf=conf, imgsz=imgsz, device=device)
        if result is None or self.activation is None:
            raise RuntimeError("No activation captured; choose another Eigen-CAM layer")
        feature = self.activation[0].float()
        if feature.ndim != 3:
            raise RuntimeError(f"Expected CxHxW activation, got {tuple(feature.shape)}")
        channels, height, width = feature.shape
        matrix = feature.reshape(channels, height * width).T
        matrix = matrix - matrix.mean(dim=0, keepdim=True)
        try:
            _, _, vh = torch.linalg.svd(matrix, full_matrices=False)
            cam = matrix @ vh[0]
        except RuntimeError:
            _, _, vectors = torch.pca_lowrank(matrix, q=1, center=False)
            cam = matrix @ vectors[:, 0]
        cam = cam.reshape(height, width)
        if float(cam.mean()) < 0:
            cam = -cam
        cam = torch.relu(cam)
        cam -= cam.min()
        cam /= cam.max().clamp_min(1e-8)
        original_rgb = result.orig_img[:, :, ::-1]
        cam_np = cv2.resize(cam.cpu().numpy(), (original_rgb.shape[1], original_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
        overlay = overlay_heatmap(original_rgb, cam_np)
        return cam_np, overlay, boxes


def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    normalized = np.clip(heatmap, 0.0, 1.0)
    colored_bgr = cv2.applyColorMap(np.rint(normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image_rgb.astype(np.uint8), 1.0 - alpha, colored, alpha, 0)


def attention_statistics(heatmap: np.ndarray, boxes: list[RotatedBox]) -> dict[str, float]:
    mask = polygon_mask(heatmap.shape[:2], [box.polygon() for box in boxes])
    inside = float(heatmap[mask].mean()) if np.any(mask) else 0.0
    outside = float(heatmap[~mask].mean()) if np.any(~mask) else 0.0
    return {
        "inside_mean": inside,
        "outside_mean": outside,
        "inside_outside_ratio": inside / max(outside, 1e-8),
        "covered_fraction": float(mask.mean()),
    }


def save_cam(path: Path, overlay: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay.astype(np.uint8)).save(path)
    return path


def _largest_feature_tensor(value: Any) -> torch.Tensor | None:
    tensors = []

    def visit(item: Any) -> None:
        if torch.is_tensor(item) and item.ndim == 4:
            tensors.append(item)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)

    visit(value)
    return max(tensors, key=lambda tensor: tensor.shape[-1] * tensor.shape[-2]) if tensors else None

