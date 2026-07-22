from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .reliability import atomic_write_json, robust_download


STYLE_MODEL_URLS = {
    name: f"https://huggingface.co/onnxmodelzoo/{name}-9/resolve/main/{name}-9.onnx?download=true"
    for name in ("candy", "mosaic", "pointilism", "rain-princess", "udnie")
}
STYLE_REFERENCE_URLS = {
    name: f"https://raw.githubusercontent.com/pytorch/examples/main/fast_neural_style/images/style-images/{filename}"
    for name, filename in {
        "candy": "candy.jpg",
        "mosaic": "mosaic.jpg",
        "rain-princess": "rain-princess.jpg",
        "udnie": "udnie.jpg",
    }.items()
}


@dataclass(slots=True)
class StyleResult:
    original_rgb: np.ndarray
    styled_rgb: np.ndarray
    elapsed_ms: float
    gpu_memory_mb: float
    model_name: str
    inference_backend: str
    gpu_memory_scope: str


def download_style_model(name: str, cache_dir: Path) -> Path:
    if name not in STYLE_MODEL_URLS:
        raise ValueError(f"Unknown style {name!r}; choose from {sorted(STYLE_MODEL_URLS)}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / f"{name}-9.onnx"
    return robust_download(STYLE_MODEL_URLS[name], destination)


def download_style_reference(name: str, cache_dir: Path) -> Path | None:
    url = STYLE_REFERENCE_URLS.get(name)
    if url is None:
        return None
    destination = cache_dir / "references" / f"{name}.jpg"
    return robust_download(url, destination)


class FastStyleTransfer:
    """Millisecond feed-forward neural style transfer with temporal and spatial controls."""

    def __init__(self, model_path: Path, use_cuda: bool = True, temporal_alpha: float = 0.75) -> None:
        self.model_path = Path(model_path)
        self.model_name = self.model_path.stem
        self.is_onnx = self.model_path.suffix.lower() == ".onnx"
        self.ort_session = None
        if self.is_onnx and use_cuda:
            try:
                import onnxruntime as ort

                preload = getattr(ort, "preload_dlls", None)
                if preload:
                    preload()
                if "CUDAExecutionProvider" in ort.get_available_providers():
                    options = ort.SessionOptions()
                    options.log_severity_level = 3
                    self.ort_session = ort.InferenceSession(
                        str(self.model_path),
                        sess_options=options,
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                    if "CUDAExecutionProvider" not in self.ort_session.get_providers():
                        self.ort_session = None
            except Exception:
                self.ort_session = None
        self.net = (
            cv2.dnn.readNetFromONNX(str(self.model_path))
            if self.is_onnx
            else cv2.dnn.readNetFromTorch(str(self.model_path))
        )
        opencv_cuda = bool(use_cuda and cv2.cuda.getCudaEnabledDeviceCount() > 0)
        self.use_cuda = self.ort_session is not None or opencv_cuda
        if opencv_cuda and self.ort_session is None:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
        self.temporal_alpha = float(np.clip(temporal_alpha, 0.0, 0.99))
        self.previous_frame: np.ndarray | None = None
        self.previous_source_gray: np.ndarray | None = None
        self.warmup_ms = 0.0
        if self.ort_session is not None:
            self.inference_backend = "ONNX Runtime CUDA"
        elif opencv_cuda:
            self.inference_backend = "OpenCV DNN CUDA FP16"
        else:
            self.inference_backend = "OpenCV DNN CPU"

    def warmup(self) -> float:
        """Initialize CUDA kernels separately from steady-state frame timing."""
        if self.ort_session is None or self.warmup_ms > 0:
            return self.warmup_ms
        input_metadata = self.ort_session.get_inputs()[0]
        shape = [dimension if isinstance(dimension, int) else 224 for dimension in input_metadata.shape]
        started = time.perf_counter()
        self.ort_session.run(None, {input_metadata.name: np.zeros(shape, dtype=np.float32)})
        self.warmup_ms = (time.perf_counter() - started) * 1000.0
        return self.warmup_ms

    def reset_temporal_state(self) -> None:
        self.previous_frame = None
        self.previous_source_gray = None

    def transfer(
        self,
        image: np.ndarray | Image.Image | str | Path,
        strength: float = 1.0,
        content_preserve: float = 0.15,
        spatial_mask: np.ndarray | Image.Image | str | Path | None = None,
        temporal_smoothing: bool = False,
        max_side: int = 960,
        content_levels: int = 2,
        temporal_mode: str | None = None,
    ) -> StyleResult:
        rgb = _as_rgb(image)
        original = rgb
        scale = min(1.0, max_side / max(rgb.shape[:2]))
        working = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        inference_image = working
        if self.ort_session is not None:
            input_shape = self.ort_session.get_inputs()[0].shape
            target_height = input_shape[2] if isinstance(input_shape[2], int) else working.shape[0]
            target_width = input_shape[3] if isinstance(input_shape[3], int) else working.shape[1]
            if (target_height, target_width) != working.shape[:2]:
                inference_image = cv2.resize(
                    working, (target_width, target_height), interpolation=cv2.INTER_AREA
                )
        if self.is_onnx:
            blob = cv2.dnn.blobFromImage(
                inference_image,
                1.0,
                (inference_image.shape[1], inference_image.shape[0]),
                swapRB=False,
                crop=False,
            )
        else:
            bgr = cv2.cvtColor(working, cv2.COLOR_RGB2BGR)
            blob = cv2.dnn.blobFromImage(
                bgr, 1.0, (bgr.shape[1], bgr.shape[0]),
                (103.939, 116.779, 123.680), swapRB=False, crop=False,
            )
        started = time.perf_counter()
        if self.ort_session is not None:
            input_name = self.ort_session.get_inputs()[0].name
            output = self.ort_session.run(None, {input_name: blob})[0][0]
        else:
            self.net.setInput(blob)
            output = self.net.forward()[0]
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if self.is_onnx:
            styled = np.clip(output.transpose(1, 2, 0), 0, 255).astype(np.uint8)
        else:
            output[0] += 103.939
            output[1] += 116.779
            output[2] += 123.680
            styled_bgr = output.transpose(1, 2, 0)
            styled = cv2.cvtColor(np.clip(styled_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
        if styled.shape[:2] != original.shape[:2]:
            styled = cv2.resize(styled, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_CUBIC)

        strength = float(np.clip(strength, 0.0, 1.0))
        blended = cv2.addWeighted(styled, strength, original, 1.0 - strength, 0)
        if content_preserve > 0 and content_levels > 0:
            blended = inject_content_features(blended, original, content_preserve, content_levels)
        if spatial_mask is not None:
            mask_rgb = _as_rgb(spatial_mask)
            mask = cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2GRAY)
            mask = cv2.resize(mask, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LINEAR)
            mask = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3)[..., None]
            blended = np.clip(blended * mask + original * (1.0 - mask), 0, 255).astype(np.uint8)
        mode = temporal_mode or ("ema" if temporal_smoothing else "none")
        if mode not in {"none", "ema", "flow"}:
            raise ValueError("temporal_mode must be one of: none, ema, flow")
        if mode != "none":
            blended = self._apply_temporal_consistency(blended, original, mode)
        self.previous_frame = blended.copy()
        self.previous_source_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
        gpu_memory, gpu_memory_scope = _gpu_memory_mb()
        return StyleResult(
            original,
            blended,
            elapsed_ms,
            gpu_memory,
            self.model_name,
            self.inference_backend,
            gpu_memory_scope,
        )

    def _apply_temporal_consistency(
        self, current: np.ndarray, current_source: np.ndarray, mode: str
    ) -> np.ndarray:
        if self.previous_frame is None:
            return current
        previous = self.previous_frame
        if previous.shape != current.shape:
            previous = cv2.resize(previous, (current.shape[1], current.shape[0]))
        if mode == "ema" or self.previous_source_gray is None:
            return cv2.addWeighted(current, 1.0 - self.temporal_alpha, previous, self.temporal_alpha, 0)

        gray = cv2.cvtColor(current_source, cv2.COLOR_RGB2GRAY)
        previous_gray = self.previous_source_gray
        if previous_gray.shape != gray.shape:
            previous_gray = cv2.resize(previous_gray, (gray.shape[1], gray.shape[0]))
        flow = cv2.calcOpticalFlowFarneback(
            previous_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        grid_x, grid_y = np.meshgrid(
            np.arange(gray.shape[1], dtype=np.float32), np.arange(gray.shape[0], dtype=np.float32)
        )
        warped = cv2.remap(
            previous,
            grid_x - flow[..., 0],
            grid_y - flow[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        return cv2.addWeighted(current, 1.0 - self.temporal_alpha, warped, self.temporal_alpha, 0)

    def process_folder(
        self,
        input_dir: Path,
        output_dir: Path,
        strength: float = 1.0,
        content_preserve: float = 0.15,
        content_levels: int = 2,
        reference: np.ndarray | Image.Image | str | Path | None = None,
        secondary_engine: FastStyleTransfer | None = None,
        spatial_mask: np.ndarray | Image.Image | str | Path | None = None,
    ) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.warmup()
        if secondary_engine is not None:
            secondary_engine.warmup()
        records = []
        for source in sorted(input_dir.iterdir()):
            if source.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                continue
            result = self.transfer(
                source,
                strength=strength,
                content_preserve=content_preserve,
                content_levels=content_levels,
            )
            if secondary_engine is not None and spatial_mask is not None:
                secondary = secondary_engine.transfer(
                    source,
                    strength=strength,
                    content_preserve=content_preserve,
                    content_levels=content_levels,
                )
                result.styled_rgb = blend_spatial_styles(result.styled_rgb, secondary.styled_rgb, spatial_mask)
            destination = output_dir / f"{source.stem}_{self.model_name}.png"
            Image.fromarray(result.styled_rgb).save(destination)
            records.append(
                {
                    "source": str(source.resolve()),
                    "output": str(destination.resolve()),
                    "elapsed_ms": result.elapsed_ms,
                    "gpu_memory_mb": result.gpu_memory_mb,
                    "gpu_memory_scope": result.gpu_memory_scope,
                    "inference_backend": result.inference_backend,
                    "primary_style": self.model_name,
                    "secondary_style": secondary_engine.model_name if secondary_engine else None,
                }
            )
        grid = output_dir / "comparison_grid.png"
        if records:
            create_style_comparison_grid(records, grid, reference=reference)
        manifest = output_dir / "style_manifest.json"
        elapsed_values = [float(item["elapsed_ms"]) for item in records]
        atomic_write_json(
            manifest,
            {
                "model": self.model_name,
                "backend": self.inference_backend,
                "warmup_ms": self.warmup_ms,
                "strength": strength,
                "content_preserve": content_preserve,
                "content_levels": content_levels,
                "spatial_multi_style": secondary_engine is not None and spatial_mask is not None,
                "comparison_grid": str(grid.resolve()) if grid.is_file() else None,
                "count": len(records),
                "mean_elapsed_ms": float(np.mean(elapsed_values)) if records else 0.0,
                "median_elapsed_ms": float(np.median(elapsed_values)) if records else 0.0,
                "p95_elapsed_ms": float(np.percentile(elapsed_values, 95)) if records else 0.0,
                "min_elapsed_ms": min(elapsed_values, default=0.0),
                "max_elapsed_ms": max(elapsed_values, default=0.0),
                "peak_gpu_memory_mb": max((item["gpu_memory_mb"] for item in records), default=0.0),
                "gpu_memory_scope": records[0]["gpu_memory_scope"] if records else "unavailable",
                "records": records,
            },
        )
        return manifest

    def webcam(
        self,
        camera: int = 0,
        strength: float = 1.0,
        content_preserve: float = 0.15,
        content_levels: int = 2,
        temporal_mode: str = "flow",
        reference: np.ndarray | Image.Image | str | Path | None = None,
    ) -> None:
        capture = cv2.VideoCapture(camera)
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open camera {camera}")
        self.reset_temporal_state()
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = self.transfer(
                    rgb,
                    strength=strength,
                    content_preserve=content_preserve,
                    content_levels=content_levels,
                    temporal_mode=temporal_mode,
                    max_side=640,
                )
                preview = (
                    style_triptych(rgb, reference, result.styled_rgb)
                    if reference is not None
                    else np.concatenate([rgb, result.styled_rgb], axis=1)
                )
                label = f"{result.elapsed_ms:.1f} ms/frame | GPU {result.gpu_memory_mb:.0f} MB | {temporal_mode}"
                cv2.putText(preview, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.imshow("Original | Style reference | Result (Q/ESC to exit)", cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
        finally:
            capture.release()
            cv2.destroyAllWindows()


def style_triptych(
    original: np.ndarray | Image.Image | str | Path,
    reference: np.ndarray | Image.Image | str | Path,
    styled: np.ndarray | Image.Image | str | Path,
) -> np.ndarray:
    images = tuple(_as_rgb(image) for image in (original, reference, styled))
    height = max(image.shape[0] for image in images)
    panels = [
        cv2.resize(image, (round(image.shape[1] * height / image.shape[0]), height)) for image in images
    ]
    return np.concatenate(panels, axis=1)


def inject_content_features(
    styled: np.ndarray | Image.Image,
    original: np.ndarray | Image.Image,
    amount: float,
    levels: int,
) -> np.ndarray:
    """Inject original multi-scale detail bands at selectable reconstruction levels.

    Feed-forward ONNX models do not expose decoder internals through OpenCV DNN, so
    this performs the equivalent controllable skip injection in a Laplacian
    reconstruction pyramid. Level 1 preserves fine edges; higher levels also
    restore progressively coarser structure.
    """
    result = _as_rgb(styled).astype(np.float32)
    source = _as_rgb(original).astype(np.float32)
    amount = float(np.clip(amount, 0.0, 1.0))
    levels = int(np.clip(levels, 0, 5))
    if amount == 0.0 or levels == 0:
        return result.astype(np.uint8)
    previous = source
    for level in range(levels):
        sigma = float(2**level)
        low = cv2.GaussianBlur(source, (0, 0), sigmaX=sigma, sigmaY=sigma)
        detail = previous - low
        result += amount * detail
        previous = low
    return np.clip(result, 0, 255).astype(np.uint8)


def blend_spatial_styles(
    primary: np.ndarray | Image.Image | str | Path,
    secondary: np.ndarray | Image.Image | str | Path,
    spatial_mask: np.ndarray | Image.Image | str | Path,
    feather_sigma: float = 3.0,
) -> np.ndarray:
    """Apply primary style to white mask regions and secondary style elsewhere."""
    first = _as_rgb(primary)
    second = _as_rgb(secondary)
    if second.shape[:2] != first.shape[:2]:
        second = cv2.resize(second, (first.shape[1], first.shape[0]), interpolation=cv2.INTER_CUBIC)
    mask_rgb = _as_rgb(spatial_mask)
    mask = cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2GRAY)
    mask = cv2.resize(mask, (first.shape[1], first.shape[0]), interpolation=cv2.INTER_LINEAR)
    mask = mask.astype(np.float32) / 255.0
    if feather_sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), feather_sigma)
    weight = mask[..., None]
    return np.clip(first * weight + second * (1.0 - weight), 0, 255).astype(np.uint8)


def create_style_comparison_grid(
    records: list[dict[str, object]],
    output_path: Path,
    reference: np.ndarray | Image.Image | str | Path | None = None,
    max_items: int = 12,
    panel_size: tuple[int, int] = (256, 192),
) -> Path:
    """Save an annotated original/reference/result grid for batch presentation."""
    rows: list[np.ndarray] = []
    reference_rgb = _as_rgb(reference) if reference is not None else None
    for record in records[:max_items]:
        original = _as_rgb(str(record["source"]))
        styled = _as_rgb(str(record["output"]))
        panels = [("Original", original)]
        if reference_rgb is not None:
            panels.append(("Style reference", reference_rgb))
        panels.append(("Result", styled))
        rendered = []
        for title, image in panels:
            panel = cv2.resize(image, panel_size, interpolation=cv2.INTER_AREA)
            panel = cv2.copyMakeBorder(panel, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(32, 33, 36))
            cv2.putText(panel, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
            rendered.append(panel)
        rows.append(np.concatenate(rendered, axis=1))
    if not rows:
        raise ValueError("No style-transfer records available for comparison grid")
    grid = np.concatenate(rows, axis=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(output_path)
    return output_path


def _as_rgb(value: np.ndarray | Image.Image | str | Path) -> np.ndarray:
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


def _gpu_memory_mb() -> tuple[float, str]:
    """Report this process' NVIDIA allocation without importing PyTorch."""
    try:
        import pynvml

        pynvml.nvmlInit()
        current_pid = os.getpid()
        process_used = 0
        device_used = 0
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            device_used += int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
            processes = []
            for getter_name in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
                getter = getattr(pynvml, getter_name, None)
                if getter:
                    try:
                        processes.extend(getter(handle))
                    except pynvml.NVMLError:
                        pass
            for process in processes:
                value = getattr(process, "usedGpuMemory", None)
                if process.pid == current_pid and isinstance(value, int) and value > 0:
                    process_used += value
        pynvml.nvmlShutdown()
        if process_used > 0:
            return process_used / (1024**2), "current process"
        return device_used / (1024**2), "whole GPU (WDDM fallback)"
    except Exception:
        return 0.0, "unavailable"
