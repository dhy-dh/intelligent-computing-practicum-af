from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image

from .reliability import atomic_write_json, sha256_file


CAT_BREEDS = frozenset(
    {
        "Abyssinian",
        "Bengal",
        "Birman",
        "Bombay",
        "British_Shorthair",
        "Egyptian_Mau",
        "Maine_Coon",
        "Persian",
        "Ragdoll",
        "Russian_Blue",
        "Siamese",
        "Sphynx",
    }
)
PET_SPECIES = ("cat", "dog")
PET_BASE_MODEL_URLS = {
    "cat": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/afhqcat.pkl",
    "dog": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/afhqdog.pkl",
}
PET_BASE_MODEL_SHA256 = {
    "cat": "f62fd750c51f649147ba355844833c0f2a37081f7c032194f52fd74a016c3a29",
    "dog": "f124ff3f23206052473a7212cbc1f4e095a73c231500411e9c3b81a11eac3662",
}


def _child_python_executable() -> str:
    """Use console Python for child scripts, even when the Qt app uses pythonw."""

    executable = Path(sys.executable)
    if os.name == "nt" and executable.name.casefold() == "pythonw.exe":
        console_executable = executable.with_name("python.exe")
        if console_executable.is_file():
            return str(console_executable)
    return str(executable)


def _subprocess_creation_flags() -> int:
    """Prevent short-lived child consoles from flashing over the desktop UI."""

    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0


@dataclass(slots=True)
class PetStyleGANConfig:
    species: str
    total_kimg: int = 50
    batch_size: int = 1
    snapshot_ticks: int = 5
    seed: int = 42
    workers: int = 1
    gamma: float = 2.0
    ada_target: float = 0.6
    freeze_discriminator_layers: int = 4
    mirror: bool = True
    metrics: str = "none"

    def validate(self) -> None:
        _validate_species(self.species)
        if self.total_kimg < 1:
            raise ValueError("total_kimg must be at least 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.snapshot_ticks < 1:
            raise ValueError("snapshot_ticks must be at least 1")
        if self.workers < 1:
            raise ValueError("workers must be at least 1")
        if self.gamma < 0:
            raise ValueError("gamma must be non-negative")
        if not 0 < self.ada_target < 1:
            raise ValueError("ada_target must be between 0 and 1")
        if self.freeze_discriminator_layers < 0:
            raise ValueError("freeze_discriminator_layers must be non-negative")


def prepare_oxford_pet_stylegan_dataset(
    manifest_path: Path,
    output_root: Path,
    *,
    resolution: int = 512,
    context_ratio: float = 0.18,
    stylegan_repo: Path = Path("third_party/stylegan2-ada-pytorch"),
) -> dict[str, Any]:
    """Create aligned cat/dog datasets and official StyleGAN2-ADA ZIP files.

    Oxford-IIIT Pet trimaps use value 1 for the pet foreground.  The trimap is
    used only to obtain a stable subject-centred crop; generated images remain
    ordinary RGB images.  The original image and mask hashes are retained in a
    JSONL provenance manifest for every derived sample.
    """

    manifest_path = Path(manifest_path)
    output_root = Path(output_root)
    stylegan_repo = Path(stylegan_repo)
    if resolution not in {256, 512}:
        raise ValueError("resolution must be 256 or 512")
    if not 0 <= context_ratio <= 1:
        raise ValueError("context_ratio must be between 0 and 1")
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    dataset_tool = stylegan_repo / "dataset_tool.py"
    if not dataset_tool.is_file():
        raise FileNotFoundError(f"StyleGAN2-ADA dataset tool not found: {dataset_tool}")

    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line]
    prepared: dict[str, list[dict[str, Any]]] = {species: [] for species in PET_SPECIES}
    failures: list[dict[str, str]] = []

    for source_record in records:
        breed = str(source_record["breed"])
        species = species_for_breed(breed)
        split = str(source_record.get("split", "train"))
        if split not in {"train", "val"}:
            continue
        image_path = Path(source_record["image"])
        mask_path = Path(source_record["mask"])
        try:
            output_path, crop_box, crop_strategy = _prepare_pet_image(
                image_path,
                mask_path,
                output_root / species / split / f"{source_record['id']}.png",
                resolution,
                context_ratio,
            )
        except Exception as exc:  # retain a machine-readable audit instead of hiding bad samples
            failures.append({"id": str(source_record.get("id", image_path.stem)), "error": str(exc)})
            continue
        prepared[species].append(
            {
                "id": source_record["id"],
                "species": species,
                "breed": breed,
                "split": split,
                "source_image": str(image_path.resolve()),
                "source_image_sha256": source_record.get("image_sha256") or sha256_file(image_path),
                "source_mask": str(mask_path.resolve()),
                "source_mask_sha256": source_record.get("mask_sha256") or sha256_file(mask_path),
                "foreground_crop_xyxy": crop_box,
                "crop_strategy": crop_strategy,
                "context_ratio": context_ratio,
                "resolution": resolution,
                "output_image": str(output_path.resolve()),
                "output_sha256": sha256_file(output_path),
            }
        )

    zip_paths: dict[str, str] = {}
    species_summaries: dict[str, Any] = {}
    for species in PET_SPECIES:
        species_root = output_root / species
        manifest_output = species_root / "provenance.jsonl"
        _atomic_write_jsonl(manifest_output, prepared[species])
        zip_path = species_root / f"oxford_{species}_{resolution}.zip"
        _build_stylegan_zip(dataset_tool, species_root / "train", zip_path, resolution)
        zip_paths[species] = str(zip_path.resolve())
        split_counts = {
            split: sum(record["split"] == split for record in prepared[species]) for split in ("train", "val")
        }
        species_summaries[species] = {
            "counts": split_counts,
            "breeds": sorted({record["breed"] for record in prepared[species]}),
            "training_zip": str(zip_path.resolve()),
            "training_zip_sha256": sha256_file(zip_path),
            "evaluation_directory": str((species_root / "val").resolve()),
            "provenance": str(manifest_output.resolve()),
        }

    summary: dict[str, Any] = {
        "dataset": "Oxford-IIIT Pet",
        "source_manifest": str(manifest_path.resolve()),
        "source_manifest_sha256": sha256_file(manifest_path),
        "resolution": resolution,
        "context_ratio": context_ratio,
        "stylegan_repository": _repository_identity(stylegan_repo),
        "species": species_summaries,
        "excluded": failures,
        "created_at": _utc_now(),
    }
    atomic_write_json(output_root / "dataset_summary.json", summary)
    if failures:
        _atomic_write_jsonl(output_root / "preparation_failures.jsonl", failures)
    return summary


def train_pet_stylegan(
    dataset_zip: Path,
    output_root: Path,
    base_model: Path,
    config: PetStyleGANConfig,
    *,
    stylegan_repo: Path = Path("third_party/stylegan2-ada-pytorch"),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fine-tune an official AFHQ network on one Oxford cat/dog subset."""

    config.validate()
    dataset_zip = Path(dataset_zip).resolve()
    output_root = Path(output_root).resolve()
    base_model = Path(base_model).resolve()
    stylegan_repo = Path(stylegan_repo).resolve()
    train_script = stylegan_repo / "train.py"
    for required in (dataset_zip, base_model, train_script):
        if not required.is_file():
            raise FileNotFoundError(required)
    base_hash = sha256_file(base_model)
    if base_model.name.casefold() == f"afhq{config.species}.pkl":
        verify_pet_base_model(base_model, config.species, actual_hash=base_hash)

    output_root.mkdir(parents=True, exist_ok=True)
    before = {path.resolve() for path in output_root.iterdir() if path.is_dir()}
    command = [
        _child_python_executable(),
        str(train_script),
        "--outdir",
        str(output_root),
        "--data",
        str(dataset_zip),
        "--gpus",
        "1",
        "--cfg",
        # Match the published AFHQ 512 network topology so every compatible
        # pretrained tensor is transferred before fine-tuning.
        "paper512",
        "--resume",
        str(base_model),
        "--kimg",
        str(config.total_kimg),
        "--batch",
        str(config.batch_size),
        "--gamma",
        str(config.gamma),
        "--aug",
        "ada",
        "--target",
        str(config.ada_target),
        "--augpipe",
        "color",
        "--mirror",
        str(config.mirror).lower(),
        "--freezed",
        str(config.freeze_discriminator_layers),
        "--snap",
        str(config.snapshot_ticks),
        "--metrics",
        config.metrics,
        "--workers",
        str(config.workers),
        "--seed",
        str(config.seed),
    ]
    if dry_run:
        command.append("--dry-run")

    started = time.perf_counter()
    log_path = output_root / f"launch_{config.species}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    process_performance = _run_logged(command, cwd=stylegan_repo, log_path=log_path)
    elapsed = time.perf_counter() - started
    if dry_run:
        return {"dry_run": True, "command": command, "log": str(log_path), "elapsed_seconds": elapsed}

    created = sorted(
        (path.resolve() for path in output_root.iterdir() if path.is_dir() and path.resolve() not in before),
        key=lambda path: path.stat().st_mtime,
    )
    run_dir = created[-1] if created else _latest_run_directory(output_root)
    checkpoint = latest_stylegan_checkpoint(run_dir)
    provenance = {
        "operation": "transfer_learning",
        "model_family": "StyleGAN2-ADA",
        "species": config.species,
        "base_model": str(base_model),
        "base_model_sha256": base_hash,
        "base_model_origin": PET_BASE_MODEL_URLS[config.species],
        "dataset_zip": str(dataset_zip),
        "dataset_zip_sha256": sha256_file(dataset_zip),
        "fine_tuned_checkpoint": str(checkpoint),
        "fine_tuned_checkpoint_sha256": sha256_file(checkpoint),
        "configuration": asdict(config),
        "command": command,
        "stylegan_repository": _repository_identity(stylegan_repo),
        "runtime": _runtime_identity(),
        "elapsed_seconds": elapsed,
        "process_performance": process_performance,
        "completed_at": _utc_now(),
        "log": str(log_path.resolve()),
    }
    atomic_write_json(run_dir / "fine_tune_provenance.json", provenance)
    return provenance


def generate_pet_images(
    checkpoint: Path,
    output_dir: Path,
    *,
    species: str,
    count: int = 64,
    seed: int = 0,
    truncation_psi: float = 0.7,
    noise_mode: str = "const",
    stylegan_repo: Path = Path("third_party/stylegan2-ada-pytorch"),
) -> Path:
    """Generate a numbered batch and write per-image industrial provenance."""

    _validate_species(species)
    if count < 1:
        raise ValueError("count must be at least 1")
    if noise_mode not in {"const", "random", "none"}:
        raise ValueError("noise_mode must be const, random or none")
    checkpoint = Path(checkpoint).resolve()
    output_dir = Path(output_dir).resolve()
    stylegan_repo = Path(stylegan_repo).resolve()
    generate_script = stylegan_repo / "generate.py"
    for required in (checkpoint, generate_script):
        if not required.is_file():
            raise FileNotFoundError(required)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_indices = [
        int(path.stem.removeprefix("generated_"))
        for path in output_dir.glob("generated_*.png")
        if path.stem.removeprefix("generated_").isdigit()
    ]
    output_offset = max(existing_indices, default=-1) + 1
    seeds = list(range(seed, seed + count))
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with tempfile.TemporaryDirectory(prefix="stylegan_generate_", dir=output_dir) as temporary:
        temporary_dir = Path(temporary)
        command = [
            _child_python_executable(),
            str(generate_script),
            "--outdir",
            str(temporary_dir),
            "--network",
            str(checkpoint),
            "--seeds",
            f"{seeds[0]}-{seeds[-1]}",
            "--trunc",
            str(truncation_psi),
            "--noise-mode",
            noise_mode,
        ]
        log_path = output_dir / f"generation_{batch_id}.log"
        started = time.perf_counter()
        process_performance = _run_logged(command, cwd=stylegan_repo, log_path=log_path)
        elapsed = time.perf_counter() - started
        checkpoint_hash = sha256_file(checkpoint)
        training_lineage = build_pet_model_lineage(
            checkpoint,
            species=species,
            checkpoint_hash=checkpoint_hash,
        )
        repository_identity = _repository_identity(stylegan_repo)
        runtime_identity = _runtime_identity()
        records: list[dict[str, Any]] = []
        for index, generated_seed in enumerate(seeds):
            source = temporary_dir / f"seed{generated_seed:04d}.png"
            if not source.is_file():
                raise RuntimeError(f"StyleGAN did not produce expected image: {source}")
            destination = output_dir / f"generated_{output_offset + index:05d}.png"
            shutil.move(str(source), str(destination))
            records.append(
                {
                    "output": str(destination.resolve()),
                    "output_sha256": sha256_file(destination),
                    "batch_id": batch_id,
                    "sample_index": output_offset + index,
                    "seed": generated_seed,
                    "condition": {"species": species},
                    "model": {
                        "family": "StyleGAN2-ADA",
                        "checkpoint": str(checkpoint),
                        "checkpoint_sha256": checkpoint_hash,
                        "repository": repository_identity,
                        "training_lineage": training_lineage,
                    },
                    "generation_parameters": {
                        "truncation_psi": truncation_psi,
                        "noise_mode": noise_mode,
                    },
                    "runtime": runtime_identity,
                    "performance": {
                        **process_performance,
                        "milliseconds_per_image": elapsed * 1000.0 / count,
                        "measurement": "generation subprocess wall time and NVML peak sampling",
                    },
                    "postprocess_chain": ["StyleGAN G_ema forward", "[-1,1] to uint8 RGB", "PNG encoding"],
                    "batch_elapsed_seconds": elapsed,
                    "generated_at": _utc_now(),
                }
            )

    metadata_path = output_dir / "generation_metadata.jsonl"
    previous = _read_jsonl(metadata_path)
    _atomic_write_jsonl(metadata_path, previous + records)
    atomic_write_json(
        output_dir / f"batch_{batch_id}.json",
        {
            "batch_id": batch_id,
            "species": species,
            "count": count,
            "seed_range": [seeds[0], seeds[-1]],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_hash,
            "truncation_psi": truncation_psi,
            "noise_mode": noise_mode,
            "elapsed_seconds": elapsed,
            "milliseconds_per_image": elapsed * 1000 / count,
            **process_performance,
            "runtime": _runtime_identity(),
            "log": str(log_path.resolve()),
        },
    )
    return metadata_path


def build_pet_model_lineage(
    checkpoint: Path,
    *,
    species: str,
    checkpoint_hash: str | None = None,
) -> dict[str, Any]:
    """Resolve a generated image's checkpoint back to its online base and local data."""

    _validate_species(species)
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    actual_hash = checkpoint_hash or sha256_file(checkpoint)
    provenance_path = checkpoint.parent / "fine_tune_provenance.json"
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        recorded_hash = provenance.get("fine_tuned_checkpoint_sha256")
        if recorded_hash != actual_hash:
            raise ValueError(
                f"Fine-tune provenance hash mismatch for {checkpoint}: "
                f"expected {recorded_hash}, got {actual_hash}"
            )
        return {
            "operation": provenance.get("operation", "transfer_learning"),
            "fine_tune_provenance": str(provenance_path.resolve()),
            "fine_tune_provenance_sha256": sha256_file(provenance_path),
            "online_base_model": provenance.get("base_model"),
            "online_base_model_origin": provenance.get("base_model_origin"),
            "online_base_model_sha256": provenance.get("base_model_sha256"),
            "local_training_dataset": provenance.get("dataset_zip"),
            "local_training_dataset_sha256": provenance.get("dataset_zip_sha256"),
            "configuration": provenance.get("configuration"),
            "stylegan_repository": provenance.get("stylegan_repository"),
            "training_completed_at": provenance.get("completed_at"),
        }

    official_name = f"afhq{species}.pkl"
    return {
        "operation": "online_pretrained_inference",
        "online_base_model": str(checkpoint),
        "online_base_model_origin": PET_BASE_MODEL_URLS[species]
        if checkpoint.name.casefold() == official_name
        else None,
        "online_base_model_sha256": actual_hash,
        "verified_official_base": (
            checkpoint.name.casefold() == official_name
            and actual_hash == PET_BASE_MODEL_SHA256[species]
        ),
    }


def latest_stylegan_checkpoint(run_root: Path) -> Path:
    run_root = Path(run_root)
    candidates = sorted(run_root.rglob("network-snapshot-*.pkl"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No StyleGAN network snapshot found under {run_root}")
    return candidates[-1].resolve()


def species_for_breed(breed: str) -> str:
    return "cat" if breed in CAT_BREEDS else "dog"


def verify_pet_base_model(path: Path, species: str, *, actual_hash: str | None = None) -> dict[str, Any]:
    """Verify that a downloaded AFHQ pickle is the published NVIDIA artifact."""

    _validate_species(species)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = actual_hash or sha256_file(path)
    expected = PET_BASE_MODEL_SHA256[species]
    if digest.casefold() != expected:
        raise ValueError(
            f"AFHQ {species} weight hash mismatch: expected {expected}, got {digest}. "
            "The file may be incomplete or from a different model release."
        )
    return {
        "species": species,
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": digest,
        "expected_sha256": expected,
        "verified": True,
        "source": PET_BASE_MODEL_URLS[species],
    }


def _prepare_pet_image(
    image_path: Path,
    mask_path: Path,
    output_path: Path,
    resolution: int,
    context_ratio: float,
) -> tuple[Path, list[int], str]:
    with Image.open(image_path) as source_image:
        image = source_image.convert("RGB")
        width, height = image.size
        crop_box = [0, 0, width, height]
        crop_strategy = "full_image_fallback"
        try:
            with Image.open(mask_path) as mask_image:
                mask = np.asarray(mask_image.convert("L"))
            foreground_y, foreground_x = np.where(mask == 1)
            if foreground_x.size:
                x0, x1 = int(foreground_x.min()), int(foreground_x.max()) + 1
                y0, y1 = int(foreground_y.min()), int(foreground_y.max()) + 1
                margin_x = max(4, int(round((x1 - x0) * context_ratio)))
                margin_y = max(4, int(round((y1 - y0) * context_ratio)))
                crop_box = [
                    max(0, x0 - margin_x),
                    max(0, y0 - margin_y),
                    min(width, x1 + margin_x),
                    min(height, y1 + margin_y),
                ]
                crop_strategy = "trimap_foreground_bbox"
        except (FileNotFoundError, OSError):
            pass
        crop = image.crop(tuple(crop_box))
        target_side = max(crop.size)
        canvas = Image.new("RGB", (target_side, target_side), _edge_mean_color(crop))
        canvas.paste(crop, ((target_side - crop.width) // 2, (target_side - crop.height) // 2))
        prepared = canvas.resize((resolution, resolution), Image.Resampling.LANCZOS)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Pixel fidelity, not archive size, controls GAN quality.  Low PNG
        # compression keeps the image lossless while making full-dataset
        # preparation practical on Windows.
        prepared.save(output_path, format="PNG", compress_level=1)
    return output_path, crop_box, crop_strategy


def _edge_mean_color(image: Image.Image) -> tuple[int, int, int]:
    array = np.asarray(image.resize((32, 32)), dtype=np.float32)
    edge = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]], axis=0)
    return tuple(int(value) for value in np.clip(edge.mean(axis=0), 0, 255))


def _build_stylegan_zip(dataset_tool: Path, source_dir: Path, destination: Path, resolution: int) -> None:
    if not source_dir.is_dir() or not any(source_dir.glob("*.png")):
        raise ValueError(f"No prepared PNG images found in {source_dir}")
    # dataset_tool.py selects the output mode from the final suffix.  Keep
    # ``.zip`` as the suffix while the archive is being built; a name ending
    # in ``.zip.building`` is otherwise (silently) treated as a directory.
    temporary = destination.with_name(f"{destination.stem}.building{destination.suffix}")
    if temporary.exists():
        temporary.unlink()
    command = [
        _child_python_executable(),
        str(dataset_tool.resolve()),
        "--source",
        str(source_dir.resolve()),
        "--dest",
        str(temporary.resolve()),
        "--width",
        str(resolution),
        "--height",
        str(resolution),
    ]
    completed = subprocess.run(
        command,
        cwd=dataset_tool.parent,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_subprocess_creation_flags(),
    )
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        details = "\n".join(part.strip() for part in (completed.stdout, completed.stderr) if part.strip())
        if not details:
            details = "子进程没有返回错误文本"
        raise RuntimeError(
            f"StyleGAN 数据打包失败（退出码 {completed.returncode}）。\n"
            f"源目录：{source_dir}\n目标文件：{destination}\n{details[-4000:]}"
        )
    if not temporary.is_file():
        raise RuntimeError(f"StyleGAN dataset tool did not create {temporary}")
    temporary.replace(destination)


def _run_logged(command: list[str], *, cwd: Path, log_path: Path) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.setdefault("PYTHONUTF8", "1")
    # The workstation has a CUDA-enabled PyTorch wheel but no local CUDA/MSVC
    # toolchain.  Run NVIDIA's mathematically equivalent PyTorch reference
    # operators instead of repeatedly attempting to JIT-build custom kernels.
    environment.setdefault("STYLEGAN2_FORCE_REF_OPS", "1")
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=_subprocess_creation_flags(),
        )
        stop_monitor = threading.Event()
        monitor_stats: dict[str, int] = {
            "peak_process_bytes": 0,
            "peak_device_bytes": 0,
            "samples": 0,
        }
        monitor = threading.Thread(
            target=_monitor_gpu_process,
            args=(process.pid, stop_monitor, monitor_stats),
            daemon=True,
        )
        monitor.start()
        assert process.stdout is not None
        try:
            for line in process.stdout:
                log.write(line)
                if sys.stdout is not None:
                    print(line, end="", flush=True)
            return_code = process.wait()
        finally:
            stop_monitor.set()
            monitor.join(timeout=2.0)
    if return_code != 0:
        raise RuntimeError(f"Command failed with exit code {return_code}; see {log_path}")
    process_bytes = monitor_stats["peak_process_bytes"]
    device_bytes = monitor_stats["peak_device_bytes"]
    if process_bytes > 0:
        gpu_bytes = process_bytes
        scope = "generation subprocess"
    elif device_bytes > 0:
        gpu_bytes = device_bytes
        scope = "whole GPU (WDDM fallback)"
    else:
        gpu_bytes = 0
        scope = "unavailable"
    return {
        "gpu_peak_memory_mb": gpu_bytes / (1024**2),
        "gpu_memory_scope": scope,
        "gpu_monitor_samples": monitor_stats["samples"],
    }


def _monitor_gpu_process(
    process_id: int,
    stop_event: threading.Event,
    stats: dict[str, int],
) -> None:
    try:
        import pynvml

        pynvml.nvmlInit()
        handles = [
            pynvml.nvmlDeviceGetHandleByIndex(index)
            for index in range(pynvml.nvmlDeviceGetCount())
        ]
        while not stop_event.wait(0.05):
            process_used = 0
            device_used = 0
            for handle in handles:
                device_used += int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
                for getter_name in (
                    "nvmlDeviceGetComputeRunningProcesses",
                    "nvmlDeviceGetGraphicsRunningProcesses",
                ):
                    getter = getattr(pynvml, getter_name, None)
                    if getter is None:
                        continue
                    try:
                        processes = getter(handle)
                    except pynvml.NVMLError:
                        continue
                    for process in processes:
                        value = getattr(process, "usedGpuMemory", None)
                        if process.pid == process_id and isinstance(value, int) and 0 < value < 2**63:
                            process_used = max(process_used, value)
            stats["peak_process_bytes"] = max(stats["peak_process_bytes"], process_used)
            stats["peak_device_bytes"] = max(stats["peak_device_bytes"], device_used)
            stats["samples"] += 1
    except Exception:
        return
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _latest_run_directory(output_root: Path) -> Path:
    candidates = sorted((path for path in output_root.iterdir() if path.is_dir()), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No StyleGAN run directory found under {output_root}")
    return candidates[-1]


def _repository_identity(repository: Path) -> dict[str, str]:
    repository = Path(repository).resolve()
    commit = "unknown"
    try:
        commit = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            creationflags=_subprocess_creation_flags(),
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {"path": str(repository), "commit": commit, "upstream": "https://github.com/NVlabs/stylegan2-ada-pytorch"}


def _runtime_identity() -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": cuda_available,
        "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def _validate_species(species: str) -> None:
    if species not in PET_SPECIES:
        raise ValueError(f"species must be one of {PET_SPECIES}, got {species!r}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    return path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
