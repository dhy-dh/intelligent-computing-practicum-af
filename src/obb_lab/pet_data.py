from __future__ import annotations

import json
import os
import shutil
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import numpy as np
from PIL import Image

from .reliability import atomic_write_json, sha256_file


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def prepare_oxford_pet_dataset(
    image_archive: Path,
    annotation_archive: Path,
    output_root: Path,
) -> dict[str, object]:
    """Safely extract the local Oxford-IIIT Pet archives with a hashed manifest."""
    image_archive = Path(image_archive)
    annotation_archive = Path(annotation_archive)
    output_root = Path(output_root)
    if not image_archive.is_file() or not annotation_archive.is_file():
        raise FileNotFoundError("Oxford-IIIT Pet image or annotation archive is missing")

    records: dict[str, dict[str, object]] = {}
    with zipfile.ZipFile(image_archive) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            relative = _safe_archive_path(member.filename)
            if relative.suffix.lower() not in IMAGE_SUFFIXES or len(relative.parts) < 3:
                continue
            split, breed = relative.parts[0], relative.parts[1]
            if split not in {"train", "val"}:
                continue
            destination = output_root / "images" / split / relative.name
            with archive.open(member) as source:
                _atomic_copy(source, destination)
            with Image.open(destination) as image:
                width, height = image.size
                image.verify()
            records[relative.stem] = {
                "id": relative.stem,
                "breed": breed,
                "split": split,
                "image": str(destination.resolve()),
                "image_sha256": sha256_file(destination),
                "width": width,
                "height": height,
            }

    with tarfile.open(annotation_archive, "r:gz") as archive:
        list_member = next(
            (
                member
                for member in archive.getmembers()
                if member.isfile() and _safe_archive_path(member.name).name == "list.txt"
            ),
            None,
        )
        if list_member is not None:
            list_source = archive.extractfile(list_member)
            if list_source is None:
                raise ValueError("Oxford Pet annotations/list.txt could not be read")
            official_ids = {
                line.split()[0]
                for line in list_source.read().decode("utf-8").splitlines()
                if line and not line.startswith("#")
            }
        else:
            official_ids = set(records)
        for member in archive.getmembers():
            if not member.isfile():
                continue
            relative = _safe_archive_path(member.name)
            if "trimaps" not in relative.parts or relative.suffix.lower() != ".png":
                continue
            if relative.name.startswith("._") or relative.stem not in records:
                continue
            source = archive.extractfile(member)
            if source is None:
                continue
            split = str(records[relative.stem]["split"])
            destination = output_root / "masks" / split / relative.name
            with source:
                _atomic_copy(source, destination)
            with Image.open(destination) as mask_image:
                mask = np.asarray(mask_image.convert("L"))
            values = sorted(int(value) for value in np.unique(mask))
            if any(value not in {1, 2, 3} for value in values):
                raise ValueError(f"Unexpected trimap values in {destination}: {values}")
            records[relative.stem]["mask"] = str(destination.resolve())
            records[relative.stem]["mask_sha256"] = sha256_file(destination)
            records[relative.stem]["trimap_values"] = values

    missing_masks = sorted(record["id"] for record in records.values() if "mask" not in record)
    if missing_masks:
        raise ValueError(f"Missing trimaps for {len(missing_masks)} images; first={missing_masks[:5]}")

    ordered = sorted(records.values(), key=lambda item: (str(item["split"]), str(item["id"])))
    manifest_path = output_root / "manifest.jsonl"
    _atomic_jsonl(manifest_path, ordered)

    segmentation_records: list[dict[str, object]] = []
    excluded_records: list[dict[str, object]] = []
    for record in ordered:
        reasons = []
        if str(record["id"]) not in official_ids:
            reasons.append("not_listed_in_official_annotations_list")
        if 1 not in record["trimap_values"]:
            reasons.append("trimap_has_no_foreground_pixels")
        if reasons:
            excluded_records.append({**record, "segmentation_exclusion_reasons": reasons})
        else:
            segmentation_records.append(record)
    segmentation_manifest = output_root / "segmentation_manifest.jsonl"
    segmentation_excluded = output_root / "segmentation_excluded.jsonl"
    _atomic_jsonl(segmentation_manifest, segmentation_records)
    _atomic_jsonl(segmentation_excluded, excluded_records)

    split_counts = {
        split: sum(record["split"] == split for record in ordered) for split in ("train", "val")
    }
    breeds = sorted({str(record["breed"]) for record in ordered})
    segmentation_split_counts = {
        split: sum(record["split"] == split for record in segmentation_records)
        for split in ("train", "val")
    }
    exclusion_reasons: dict[str, int] = {}
    for record in excluded_records:
        for reason in record["segmentation_exclusion_reasons"]:
            exclusion_reasons[str(reason)] = exclusion_reasons.get(str(reason), 0) + 1
    summary: dict[str, object] = {
        "dataset": "Oxford-IIIT Pet",
        "images": len(ordered),
        "masks": len(ordered),
        "splits": split_counts,
        "breeds": len(breeds),
        "breed_names": breeds,
        "trimap_semantics": {"1": "foreground", "2": "background", "3": "not_classified"},
        "image_archive": str(image_archive.resolve()),
        "annotation_archive": str(annotation_archive.resolve()),
        "manifest": str(manifest_path.resolve()),
        "segmentation": {
            "usable_images": len(segmentation_records),
            "splits": segmentation_split_counts,
            "excluded_images": len(excluded_records),
            "exclusion_reasons": exclusion_reasons,
            "manifest": str(segmentation_manifest.resolve()),
            "excluded_manifest": str(segmentation_excluded.resolve()),
        },
        "style_transfer": {"usable_images": len(ordered), "splits": split_counts},
    }
    atomic_write_json(output_root / "dataset_summary.json", summary)
    return summary


def _safe_archive_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe archive path: {value}")
    return path


def _atomic_copy(source: BinaryIO, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + f".{os.getpid()}.tmp")
    with temporary.open("wb") as output:
        shutil.copyfileobj(source, output, length=1024 * 1024)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, destination)


def _atomic_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
