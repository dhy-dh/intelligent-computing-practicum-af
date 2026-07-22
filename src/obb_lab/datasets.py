from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import yaml

from .geometry import xml_obb_to_polygon, yolo_obb_line


LOGGER = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
DOTA_NAMES = [
    "plane",
    "ship",
    "storage-tank",
    "baseball-diamond",
    "tennis-court",
    "basketball-court",
    "ground-track-field",
    "harbor",
    "bridge",
    "large-vehicle",
    "small-vehicle",
    "helicopter",
    "roundabout",
    "soccer-ball-field",
    "swimming-pool",
]


def safe_extract_zip(archive_path: Path, destination: Path) -> None:
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if destination != target and destination not in target.parents:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        archive.extractall(destination)


def write_dataset_yaml(path: Path, dataset_root: Path, names: list[str]) -> Path:
    payload = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test" if (dataset_root / "images/test").exists() else None,
        "names": {index: name for index, name in enumerate(names)},
    }
    payload = {key: value for key, value in payload.items() if value is not None}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _find_dataset_root(destination: Path, expected_name: str) -> Path:
    direct = destination / expected_name
    if direct.exists():
        return direct
    candidates = [path for path in destination.iterdir() if path.is_dir() and (path / "images").exists()]
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"Could not identify extracted dataset root under {destination}")


def prepare_dota_archive(source: Path, destination: Path, variant: str) -> Path:
    """Extract Ultralytics DOTA8 or DOTA-v1 archive and write a stable dataset YAML."""
    variant = variant.lower()
    if variant not in {"dota8", "dotav1"}:
        raise ValueError("variant must be 'dota8' or 'dotav1'")
    destination.mkdir(parents=True, exist_ok=True)
    expected_root = "dota8" if variant == "dota8" else "DOTAv1"
    root = destination / expected_root
    if not root.exists():
        safe_extract_zip(source, destination)
    root = _find_dataset_root(destination, expected_root)
    repair = _clip_dota_labels(root)
    (destination / "label_boundary_repair.json").write_text(
        json.dumps(repair, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    yaml_path = write_dataset_yaml(destination / "data.yaml", root, DOTA_NAMES)
    validate_dataset_yaml(yaml_path)
    write_manifest(root, yaml_path)
    return yaml_path


def _clip_dota_labels(dataset_root: Path) -> dict[str, int | str]:
    """Clip official tile-edge polygons and record every repair.

    DOTA tiles intentionally retain objects cut by a patch boundary, so a few
    official normalized corner coordinates can be slightly negative or above
    one. Ultralytics clips them internally; doing it once here produces a
    standards-compliant YOLO OBB dataset without modifying the source archive.
    """
    repaired_files = repaired_lines = repaired_coordinates = 0
    for label_path in sorted(dataset_root.glob("labels/*/*.txt")):
        output_lines = []
        file_changed = False
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 9:
                output_lines.append(line)
                continue
            coordinates = [float(value) for value in fields[1:]]
            clipped = [max(0.0, min(1.0, value)) for value in coordinates]
            changed = sum(abs(before - after) > 1e-12 for before, after in zip(coordinates, clipped))
            if changed:
                repaired_coordinates += changed
                repaired_lines += 1
                file_changed = True
                line = f"{fields[0]} " + " ".join(f"{value:.8f}" for value in clipped)
            output_lines.append(line)
        if file_changed:
            label_path.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
            repaired_files += 1
    return {
        "policy": "clip normalized DOTA OBB tile-edge coordinates to [0,1]",
        "repaired_files": repaired_files,
        "repaired_lines": repaired_lines,
        "repaired_coordinates": repaired_coordinates,
    }


def _hardlink_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _read_split(path: Path) -> list[str]:
    return [Path(line.strip()).stem for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _convert_hrsc_annotation(xml_path: Path, image_path: Path) -> list[str]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    height, width = image.shape[:2]
    root = ET.parse(xml_path).getroot()
    labels = []
    for obj in root.findall("./HRSC_Objects/HRSC_Object"):
        polygon = xml_obb_to_polygon(
            float(obj.findtext("mbox_cx")),
            float(obj.findtext("mbox_cy")),
            float(obj.findtext("mbox_w")),
            float(obj.findtext("mbox_h")),
            float(obj.findtext("mbox_ang")),
        )
        labels.append(yolo_obb_line(0, polygon, width, height))
    return labels


def prepare_hrsc_directory(source_root: Path, destination: Path) -> Path:
    """Convert an extracted HRSC2016 directory to Ultralytics YOLO OBB format."""
    source_root = source_root.resolve()
    if (source_root / "HRSC2016").exists():
        source_root = source_root / "HRSC2016"
    full = source_root / "FullDataSet"
    images_dir, annotations_dir = full / "AllImages", full / "Annotations"
    split_dir = source_root / "ImageSets"
    if not images_dir.exists() or not annotations_dir.exists() or not split_dir.exists():
        raise FileNotFoundError("Expected FullDataSet/AllImages, FullDataSet/Annotations and ImageSets")

    destination.mkdir(parents=True, exist_ok=True)
    split_names = {"train": "train.txt", "val": "val.txt", "test": "test.txt"}
    summary = {}
    for split, file_name in split_names.items():
        ids = _read_split(split_dir / file_name)
        converted_images = 0
        converted_objects = 0
        for image_id in ids:
            candidates = [images_dir / f"{image_id}{suffix}" for suffix in IMAGE_SUFFIXES]
            image_path = next((path for path in candidates if path.exists()), None)
            xml_path = annotations_dir / f"{image_id}.xml"
            if image_path is None or not xml_path.exists():
                raise FileNotFoundError(f"Missing HRSC image/XML pair for {image_id}")
            output_image = destination / "images" / split / image_path.name
            output_label = destination / "labels" / split / f"{image_id}.txt"
            _hardlink_or_copy(image_path, output_image)
            labels = _convert_hrsc_annotation(xml_path, image_path)
            output_label.parent.mkdir(parents=True, exist_ok=True)
            output_label.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
            converted_images += 1
            converted_objects += len(labels)
        summary[split] = {"images": converted_images, "objects": converted_objects}

    yaml_path = write_dataset_yaml(destination / "data.yaml", destination, ["ship"])
    validate_dataset_yaml(yaml_path)
    (destination / "conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_manifest(destination, yaml_path)
    return yaml_path


def extract_hrsc_course_archive(source: Path, destination: Path) -> Path:
    """Extract only HRSC2016 core data from the nested course ZIP and split RAR payload."""
    destination = destination.resolve()
    expected = destination / "HRSC2016"
    if (expected / "FullDataSet/AllImages").exists():
        return expected
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hrsc_extract_", dir=destination.parent) as temp_name:
        temp = Path(temp_name)
        outer_dir = temp / "outer"
        safe_extract_zip(source, outer_dir)
        inner_archives = list(outer_dir.glob("*.zip"))
        if len(inner_archives) != 1:
            raise ValueError("Expected exactly one inner ZIP in HRSC course archive")
        parts_dir = temp / "parts"
        with zipfile.ZipFile(inner_archives[0]) as archive:
            part_names = sorted(
                info.filename
                for info in archive.infolist()
                if Path(info.filename).name.lower().startswith("hrsc2016.part")
                and info.filename.lower().endswith(".rar")
            )
            if not part_names:
                raise ValueError("No HRSC2016.part*.rar files found")
            parts_dir.mkdir()
            for name in part_names:
                archive.extract(name, parts_dir)
        combined = temp / "HRSC2016_combined.rar"
        with combined.open("wb") as output:
            for name in part_names:
                with (parts_dir / name).open("rb") as source_part:
                    shutil.copyfileobj(source_part, output, length=8 * 1024 * 1024)
        command = [
            "tar",
            "-xf",
            str(combined),
            "-C",
            str(destination),
            "--include=HRSC2016/FullDataSet/AllImages/*",
            "--include=HRSC2016/FullDataSet/Annotations/*",
            "--include=HRSC2016/ImageSets/*",
        ]
        try:
            subprocess.run(command, check=True)
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            raise RuntimeError("A libarchive-compatible 'tar' executable is required to extract HRSC RAR") from error
    return expected


def validate_dataset_yaml(yaml_path: Path) -> dict:
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(payload["path"])
    counts = {}
    errors = []
    for split in ("train", "val", "test"):
        if split not in payload:
            continue
        image_dir = root / payload[split]
        label_dir = root / str(payload[split]).replace("images", "labels", 1)
        images = sorted(path for path in image_dir.glob("*.*") if path.suffix.lower() in IMAGE_SUFFIXES)
        objects = 0
        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                if split != "test":
                    errors.append(f"Missing label: {label_path}")
                continue
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 9:
                    errors.append(f"{label_path}:{line_number} has {len(fields)} fields")
                    continue
                coordinates = [float(value) for value in fields[1:]]
                if any(value < 0.0 or value > 1.0 for value in coordinates):
                    errors.append(f"{label_path}:{line_number} has coordinates outside [0,1]")
                objects += 1
        counts[split] = {"images": len(images), "objects": objects}
    if errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(errors[:30]))
    return counts


def write_manifest(dataset_root: Path, yaml_path: Path) -> Path:
    counts = validate_dataset_yaml(yaml_path)
    classes = Counter()
    for label_path in dataset_root.glob("labels/*/*.txt"):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                classes[int(float(line.split()[0]))] += 1
    manifest = {"dataset_yaml": str(yaml_path.resolve()), "splits": counts, "class_objects": dict(classes)}
    output = dataset_root / "manifest.json"
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return output
