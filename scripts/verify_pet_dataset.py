from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def verify(data_root: Path) -> dict[str, Any]:
    data_root = data_root.resolve()
    manifest_path = data_root / "manifest.jsonl"
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line]
    errors: list[str] = []
    split_counts: Counter[str] = Counter()
    breeds: set[str] = set()
    identifiers: set[str] = set()
    image_bytes = 0
    mask_bytes = 0
    empty_trimap_ids: set[str] = set()

    for index, record in enumerate(records, start=1):
        identifier = str(record["id"])
        if identifier in identifiers:
            errors.append(f"line {index}: duplicate id {identifier}")
        identifiers.add(identifier)
        split = str(record["split"])
        split_counts[split] += 1
        breeds.add(str(record["breed"]))
        for kind in ("image", "mask"):
            path = Path(record[kind])
            if not _inside(path, data_root):
                errors.append(f"line {index}: {kind} escapes data root: {path}")
                continue
            if not path.is_file():
                errors.append(f"line {index}: missing {kind}: {path}")
                continue
            actual_hash = _sha256(path)
            if actual_hash != record[f"{kind}_sha256"]:
                errors.append(f"line {index}: {kind} SHA-256 mismatch: {path}")
            if kind == "image":
                image_bytes += path.stat().st_size
                with Image.open(path) as image:
                    if image.size != (int(record["width"]), int(record["height"])):
                        errors.append(f"line {index}: image dimensions changed: {path}")
                    image.verify()
            else:
                mask_bytes += path.stat().st_size
                with Image.open(path) as mask:
                    values = sorted(set(mask.get_flattened_data()))
                    if not values or any(value not in {1, 2, 3} for value in values):
                        errors.append(f"line {index}: invalid trimap values {values}: {path}")
                    if 1 not in values:
                        empty_trimap_ids.add(identifier)

    expected_splits = {"train": 5913, "val": 1477}
    if dict(split_counts) != expected_splits:
        errors.append(f"split counts {dict(split_counts)} != {expected_splits}")
    if len(records) != 7390:
        errors.append(f"record count {len(records)} != 7390")
    if len(breeds) != 37:
        errors.append(f"breed count {len(breeds)} != 37")

    segmentation_path = data_root / "segmentation_manifest.jsonl"
    excluded_path = data_root / "segmentation_excluded.jsonl"
    segmentation_records = [
        json.loads(line)
        for line in segmentation_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    excluded_records = [
        json.loads(line) for line in excluded_path.read_text(encoding="utf-8").splitlines() if line
    ]
    segmentation_ids = {str(record["id"]) for record in segmentation_records}
    excluded_ids = {str(record["id"]) for record in excluded_records}
    if segmentation_ids & excluded_ids:
        errors.append("segmentation and excluded manifests overlap")
    if segmentation_ids | excluded_ids != identifiers:
        errors.append("segmentation and excluded manifests do not partition the full manifest")
    segmentation_splits = Counter(str(record["split"]) for record in segmentation_records)
    if dict(segmentation_splits) != {"train": 5867, "val": 1468}:
        errors.append(f"segmentation split counts are {dict(segmentation_splits)}")
    if len(segmentation_records) != 7335 or len(excluded_records) != 55:
        errors.append(
            f"segmentation usable/excluded counts are {len(segmentation_records)}/{len(excluded_records)}"
        )
    if not empty_trimap_ids <= excluded_ids:
        errors.append("one or more no-foreground trimaps were not excluded from segmentation")
    return {
        "dataset": "Oxford-IIIT Pet",
        "passed": not errors,
        "records": len(records),
        "unique_ids": len(identifiers),
        "splits": dict(split_counts),
        "breeds": len(breeds),
        "segmentation_usable": len(segmentation_records),
        "segmentation_excluded": len(excluded_records),
        "segmentation_splits": dict(segmentation_splits),
        "no_foreground_trimaps": len(empty_trimap_ids),
        "image_bytes": image_bytes,
        "mask_bytes": mask_bytes,
        "checks": [
            "manifest uniqueness",
            "path containment",
            "file existence",
            "image and mask SHA-256",
            "recorded image dimensions",
            "image decoder verification",
            "trimap values limited to 1/2/3",
            "official-list and no-foreground segmentation quarantine",
        ],
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify every prepared Oxford-IIIT Pet image and trimap")
    parser.add_argument("--data", type=Path, default=Path("data/processed/oxford_iiit_pet"))
    parser.add_argument("--output", type=Path, default=Path("runs/segmentation/oxford_pet_integrity.json"))
    args = parser.parse_args()
    result = verify(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
