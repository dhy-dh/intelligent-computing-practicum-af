from __future__ import annotations

import hashlib
import itertools
import json
import math
import statistics
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OURS_ZIP = ROOT / "data/raw/task_c/hrsc2016/images.zip"
OURS_JSON = ROOT / "data/raw/task_c/hrsc2016/processed_LAE-1M_HRSC2016_train.json"
NEW_ROOT = ROOT / "tmp/hrsc_compare/core/HRSC2016"
NEW_IMAGES = NEW_ROOT / "FullDataSet/AllImages"
NEW_ANNOTATIONS = NEW_ROOT / "FullDataSet/Annotations"
NEW_SPLITS = NEW_ROOT / "ImageSets"


def sha256_stream(stream) -> str:
    digest = hashlib.sha256()
    while chunk := stream.read(8 * 1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def compare_images() -> dict:
    new_files = {path.name: path for path in NEW_IMAGES.glob("*.bmp")}
    equal = []
    different = []
    only_ours = []

    with zipfile.ZipFile(OURS_ZIP) as archive:
        ours = {
            Path(info.filename).name: info
            for info in archive.infolist()
            if info.filename.startswith("images/") and info.filename.lower().endswith(".bmp")
        }
        for name in sorted(ours):
            if name not in new_files:
                only_ours.append(name)
                continue
            with archive.open(ours[name]) as ours_stream, new_files[name].open("rb") as new_stream:
                ours_hash = sha256_stream(ours_stream)
                new_hash = sha256_stream(new_stream)
            if ours_hash == new_hash:
                equal.append(name)
            else:
                different.append(
                    {"name": name, "ours_sha256": ours_hash, "new_sha256": new_hash}
                )

    only_new = sorted(set(new_files) - set(ours))
    return {
        "ours_count": len(ours),
        "new_count": len(new_files),
        "byte_identical_count": len(equal),
        "different_count": len(different),
        "only_ours_count": len(only_ours),
        "only_new_count": len(only_new),
        "different_sample": different[:10],
        "only_ours_sample": only_ours[:10],
        "only_new_sample": only_new[:10],
    }


def xml_objects(path: Path) -> list[dict]:
    root = ET.parse(path).getroot()
    result = []
    for obj in root.findall("./HRSC_Objects/HRSC_Object"):
        result.append(
            {
                "cx": float(obj.findtext("mbox_cx")),
                "cy": float(obj.findtext("mbox_cy")),
                "w": float(obj.findtext("mbox_w")),
                "h": float(obj.findtext("mbox_h")),
                "angle": float(obj.findtext("mbox_ang")),
            }
        )
    return result


def object_polygon(obj: dict) -> list[tuple[float, float]]:
    cx, cy = obj["cx"], obj["cy"]
    half_w, half_h = obj["w"] / 2.0, obj["h"] / 2.0
    cos_a, sin_a = math.cos(obj["angle"]), math.sin(obj["angle"])
    ux, uy = half_w * cos_a, half_w * sin_a
    vx, vy = -half_h * sin_a, half_h * cos_a
    return [
        (cx - ux - vx, cy - uy - vy),
        (cx + ux - vx, cy + uy - vy),
        (cx + ux + vx, cy + uy + vy),
        (cx - ux + vx, cy - uy + vy),
    ]


def polygon_distance(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    return min(
        max(math.dist(a[index], b[other]) for index, other in enumerate(order))
        for order in itertools.permutations(range(4))
    )


def normalized_id(value: str) -> str:
    return Path(value.strip()).stem


def compare_annotations() -> dict:
    data = json.loads(OURS_JSON.read_text(encoding="utf-8"))
    images_by_id = {image["id"]: image for image in data["images"]}
    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in data["annotations"]:
        anns_by_image[annotation["image_id"]].append(annotation)

    xml_paths = {
        path.stem: path
        for path in NEW_ANNOTATIONS.glob("*.xml")
        if path.stem.isdigit() and not path.name.endswith(".xml~")
    }
    all_xml_object_counts = {image_id: len(xml_objects(path)) for image_id, path in xml_paths.items()}

    missing_xml = []
    object_count_mismatches = []
    distances = []
    unmatched_json_boxes = []
    compared_boxes = 0

    for image_id, image in images_by_id.items():
        file_id = normalized_id(image["file_name"])
        xml_path = xml_paths.get(file_id)
        if xml_path is None:
            missing_xml.append(file_id)
            continue

        json_boxes = anns_by_image.get(image_id, [])
        xml_boxes = [object_polygon(obj) for obj in xml_objects(xml_path)]
        if len(json_boxes) != len(xml_boxes):
            object_count_mismatches.append(
                {"image": file_id, "json": len(json_boxes), "xml": len(xml_boxes)}
            )

        remaining = set(range(len(xml_boxes)))
        for annotation in json_boxes:
            values = annotation["segmentation"][0]
            json_polygon = list(zip(values[0::2], values[1::2]))
            if not remaining:
                unmatched_json_boxes.append({"image": file_id, "reason": "no XML box left"})
                continue
            best_index, best_distance = min(
                ((index, polygon_distance(json_polygon, xml_boxes[index])) for index in remaining),
                key=lambda item: item[1],
            )
            remaining.remove(best_index)
            compared_boxes += 1
            distances.append(best_distance)
            if best_distance > 2.0:
                unmatched_json_boxes.append(
                    {"image": file_id, "max_vertex_error_px": round(best_distance, 4)}
                )

    split_members = {}
    json_ids = {normalized_id(image["file_name"]) for image in data["images"]}
    for name in ("train.txt", "val.txt", "test.txt", "trainval.txt"):
        path = NEW_SPLITS / name
        members = {normalized_id(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
        split_members[name] = {
            "count": len(members),
            "json_overlap": len(json_ids & members),
            "json_only": len(json_ids - members),
        }

    distance_summary = None
    if distances:
        distance_summary = {
            "min_px": min(distances),
            "median_px": statistics.median(distances),
            "max_px": max(distances),
            "within_2px": sum(value <= 2.0 for value in distances),
        }

    return {
        "new_xml_images": len(xml_paths),
        "new_xml_images_with_objects": sum(count > 0 for count in all_xml_object_counts.values()),
        "new_xml_total_objects": sum(all_xml_object_counts.values()),
        "new_xml_object_count_histogram": dict(sorted(Counter(all_xml_object_counts.values()).items())),
        "ours_json_images": len(data["images"]),
        "ours_json_boxes": len(data["annotations"]),
        "missing_xml_count": len(missing_xml),
        "missing_xml_sample": missing_xml[:10],
        "object_count_mismatch_count": len(object_count_mismatches),
        "object_count_mismatch_sample": object_count_mismatches[:10],
        "compared_boxes": compared_boxes,
        "polygon_distance": distance_summary,
        "unmatched_json_box_count": len(unmatched_json_boxes),
        "unmatched_json_box_sample": unmatched_json_boxes[:10],
        "split_membership": split_members,
    }


def main() -> None:
    result = {
        "images": compare_images(),
        "annotations": compare_annotations(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
