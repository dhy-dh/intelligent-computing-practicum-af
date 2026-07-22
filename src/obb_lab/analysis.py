from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .detector import OBBDetector
from .evaluation import collect_evaluations, dataset_split, match_image
from .explainability import EigenCAM, attention_statistics
from .geometry import read_yolo_obb_labels
from .reliability import atomic_write_json
from .visualization import draw_case, save_rgb


def analyze_image(
    weights: str | Path,
    yaml_path: Path,
    image_path: Path,
    output_dir: Path,
    conf: float = 0.25,
    iou_threshold: float = 0.5,
    imgsz: int = 1024,
    device: str | None = None,
    cam_layer: int = -2,
) -> dict:
    """Generate detection-error attribution and Eigen-CAM for exactly one image."""
    image_path = Path(image_path)
    original = np.asarray(Image.open(image_path).convert("RGB"))
    ground_truth, split, names = _ground_truth_for_image(yaml_path, image_path, original.shape[:2])
    labeled = split is not None
    detector = OBBDetector(weights)
    with EigenCAM(detector, cam_layer) as eigen_cam:
        cam, overlay, predictions = eigen_cam.generate(image_path, conf, imgsz, device)
    matches, fp_indices, fn_indices = match_image(ground_truth, predictions, iou_threshold)
    category = _case_category(matches, fp_indices, fn_indices, labeled)
    tp_predictions = [predictions[prediction_index] for _, prediction_index, _ in matches]
    fp_predictions = [predictions[index] for index in fp_indices]
    fn_ground_truth = [ground_truth[index] for index in fn_indices]
    box_view = draw_case(original, ground_truth, tp_predictions, fp_predictions, fn_ground_truth)
    comparison = np.concatenate([box_view, overlay], axis=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "boxes": output_dir / "boxes.png",
        "cam": output_dir / "cam.png",
        "comparison": output_dir / "comparison.png",
    }
    save_rgb(files["boxes"], box_view)
    save_rgb(files["cam"], overlay)
    save_rgb(files["comparison"], comparison)
    payload = {
        "scope": "single_image",
        "image": str(image_path.resolve()),
        "dataset_labeled": labeled,
        "dataset_split": split,
        "category": category,
        "ground_truth": len(ground_truth),
        "detections": len(predictions),
        "tp": len(matches),
        "fp": len(fp_indices),
        "fn": len(fn_indices),
        "mean_matched_iou": statistics.mean(match[2] for match in matches) if matches else 0.0,
        "attention_ground_truth": attention_statistics(cam, ground_truth),
        "attention_predictions": attention_statistics(cam, predictions),
        "class_names": names,
        "files": {name: str(path.resolve()) for name, path in files.items()},
    }
    atomic_write_json(output_dir / "analysis.json", payload)
    return payload


def _ground_truth_for_image(
    yaml_path: Path,
    image_path: Path,
    image_shape: tuple[int, int],
) -> tuple[list, str | None, dict[int, str]]:
    selected = image_path.resolve()
    fallback_names: dict[int, str] = {}
    for split in ("train", "val", "test"):
        try:
            images, label_root, names = dataset_split(yaml_path, split)
        except KeyError:
            continue
        fallback_names = names
        if any(candidate.resolve() == selected for candidate in images):
            height, width = image_shape
            labels = read_yolo_obb_labels(label_root / f"{image_path.stem}.txt", width, height)
            return labels, split, names
    return [], None, fallback_names


def _case_category(matches: list, fp_indices: list[int], fn_indices: list[int], labeled: bool) -> str:
    if not labeled:
        return "unlabeled"
    if fp_indices and fn_indices:
        return "mixed_error"
    if fp_indices:
        return "false_positive"
    if fn_indices:
        return "false_negative"
    if matches:
        return "correct"
    return "background_correct"


def analyze_errors(
    weights: str | Path,
    yaml_path: Path,
    output_dir: Path,
    split: str = "val",
    conf: float = 0.25,
    iou_threshold: float = 0.5,
    imgsz: int = 1024,
    device: str | None = None,
    max_cases_per_type: int = 5,
    cam_layer: int = -2,
) -> dict:
    detector = OBBDetector(weights)
    evaluations, names = collect_evaluations(detector, yaml_path, split, conf, 0.7, imgsz, device)
    categorized = defaultdict(list)
    for evaluation in evaluations:
        matches, fp_indices, fn_indices = match_image(evaluation.ground_truth, evaluation.predictions, iou_threshold)
        if matches and not fp_indices and not fn_indices:
            category = "correct"
        elif fp_indices:
            category = "false_positive"
        elif fn_indices:
            category = "false_negative"
        else:
            category = "background_correct"
        categorized[category].append((evaluation, matches, fp_indices, fn_indices))

    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with EigenCAM(detector, cam_layer) as eigen_cam:
        for category in ("correct", "false_positive", "false_negative"):
            for evaluation, matches, fp_indices, fn_indices in categorized[category][:max_cases_per_type]:
                cam, overlay, cam_boxes = eigen_cam.generate(evaluation.image_path, conf, imgsz, device)
                tp_predictions = [evaluation.predictions[prediction_index] for _, prediction_index, _ in matches]
                fp_predictions = [evaluation.predictions[index] for index in fp_indices]
                fn_ground_truth = [evaluation.ground_truth[index] for index in fn_indices]
                original = np.asarray(Image.open(evaluation.image_path).convert("RGB"))
                box_view = draw_case(original, evaluation.ground_truth, tp_predictions, fp_predictions, fn_ground_truth)
                stats_gt = attention_statistics(cam, evaluation.ground_truth)
                stats_prediction = attention_statistics(cam, cam_boxes)
                stem = f"{category}_{evaluation.image_path.stem}"
                save_rgb(output_dir / f"{stem}_boxes.png", box_view)
                save_rgb(output_dir / f"{stem}_cam.png", overlay)
                side_by_side = np.concatenate([box_view, overlay], axis=1)
                save_rgb(output_dir / f"{stem}_comparison.png", side_by_side)
                records.append(
                    {
                        "category": category,
                        "image": str(evaluation.image_path.resolve()),
                        "tp": len(matches),
                        "fp": len(fp_indices),
                        "fn": len(fn_indices),
                        "mean_matched_iou": statistics.mean(match[2] for match in matches) if matches else 0.0,
                        "attention_ground_truth": stats_gt,
                        "attention_predictions": stats_prediction,
                        "files": {
                            "boxes": f"{stem}_boxes.png",
                            "cam": f"{stem}_cam.png",
                            "comparison": f"{stem}_comparison.png",
                        },
                    }
                )

    summary = _summarize(records, categorized, split)
    payload = {"summary": summary, "cases": records, "class_names": names}
    (output_dir / "analysis.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "analysis_report.md").write_text(_markdown_report(payload), encoding="utf-8")
    return payload


def _summarize(records: list[dict], categorized: dict, split: str) -> dict:
    attention = {}
    for category in ("correct", "false_positive", "false_negative"):
        items = [record for record in records if record["category"] == category]
        attention[category] = {
            "cases_analyzed": len(items),
            "mean_gt_attention_ratio": float(
                np.mean([item["attention_ground_truth"]["inside_outside_ratio"] for item in items])
            )
            if items
            else 0.0,
        }
    detection_totals = {"tp": 0, "fp": 0, "fn": 0}
    for items in categorized.values():
        for _, matches, fp_indices, fn_indices in items:
            detection_totals["tp"] += len(matches)
            detection_totals["fp"] += len(fp_indices)
            detection_totals["fn"] += len(fn_indices)
    correct_ratio = attention["correct"]["mean_gt_attention_ratio"]
    fp_ratio = attention["false_positive"]["mean_gt_attention_ratio"]
    fn_ratio = attention["false_negative"]["mean_gt_attention_ratio"]
    observations = [
        f"全 {split} 集匹配统计：TP={detection_totals['tp']}、FP={detection_totals['fp']}、FN={detection_totals['fn']}。",
        f"正确/FP/FN 案例的目标框内外 Eigen-CAM 响应比分别为 {correct_ratio:.3f}/{fp_ratio:.3f}/{fn_ratio:.3f}。",
    ]
    if fp_ratio >= correct_ratio:
        observations.append("FP 案例的目标区域响应并不低，错误更可能来自相似背景结构或置信度阈值，而非完全失焦。")
    else:
        observations.append("FP 案例的目标区域响应低于正确案例，表明模型更容易被目标外背景纹理驱动。")
    if fn_ratio > correct_ratio:
        observations.append("FN 案例仍有较强目标区域响应，优先检查检测头阈值、框回归和 NMS，而不是仅增加注意力约束。")
    else:
        observations.append("FN 案例目标区域响应偏弱，优先加强小目标、多尺度与困难样本训练。")
    suggestions = [
        "FP较多：加入港口纹理、浪花、码头设施等困难负样本，并用验证集扫描最佳置信度阈值。",
        "FN较多：提高输入分辨率，增加小目标复制粘贴和多尺度训练，并复核漏标。",
        "定位或角度误差明显：加强随机旋转增强，并对高旋转IoU样本提高回归权重。",
        "上线前按场景分层统计 AP、FP/FN 和延迟，避免只依赖总体 mAP。",
    ]
    return {
        "dataset_case_counts": {key: len(value) for key, value in categorized.items()},
        "detection_totals": detection_totals,
        "attention_comparison": attention,
        "observations": observations,
        "improvement_suggestions": suggestions,
    }


def _markdown_report(payload: dict) -> str:
    summary = payload["summary"]
    lines = [
        "# 有向目标检测错误归因报告",
        "",
        "## 案例统计",
        "",
        f"- 数据集案例：`{summary['dataset_case_counts']}`",
        f"- 热力图对比：`{summary['attention_comparison']}`",
        "",
        "## 归因判断",
        "",
        "Eigen-CAM 的目标框内/框外平均响应比大于 1 表示模型更关注目标区域；错误样本比值下降通常意味着背景干扰或关键结构未被充分编码。",
        "",
        "## 改进建议",
        "",
    ]
    lines[9:9] = [f"- {item}" for item in summary["observations"]] + [""]
    lines.extend(f"- {item}" for item in summary["improvement_suggestions"])
    lines += ["", "## 可视化文件", ""]
    lines.extend(f"- `{case['files']['comparison']}`：{case['category']}" for case in payload["cases"])
    return "\n".join(lines) + "\n"
