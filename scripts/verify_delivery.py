from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def load_json(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha256(relative: str) -> str:
    digest = hashlib.sha256()
    with (ROOT / relative).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def complete_style_batch(manifest: dict[str, Any], expected: int) -> bool:
    records = manifest.get("records", [])
    sources = [str(record.get("source", "")) for record in records]
    outputs = [str(record.get("output", "")) for record in records]
    return (
        manifest.get("count") == expected
        and len(records) == expected
        and len(set(sources)) == expected
        and len(set(outputs)) == expected
        and all(Path(source).is_file() for source in sources)
        and all(Path(output).is_file() for output in outputs)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the A-F delivery artifacts and quality gates")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/final_acceptance.json")
    parser.add_argument("--require-report", action="store_true")
    args = parser.parse_args()

    checks: list[dict[str, Any]] = []

    def check(identifier: str, label: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": identifier, "label": label, "passed": bool(passed), "evidence": evidence})

    a_quality = load_json("runs/segmentation/hrsc_sam_alpha/obb_proxy_quality.json")
    pet_summary = load_json("data/processed/oxford_iiit_pet/dataset_summary.json")
    pet_integrity = load_json("runs/segmentation/oxford_pet_integrity.json")
    pet_metrics = load_json("runs/segmentation/oxford_pet_evaluation/metrics.json")
    pet_best = load_json("runs/segmentation/oxford_pet_train/best_metrics.json")
    pet_training_rows = (
        ROOT / "runs/segmentation/oxford_pet_train/training_metrics.csv"
    ).read_text(encoding="utf-8").splitlines()
    check(
        "A",
        "HRSC SAM plus full Oxford Pet true-mask DeepLabV3 evaluation",
        all(
            (ROOT / path).is_file()
            for path in (
                "runs/segmentation/hrsc_sam_alpha/comparison.png",
                "runs/segmentation/hrsc_sam_poisson/comparison.png",
            )
        )
        and a_quality["mask_precision_inside_obb"] >= 0.95
        and pet_summary["splits"] == {"train": 5913, "val": 1477}
        and pet_summary["segmentation"]["splits"] == {"train": 5867, "val": 1468}
        and pet_summary["segmentation"]["excluded_images"] == 55
        and pet_integrity["passed"]
        and pet_integrity["records"] == 7390
        and pet_metrics["images"] == 1468
        and pet_metrics["mean_iou"] >= 0.975
        and pet_metrics["dice"] >= 0.985
        and pet_metrics["boundary_f1"] >= 0.92
        and pet_metrics["checkpoint_sha256"]
        == sha256("runs/segmentation/oxford_pet_train/best.pt")
        and pet_best["epoch"] == 9
        and len(pet_training_rows) == 11
        and all(
            (ROOT / path).is_file()
            for path in (
                "runs/segmentation/oxford_pet_train/best_preview.png",
                "runs/segmentation/oxford_pet_evaluation/evaluation_preview.png",
                "runs/segmentation/oxford_pet_demo/comparison.png",
            )
        ),
        {
            "hrsc_obb_proxy": a_quality,
            "oxford_pet_dataset": pet_summary,
            "oxford_pet_integrity": pet_integrity,
            "oxford_pet": pet_metrics,
            "oxford_pet_best_epoch": pet_best["epoch"],
            "training_epochs": len(pet_training_rows) - 1,
        },
    )

    b_manifest_path = "runs/style/hrsc_gpu_demo/style_manifest.json"
    b_manifest = load_json(b_manifest_path)
    b_pet_single = load_json("runs/style/oxford_pet_demo/style_manifest.json")
    b_pet_train = load_json("runs/style/oxford_pet_train_mosaic/style_manifest.json")
    b_pet_val = load_json("runs/style/oxford_pet_val_mosaic/style_manifest.json")
    check(
        "B",
        "Feed-forward style transfer on HRSC plus all 7390 Oxford Pet images",
        Path(b_manifest["triptych"]).is_file()
        and b_manifest["elapsed_ms"] > 0
        and b_manifest["content_levels"] >= 1
        and "inference_backend" in b_manifest
        and Path(b_pet_single["triptych"]).is_file()
        and complete_style_batch(b_pet_train, 5913)
        and complete_style_batch(b_pet_val, 1477)
        and Path(b_pet_train["comparison_grid"]).is_file()
        and Path(b_pet_val["comparison_grid"]).is_file(),
        {
            "hrsc": b_manifest,
            "oxford_pet_single": b_pet_single,
            "oxford_pet_train": {key: value for key, value in b_pet_train.items() if key != "records"},
            "oxford_pet_val": {key: value for key, value in b_pet_val.items() if key != "records"},
        },
    )

    c_metrics = load_json("runs/hrsc/test_evaluation/rotated_map.json")
    best_weight = "runs/hrsc/train/weights/best.pt"
    check(
        "C",
        "HRSC2016 OBB checkpoint and exact rotated-IoU mAP",
        (ROOT / best_weight).is_file() and c_metrics["images"] == 453 and c_metrics["mAP50"] >= 0.90,
        {**c_metrics, "best_weight_sha256": sha256(best_weight)},
    )

    d_analysis = load_json("runs/hrsc/test_analysis/analysis.json")
    d_summary = d_analysis["summary"]
    check(
        "D",
        "Full test TP/FP/FN analysis and CAM case comparisons",
        sum(d_summary["dataset_case_counts"].values()) == 453
        and len(d_analysis["cases"]) >= 15
        and (ROOT / "runs/hrsc/test_analysis/analysis_report.md").is_file(),
        d_summary,
    )

    e_clean = load_json("runs/augmentation/hrsc_cleaning_report.json")
    e_manifest = load_json("data/processed/hrsc2016_augmented/manifest.json")
    e_provenance_path = ROOT / "data/processed/hrsc2016_augmented/provenance.jsonl"
    e_provenance = [
        json.loads(line)
        for line in e_provenance_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    e_expected_train_images = e_clean["splits"]["train"]["images"] + len(e_provenance)
    e_image_files = list((ROOT / "data/processed/hrsc2016_augmented/images/train").glob("*"))
    e_label_files = list((ROOT / "data/processed/hrsc2016_augmented/labels/train").glob("*.txt"))
    check(
        "E",
        "Dataset audit, synchronized OBB augmentation, COCO export and provenance",
        e_clean["valid"]
        and not e_clean["errors"]
        and not e_clean["duplicates"]
        and len(e_provenance) >= e_clean["splits"]["train"]["images"]
        and e_manifest["splits"]["train"]["images"] == e_expected_train_images
        and len(e_image_files) == e_expected_train_images
        and len(e_label_files) == e_expected_train_images
        and all(
            Path(record["output_image"]).is_file() and Path(record["output_label"]).is_file()
            for record in e_provenance
        )
        and (ROOT / "data/processed/hrsc2016_augmented/annotations_train.coco.json").is_file()
        and (ROOT / "data/processed/hrsc2016_augmented/augmentation_preview.png").is_file(),
        {
            "cleaning_valid": e_clean["valid"],
            "errors": len(e_clean["errors"]),
            "duplicates": len(e_clean["duplicates"]),
            "source_train_images": e_clean["splits"]["train"]["images"],
            "augmentation_records": len(e_provenance),
            "expected_train_images": e_expected_train_images,
            "augmented_manifest": e_manifest,
        },
    )

    f_paired = load_json("runs/generation/style_paired_quality.json")
    f_distribution = load_json("runs/generation/style_fid_kid_ssim.json")
    f_gan = load_json("runs/generation/gan_v2_quality_metrics.json")
    f_cgan_128 = load_json("runs/generation/cgan_shipcrop_quality_128_best.json")
    f_cgan_shipcrop_baseline = load_json("runs/generation/cgan_shipcrop_baseline_e500.json")
    pet_transfer = load_json("runs/generation/oxford_pet/transfer_comparison.json")
    pet_dataset = load_json("data/processed/oxford_iiit_pet_stylegan/dataset_summary.json")
    pet_artifacts: dict[str, dict[str, Any]] = {}
    for species in ("cat", "dog"):
        transfer = pet_transfer[species]
        checkpoint_relative = transfer["fine_tuned_checkpoint"]
        generated_dir = ROOT / f"runs/generation/oxford_pet/{species}/generated"
        metadata_path = generated_dir / "generation_metadata.jsonl"
        quality_path = ROOT / f"runs/generation/oxford_pet/{species}/quality_metrics.json"
        quality_records_path = ROOT / f"runs/generation/oxford_pet/{species}/image_quality_metrics.jsonl"
        provenance_path = Path(checkpoint_relative).parent / "fine_tune_provenance.json"
        provenance = load_json(str(provenance_path))
        raw_generation_records = [
            json.loads(line)
            for line in metadata_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        generation_by_output = {
            str(Path(record["output"]).resolve()).casefold(): record
            for record in raw_generation_records
            if record.get("output") and Path(record["output"]).is_file()
        }
        generation_records = list(generation_by_output.values())
        quality_records = [
            json.loads(line)
            for line in quality_records_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pet_artifacts[species] = {
            "checkpoint_relative": checkpoint_relative,
            "checkpoint_exists": (ROOT / checkpoint_relative).is_file(),
            "checkpoint_hash_verified": sha256(checkpoint_relative)
            == transfer["fine_tuned_checkpoint_sha256"],
            "base_model_hash_verified": sha256(f"models/generation/stylegan2_ada/afhq{species}.pkl")
            == transfer["base_model_sha256"],
            "provenance": provenance,
            "quality": load_json(str(quality_path.relative_to(ROOT))),
            "generation_records": generation_records,
            "quality_records": quality_records,
            "transfer_generation_records": [
                record
                for record in generation_records
                if record.get("model", {}).get("training_lineage", {}).get("operation")
                == "transfer_learning"
            ],
        }
    review_file = ROOT / "runs/generation/human_reviews.csv"
    conditional_checkpoint_relative = "runs/generation/hrsc_cgan_ship_crops_128/epoch_0300.pt"
    conditional_checkpoint = ROOT / conditional_checkpoint_relative
    conditional_metadata = ROOT / "runs/generation/hrsc_cgan_ship_crops_128_best/generation_metadata.jsonl"
    conditional_record = (
        json.loads(conditional_metadata.read_text(encoding="utf-8").splitlines()[0])
        if conditional_metadata.is_file()
        else {}
    )
    ui_generation_dir = ROOT / "runs/generation/hrsc_cgan_ship_crops_128_ui/generated"
    ui_generation_metadata = ui_generation_dir / "generation_metadata.jsonl"
    ui_generation_records = [
        json.loads(line)
        for line in ui_generation_metadata.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ui_quality_metrics = load_json("runs/generation/hrsc_cgan_ship_crops_128_ui/quality_metrics.json")
    ui_quality_records = [
        json.loads(line)
        for line in (ROOT / "runs/generation/hrsc_cgan_ship_crops_128_ui/image_quality_metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    check(
        "F",
        "Online AFHQ to Oxford Pet transfer, per-image lineage, and quality-gated remote-sensing controls",
        f_paired["quality_gate_passed"]
        and f_paired["exact_label_match_rate"] == 1.0
        and conditional_checkpoint.is_file()
        and isinstance(conditional_record.get("generation_condition"), dict)
        and conditional_record.get("checkpoint_sha256") == sha256(conditional_checkpoint_relative)
        and conditional_record.get("batch_quality", {}).get("mode_collapse_gate_passed") is True
        and f_cgan_128["FID"] < f_cgan_shipcrop_baseline["FID"]
        and f_cgan_128["KID"] < f_cgan_shipcrop_baseline["KID"]
        and sum(pet_dataset["species"]["cat"]["counts"].values()) == 2400
        and sum(pet_dataset["species"]["dog"]["counts"].values()) == 4990
        and sum(
            count
            for species_record in pet_dataset["species"].values()
            for count in species_record["counts"].values()
        )
        == 7390
        and all(
            artifact["checkpoint_exists"]
            and artifact["checkpoint_hash_verified"]
            and artifact["base_model_hash_verified"]
            and artifact["provenance"].get("operation") == "transfer_learning"
            and artifact["provenance"].get("base_model_origin", "").startswith("https://")
            and artifact["provenance"].get("configuration", {}).get("total_kimg") == 1
            and artifact["provenance"].get("fine_tuned_checkpoint_sha256")
            == pet_transfer[species]["fine_tuned_checkpoint_sha256"]
            and len(artifact["generation_records"]) >= 64
            and len(artifact["quality_records"]) >= 64
            and artifact["quality"].get("per_image_metrics_count") == 64
            and pet_transfer[species]["fine_tuned"]["FID"]
            < pet_transfer[species]["base"]["FID"]
            and pet_transfer[species]["fine_tuned"]["KID"]
            < pet_transfer[species]["base"]["KID"]
            and pet_transfer[species]["fine_tuned"]["SSIM_nearest_mean"]
            > pet_transfer[species]["base"]["SSIM_nearest_mean"]
            and all(
                record.get("output_sha256") == sha256(record["output"])
                for record in artifact["generation_records"]
            )
            and all(
                float(record.get("performance", {}).get("milliseconds_per_image", 0.0)) > 0
                and float(record.get("performance", {}).get("gpu_peak_memory_mb", 0.0)) > 0
                and record.get("performance", {}).get("gpu_memory_scope")
                for record in artifact["generation_records"]
            )
            and len(artifact["transfer_generation_records"]) >= 64
            and all(
                record.get("model", {})
                .get("training_lineage", {})
                .get("online_base_model_origin", "")
                .startswith("https://")
                and (
                    record.get("model", {}).get("training_lineage", {}).get("operation")
                    == "online_pretrained_inference"
                    or record.get("model", {})
                    .get("training_lineage", {})
                    .get("local_training_dataset_sha256")
                )
                for record in artifact["generation_records"]
            )
            and all(
                record.get("single_image_metrics", {}).get("nearest_real_SSIM") is not None
                for record in artifact["quality_records"]
            )
            for species, artifact in pet_artifacts.items()
        )
        and review_file.is_file()
        and "批准作为高保真生成扩充主方案" in review_file.read_text(encoding="utf-8")
        and len(ui_generation_records) == 64
        and len(ui_quality_records) == 64
        and ui_quality_metrics["per_image_metrics_count"] == 64
        and all(
            record.get("schema_version") == 2
            and record.get("output_sha256") == sha256(record["output"])
            and record.get("latent_sha256")
            and record.get("model_information", {}).get("checkpoint_sha256")
            and record.get("generation_parameters", {}).get("condition")
            and record.get("runtime", {}).get("platform")
            and record.get("postprocess_chain")
            for record in ui_generation_records
        )
        and all(
            record.get("distribution_context", {}).get("FID") == ui_quality_metrics["FID"]
            and record.get("distribution_context", {}).get("KID") == ui_quality_metrics["KID"]
            and record.get("single_image_metrics", {}).get("nearest_real_SSIM") is not None
            for record in ui_quality_records
        ),
        {
            "conditional_gan": conditional_record.get("generation_condition"),
            "conditional_gan_128": f_cgan_128,
            "conditional_gan_shipcrop_baseline": f_cgan_shipcrop_baseline,
            "oxford_pet_transfer": pet_transfer,
            "oxford_pet_artifacts": {
                species: {
                    "checkpoint": artifact["checkpoint_relative"],
                    "checkpoint_hash_verified": artifact["checkpoint_hash_verified"],
                    "base_model_hash_verified": artifact["base_model_hash_verified"],
                    "generation_provenance_records": len(artifact["generation_records"]),
                    "fine_tuned_generation_records": len(
                        artifact["transfer_generation_records"]
                    ),
                    "performance_records": sum(
                        1 for record in artifact["generation_records"] if record.get("performance")
                    ),
                    "per_image_quality_records": len(artifact["quality_records"]),
                    "quality": artifact["quality"],
                }
                for species, artifact in pet_artifacts.items()
            },
            "checkpoint_hash_verified": conditional_record.get("checkpoint_sha256")
            == sha256(conditional_checkpoint_relative),
            "production_style": f_paired,
            "distribution": f_distribution,
            "gan_baseline": f_gan,
            "ui_batch_quality": ui_quality_metrics,
            "ui_generation_provenance_records": len(ui_generation_records),
            "ui_per_image_quality_records": len(ui_quality_records),
        },
    )

    ui_source = (ROOT / "src/obb_lab/ui.py").read_text(encoding="utf-8")
    ui_smoke = load_json("docs/ui_smoke.json")
    check(
        "UI",
        "Three result-focused PySide6 experiment pages plus a dedicated settings page",
        ui_source.count("self.tabs.addTab") == 4
        and "智能计算综合实验 A-F 工作台" in ui_source
        and "Oxford-IIIT Pet 宠物" in ui_source
        and "评估宠物 mIoU/Dice" in ui_source
        and "PetForegroundSegmenter" in ui_source
        and "三个实验主页只保留常用操作" in ui_source
        and ui_smoke["tabs"] == 4
        and ui_smoke["experiment_pages"] == 3
        and ui_smoke["settings_page_visible"] is True
        and ui_smoke["settings_sections"] == 3
        and ui_smoke["settings_group_count"] == 5
        and ui_smoke["experiment_one_parameter_groups"] == 0
        and ui_smoke["preset"] == "pet"
        and ui_smoke["segmentation_backend"] == "pet"
        and ui_smoke["obb_preview_panels"] == 2
        and ui_smoke["task_b_performance_visible"] is True
        and ui_smoke["obb_original_preview"].endswith("100000003.bmp")
        and ui_smoke["obb_result_preview"].endswith("prediction.png")
        and ui_smoke["obb_input_count"] > 1
        and ui_smoke["obb_input_navigation_changed"] is True
        and ui_smoke["obb_source_navigation_changed"] is True
        and ui_smoke["obb_second_cached_result"].endswith("100000005_bmp_prediction.png")
        and ui_smoke["obb_external_folder_switched"] is True
        and ui_smoke["obb_external_image_selected"] is True
        and ui_smoke["obb_analysis_mode_kept_input"] is True
        and ui_smoke["obb_zoom_percent"] == 175
        and ui_smoke["task_e_record_count"] > 1
        and ui_smoke["task_e_single_pair_visible"] is True
        and ui_smoke["task_e_navigation_changed"] is True
        and ui_smoke["task_e_zoom_percent"] == 160
        and ui_smoke["task_f_zoom_percent"] == 180
        and ui_smoke["task_f_generated_count"] >= 64
        and ui_smoke["task_f_navigation_changed"] is True
        and ui_smoke["task_f_score_range"] == [1, 5]
        and ui_smoke["task_f_provenance_visible"] is True
        and ui_smoke["task_f_performance_visible"] is True
        and ui_smoke["task_f_user_summary_not_raw_json"] is True
        and ui_smoke["task_three_visible"] is True
        and ui_smoke["task_e_scrollbars_stable"] is True
        and ui_smoke["task_f_scrollbars_stable"] is True
        and ui_smoke["visible"] is True,
        {
            "tabs": 4,
            "experiment_pages": 3,
            "dedicated_settings_page": True,
            "oxford_pet_a_b_preset": True,
            "smoke_test": ui_smoke,
        },
    )

    if args.require_report:
        tex = ROOT / "output/report/智能计算综合实训_A-F_实验报告.tex"
        a_fragment = ROOT / "output/report/generated/oxford_pet_a_results.tex"
        b_fragment = ROOT / "output/report/generated/oxford_pet_b_results.tex"
        tex_text = tex.read_text(encoding="utf-8") if tex.is_file() else ""
        a_text = a_fragment.read_text(encoding="utf-8") if a_fragment.is_file() else ""
        b_text = b_fragment.read_text(encoding="utf-8") if b_fragment.is_file() else ""
        check(
            "REPORT",
            "Complete LaTeX report with measured A-F results and Oxford Pet transfer comparison",
            tex.is_file()
            and tex.stat().st_size > 10_000
            and "\\end{document}" in tex_text
            and "\\input{generated/oxford_pet_a_results.tex}" in tex_text
            and "\\input{generated/oxford_pet_b_results.tex}" in tex_text
            and "Oxford-IIIT Pet 真实掩膜结果" in a_text
            and "Boundary F1" in a_text
            and "Oxford-IIIT Pet 全量批处理结果" in b_text
            and "7390" in b_text
            and "pretrained_vs_finetuned.png" in tex_text
            and "115.1124" in tex_text
            and "180.5793" in tex_text
            and "网上 AFHQ 预训练模型在本地 Oxford-IIIT Pet" in tex_text
            and "运行状态" not in a_text
            and "运行状态" not in b_text,
            {
                "latex": str(tex),
                "a_generated_fragment": str(a_fragment),
                "b_generated_fragment": str(b_fragment),
            },
        )

    try:
        import torch

        cuda = torch.cuda.is_available()
        runtime = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": cuda,
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
        }
    except ImportError:
        runtime = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": None}

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "workspace": str(ROOT),
        "overall_passed": all(item["passed"] for item in checks),
        "checks": checks,
        "runtime": runtime,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
