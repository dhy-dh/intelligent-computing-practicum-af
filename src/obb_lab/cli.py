from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A-F deep-learning image workbench")
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    segment = sub.add_parser("segment", help="Task A: foreground segmentation and compositing")
    segment.add_argument("--image", type=Path, required=True)
    segment.add_argument("--background", type=Path)
    segment.add_argument("--output", type=Path, default=Path("runs/segmentation"))
    segment.add_argument("--threshold", type=float, default=0.45)
    segment.add_argument("--feather", type=int, default=9)
    segment.add_argument("--blend", choices=("alpha", "poisson"), default="alpha")
    segment.add_argument("--device")
    segment.add_argument("--backend", choices=("deeplab", "sam", "pet"), default="deeplab")
    segment.add_argument("--detector-weights", type=Path, help="OBB detector used to prompt SAM")
    segment.add_argument("--sam-weights", default="mobile_sam.pt")
    segment.add_argument("--det-conf", type=float, default=0.15)
    segment.add_argument("--imgsz", type=int, default=1024)
    segment.add_argument("--pet-weights", type=Path, help="Fine-tuned Oxford Pet DeepLabV3 checkpoint")

    segment_proxy = sub.add_parser(
        "segment-evaluate-proxy", help="Task A: audit a mask against YOLO-OBB geometry"
    )
    segment_proxy.add_argument("--mask", type=Path, required=True)
    segment_proxy.add_argument("--labels", type=Path, required=True)
    segment_proxy.add_argument("--output", type=Path, required=True)
    segment_proxy.add_argument("--threshold", type=int, default=127)

    prepare_pets = sub.add_parser("prepare-pets", help="Prepare local Oxford-IIIT Pet images and trimaps")
    prepare_pets.add_argument("--images-archive", type=Path, required=True)
    prepare_pets.add_argument("--annotations-archive", type=Path, required=True)
    prepare_pets.add_argument("--output", type=Path, required=True)

    pet_train = sub.add_parser("train-pet-seg", help="Task A: train Oxford Pet foreground DeepLabV3")
    pet_train.add_argument("--data", type=Path, required=True)
    pet_train.add_argument("--output", type=Path, default=Path("runs/segmentation/oxford_pet_train"))
    pet_train.add_argument("--epochs", type=int, default=10)
    pet_train.add_argument("--batch", type=int, default=8)
    pet_train.add_argument("--size", type=int, default=320)
    pet_train.add_argument("--workers", type=int, default=0)
    pet_train.add_argument("--seed", type=int, default=42)
    pet_train.add_argument("--device")
    pet_train.add_argument("--resume", type=Path)

    pet_eval = sub.add_parser("evaluate-pet-seg", help="Task A: evaluate true Oxford Pet trimaps")
    pet_eval.add_argument("--weights", type=Path, required=True)
    pet_eval.add_argument("--data", type=Path, required=True)
    pet_eval.add_argument("--output", type=Path, required=True)
    pet_eval.add_argument("--device")

    style_model = sub.add_parser("style-download", help="Task B: download a feed-forward style model")
    style_model.add_argument("--style", required=True)
    style_model.add_argument("--cache", type=Path, default=Path("models/style"))

    style = sub.add_parser("style", help="Task B: neural style transfer for one image or folder")
    style.add_argument("--source", type=Path, required=True)
    style.add_argument("--style", required=True, help="Style name or local .onnx/.t7 model path")
    style.add_argument("--output", type=Path, default=Path("runs/style"))
    style.add_argument("--strength", type=float, default=1.0)
    style.add_argument("--content-preserve", type=float, default=0.15)
    style.add_argument("--content-levels", type=int, choices=range(0, 6), default=2)
    style.add_argument("--mask", type=Path, help="White=primary style, black=secondary style/original")
    style.add_argument("--secondary-style", help="Optional style name/model for mask-black regions")
    style.add_argument("--reference", type=Path, help="Style reference image for the required triptych")
    style.add_argument("--cache", type=Path, default=Path("models/style"))

    webcam = sub.add_parser("style-webcam", help="Task B: real-time temporally smoothed webcam style")
    webcam.add_argument("--style", required=True)
    webcam.add_argument("--camera", type=int, default=0)
    webcam.add_argument("--strength", type=float, default=1.0)
    webcam.add_argument("--content-preserve", type=float, default=0.15)
    webcam.add_argument("--content-levels", type=int, choices=range(0, 6), default=2)
    webcam.add_argument("--temporal-mode", choices=("ema", "flow"), default="flow")
    webcam.add_argument("--reference", type=Path)
    webcam.add_argument("--cache", type=Path, default=Path("models/style"))

    prepare_dota = sub.add_parser("prepare-dota", help="Prepare DOTA8 or DOTA-v1 archive")
    prepare_dota.add_argument("--source", type=Path, required=True)
    prepare_dota.add_argument("--variant", choices=("dota8", "dotav1"), required=True)
    prepare_dota.add_argument("--output", type=Path, required=True)

    extract_hrsc = sub.add_parser("extract-hrsc", help="Extract core HRSC data from the nested course archive")
    extract_hrsc.add_argument("--source", type=Path, required=True)
    extract_hrsc.add_argument("--output", type=Path, required=True)

    prepare_hrsc = sub.add_parser("prepare-hrsc", help="Convert extracted HRSC XML to YOLO OBB")
    prepare_hrsc.add_argument("--source", type=Path, required=True)
    prepare_hrsc.add_argument("--output", type=Path, required=True)

    train = sub.add_parser("train-obb", help="Task C: train Rotated YOLOv8")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--weights", default="yolov8n-obb.pt")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--imgsz", type=int, default=1024)
    train.add_argument("--batch", type=int, default=4)
    train.add_argument("--device", default="0")
    train.add_argument("--workers", type=int, default=0, help="DataLoader workers; 0 is safest on Windows")
    train.add_argument("--project", type=Path, default=Path("runs/obb"))
    train.add_argument("--name", default="train")

    predict = sub.add_parser("predict-obb", help="Task C: predict and draw rotated boxes")
    predict.add_argument("--weights", required=True)
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--output", type=Path, default=Path("runs/obb/prediction.png"))
    predict.add_argument("--conf", type=float, default=0.25)
    predict.add_argument("--imgsz", type=int, default=1024)
    predict.add_argument("--device")

    evaluate = sub.add_parser("evaluate-obb", help="Task C: exact rotated-IoU mAP")
    evaluate.add_argument("--weights", required=True)
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, default=Path("runs/obb/evaluation"))
    evaluate.add_argument("--split", default="val")
    evaluate.add_argument("--conf", type=float, default=0.001)
    evaluate.add_argument("--imgsz", type=int, default=1024)
    evaluate.add_argument("--device")

    analyze = sub.add_parser("analyze-obb", help="Task D: TP/FP/FN and Eigen-CAM analysis")
    analyze.add_argument("--weights", required=True)
    analyze.add_argument("--data", type=Path, required=True)
    analyze.add_argument("--output", type=Path, default=Path("runs/obb/analysis"))
    analyze.add_argument("--split", default="val")
    analyze.add_argument("--conf", type=float, default=0.25)
    analyze.add_argument("--iou", type=float, default=0.5)
    analyze.add_argument("--imgsz", type=int, default=1024)
    analyze.add_argument("--device")
    analyze.add_argument("--cases", type=int, default=5)
    analyze.add_argument("--cam-layer", type=int, default=-2)

    clean = sub.add_parser("clean-dataset", help="Task E: audit images and OBB labels")
    clean.add_argument("--data", type=Path, required=True)
    clean.add_argument("--output", type=Path, default=Path("runs/augmentation/cleaning_report.json"))

    augment = sub.add_parser("augment-dataset", help="Task E: synchronized OBB augmentation and provenance")
    augment.add_argument("--data", type=Path, required=True)
    augment.add_argument("--output", type=Path, required=True)
    augment.add_argument("--copies", type=int, default=2)
    augment.add_argument("--seed", type=int, default=42)

    gan_crops = sub.add_parser("gan-prepare-crops", help="Task F: build ship-centred GAN crops from YOLO OBB")
    gan_crops.add_argument("--images", type=Path, required=True)
    gan_crops.add_argument("--labels", type=Path, required=True)
    gan_crops.add_argument("--output", type=Path, required=True)
    gan_crops.add_argument("--output-size", type=int, default=256)
    gan_crops.add_argument("--context", type=float, default=0.35)
    gan_crops.add_argument("--max-per-image", type=int, default=0)

    gan_train = sub.add_parser("gan-train", help="Task F: train stable small-sample GAN")
    gan_train.add_argument("--images", type=Path, required=True)
    gan_train.add_argument("--output", type=Path, default=Path("runs/generation/train"))
    gan_train.add_argument("--epochs", type=int, default=50)
    gan_train.add_argument("--batch", type=int, default=32)
    gan_train.add_argument("--size", type=int, choices=(64, 128), default=64)
    gan_train.add_argument("--seed", type=int, default=42)
    gan_train.add_argument("--device")
    gan_train.add_argument("--resume", type=Path, help="Resume optimizer, EMA and RNG state from a checkpoint")

    gan_generate = sub.add_parser("gan-generate", help="Task F: generate images with provenance")
    gan_generate.add_argument("--checkpoint", type=Path, required=True)
    gan_generate.add_argument("--output", type=Path, default=Path("runs/generation/generated"))
    gan_generate.add_argument("--count", type=int, default=64)
    gan_generate.add_argument("--seed", type=int, default=42)
    gan_generate.add_argument("--device")

    pet_gan_prepare = sub.add_parser(
        "pet-gan-prepare",
        help="Task F: build traceable Oxford cat/dog datasets for StyleGAN2-ADA fine-tuning",
    )
    pet_gan_prepare.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/oxford_iiit_pet/manifest.jsonl"),
    )
    pet_gan_prepare.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/oxford_iiit_pet_stylegan"),
    )
    pet_gan_prepare.add_argument("--resolution", type=int, choices=(256, 512), default=512)
    pet_gan_prepare.add_argument("--context", type=float, default=0.18)

    pet_gan_train = sub.add_parser(
        "pet-gan-train",
        help="Task F: fine-tune an online AFHQ StyleGAN2-ADA weight on local Oxford pets",
    )
    pet_gan_train.add_argument("--species", choices=("cat", "dog"), required=True)
    pet_gan_train.add_argument("--data", type=Path, required=True, help="Prepared StyleGAN training ZIP")
    pet_gan_train.add_argument("--base-model", type=Path, required=True, help="AFHQ or previous fine-tuned PKL")
    pet_gan_train.add_argument("--output", type=Path, required=True)
    pet_gan_train.add_argument("--kimg", type=int, default=50)
    pet_gan_train.add_argument("--batch", type=int, default=1)
    pet_gan_train.add_argument("--snap", type=int, default=5)
    pet_gan_train.add_argument("--workers", type=int, default=1)
    pet_gan_train.add_argument("--seed", type=int, default=42)
    pet_gan_train.add_argument("--dry-run", action="store_true")

    pet_gan_generate = sub.add_parser(
        "pet-gan-generate",
        help="Task F: generate cat/dog images from an AFHQ-derived checkpoint with provenance",
    )
    pet_gan_generate.add_argument("--species", choices=("cat", "dog"), required=True)
    pet_gan_generate.add_argument("--checkpoint", type=Path, required=True)
    pet_gan_generate.add_argument("--output", type=Path, required=True)
    pet_gan_generate.add_argument("--count", type=int, default=64)
    pet_gan_generate.add_argument("--seed", type=int, default=0)
    pet_gan_generate.add_argument("--trunc", type=float, default=0.7)

    style_generate = sub.add_parser("style-generate-dataset", help="Task F: high-fidelity style-based expansion")
    style_generate.add_argument("--data", type=Path, required=True)
    style_generate.add_argument("--style", required=True, help="Style name or local ONNX/T7 model")
    style_generate.add_argument("--output", type=Path, required=True)
    style_generate.add_argument("--copies", type=int, default=1)
    style_generate.add_argument("--min-strength", type=float, default=0.35)
    style_generate.add_argument("--max-strength", type=float, default=0.70)
    style_generate.add_argument("--max-images", type=int, default=0, help="0 processes all training images")
    style_generate.add_argument("--seed", type=int, default=42)
    style_generate.add_argument("--cache", type=Path, default=Path("models/style"))

    gan_evaluate = sub.add_parser("gan-evaluate", help="Task F: FID, KID and SSIM")
    gan_evaluate.add_argument("--real", type=Path, required=True)
    gan_evaluate.add_argument("--generated", type=Path, required=True)
    gan_evaluate.add_argument("--output", type=Path, default=Path("runs/generation/quality_metrics.json"))
    gan_evaluate.add_argument("--max-images", type=int, default=1000)
    gan_evaluate.add_argument("--device")

    paired_evaluate = sub.add_parser("style-evaluate-paired", help="Task F: paired style fidelity and label audit")
    paired_evaluate.add_argument("--metadata", type=Path, required=True)
    paired_evaluate.add_argument("--output", type=Path, default=Path("runs/generation/paired_quality.json"))
    paired_evaluate.add_argument("--max-images", type=int, default=200)

    review = sub.add_parser("review-generated", help="Task F: record a manual accept/reject decision")
    review.add_argument("--image", type=Path, required=True)
    review.add_argument("--accepted", choices=("yes", "no"), required=True)
    review.add_argument("--note", default="")
    review.add_argument("--output", type=Path, default=Path("runs/generation/human_reviews.csv"))

    sub.add_parser("ui", help="Launch the cross-platform PySide6 UI")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    result = dispatch(args)
    if result is not None:
        print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))


def dispatch(args: argparse.Namespace) -> Any:
    if args.command == "segment":
        from .segmentation import ForegroundSegmenter, PromptedSAMSegmenter

        if args.backend == "sam":
            if args.detector_weights is None:
                parser_error = "--detector-weights is required when --backend sam"
                raise ValueError(parser_error)
            segmenter = PromptedSAMSegmenter(
                args.detector_weights,
                args.sam_weights,
                args.device,
                args.det_conf,
                args.imgsz,
            )
        elif args.backend == "pet":
            if args.pet_weights is None:
                raise ValueError("--pet-weights is required when --backend pet")
            from .pet_segmentation import PetForegroundSegmenter

            segmenter = PetForegroundSegmenter(args.pet_weights, args.device)
        else:
            segmenter = ForegroundSegmenter(args.device)
        result = segmenter.segment(args.image, args.background, args.threshold, args.feather, blend_mode=args.blend)
        return segmenter.save_result(result, args.output)
    if args.command == "segment-evaluate-proxy":
        from .segmentation import evaluate_mask_obb_proxy

        return evaluate_mask_obb_proxy(args.mask, args.labels, args.output, args.threshold)
    if args.command == "prepare-pets":
        from .pet_data import prepare_oxford_pet_dataset

        return prepare_oxford_pet_dataset(args.images_archive, args.annotations_archive, args.output)
    if args.command == "train-pet-seg":
        from .pet_segmentation import PetSegmentationConfig, train_pet_segmenter

        config = PetSegmentationConfig(
            image_size=args.size,
            batch_size=args.batch,
            epochs=args.epochs,
            workers=args.workers,
            seed=args.seed,
        )
        return {
            "checkpoint": str(
                train_pet_segmenter(args.data, args.output, config, args.device, args.resume).resolve()
            )
        }
    if args.command == "evaluate-pet-seg":
        from .pet_segmentation import evaluate_pet_checkpoint

        return evaluate_pet_checkpoint(args.weights, args.data, args.output, args.device)
    if args.command in {"style-download", "style", "style-webcam"}:
        from .style_transfer import (
            FastStyleTransfer,
            blend_spatial_styles,
            download_style_model,
            download_style_reference,
            style_triptych,
        )

        if args.command == "style-download":
            return {"model": str(download_style_model(args.style, args.cache).resolve())}
        style_path = Path(args.style)
        if not style_path.exists():
            style_path = download_style_model(args.style, args.cache)
        engine = FastStyleTransfer(style_path)
        engine.warmup()
        if args.command == "style-webcam":
            engine.webcam(
                args.camera,
                args.strength,
                args.content_preserve,
                args.content_levels,
                args.temporal_mode,
                args.reference,
            )
            return {"status": "webcam closed"}
        secondary_engine = None
        if args.secondary_style:
            if args.mask is None:
                raise ValueError("--mask is required with --secondary-style")
            secondary_path = Path(args.secondary_style)
            if not secondary_path.exists():
                secondary_path = download_style_model(args.secondary_style, args.cache)
            secondary_engine = FastStyleTransfer(secondary_path)
            secondary_engine.warmup()
        if args.source.is_dir():
            return {
                "manifest": str(
                    engine.process_folder(
                        args.source,
                        args.output,
                        args.strength,
                        args.content_preserve,
                        args.content_levels,
                        args.reference,
                        secondary_engine,
                        args.mask,
                    )
                )
            }
        result = engine.transfer(
            args.source,
            strength=args.strength,
            content_preserve=args.content_preserve,
            spatial_mask=args.mask if secondary_engine is None else None,
            content_levels=args.content_levels,
        )
        secondary_elapsed = 0.0
        if secondary_engine is not None:
            secondary = secondary_engine.transfer(
                args.source,
                strength=args.strength,
                content_preserve=args.content_preserve,
                content_levels=args.content_levels,
            )
            result.styled_rgb = blend_spatial_styles(result.styled_rgb, secondary.styled_rgb, args.mask)
            secondary_elapsed = secondary.elapsed_ms
        args.output.mkdir(parents=True, exist_ok=True)
        output = args.output / f"{args.source.stem}_{engine.model_name}.png"
        Image.fromarray(result.styled_rgb).save(output)
        reference = args.reference
        if reference is None and not Path(args.style).exists():
            reference = download_style_reference(args.style, args.cache)
        comparison = None
        if reference is not None:
            with Image.open(reference) as reference_image:
                reference_rgb = np.asarray(reference_image.convert("RGB"))
            triptych = style_triptych(result.original_rgb, reference_rgb, result.styled_rgb)
            comparison = args.output / f"{args.source.stem}_{engine.model_name}_triptych.png"
            Image.fromarray(triptych).save(comparison)
        metrics = {
            "output": str(output.resolve()),
            "triptych": str(comparison.resolve()) if comparison else None,
            "elapsed_ms": result.elapsed_ms + secondary_elapsed,
            "gpu_memory_mb": result.gpu_memory_mb,
            "gpu_memory_scope": result.gpu_memory_scope,
            "inference_backend": result.inference_backend,
            "warmup_ms": engine.warmup_ms,
            "model": str(style_path.resolve()),
            "source": str(args.source.resolve()),
            "strength": args.strength,
            "content_preserve": args.content_preserve,
            "content_levels": args.content_levels,
            "secondary_style": args.secondary_style,
        }
        from .reliability import atomic_write_json

        manifest = args.output / "style_manifest.json"
        atomic_write_json(manifest, metrics)
        metrics["manifest"] = str(manifest.resolve())
        return metrics
    if args.command == "prepare-dota":
        from .datasets import prepare_dota_archive

        return {"data": str(prepare_dota_archive(args.source, args.output, args.variant).resolve())}
    if args.command == "extract-hrsc":
        from .datasets import extract_hrsc_course_archive

        return {"root": str(extract_hrsc_course_archive(args.source, args.output).resolve())}
    if args.command == "prepare-hrsc":
        from .datasets import prepare_hrsc_directory

        return {"data": str(prepare_hrsc_directory(args.source, args.output).resolve())}
    if args.command == "train-obb":
        from .detector import OBBDetector

        return OBBDetector(args.weights).train(
            args.data, args.epochs, args.imgsz, args.batch, args.device, args.project, args.name, workers=args.workers
        )
    if args.command == "predict-obb":
        from .detector import OBBDetector

        return OBBDetector(args.weights).predict_and_save(args.image, args.output, args.conf, imgsz=args.imgsz, device=args.device)
    if args.command == "evaluate-obb":
        from .evaluation import evaluate_model

        return evaluate_model(args.weights, args.data, args.output, args.split, args.conf, imgsz=args.imgsz, device=args.device)
    if args.command == "analyze-obb":
        from .analysis import analyze_errors

        return analyze_errors(args.weights, args.data, args.output, args.split, args.conf, args.iou, args.imgsz, args.device, args.cases, args.cam_layer)
    if args.command == "clean-dataset":
        from .augmentation import clean_yolo_obb_dataset

        return clean_yolo_obb_dataset(args.data, args.output)
    if args.command == "augment-dataset":
        from .augmentation import augment_yolo_obb_dataset

        return {"data": str(augment_yolo_obb_dataset(args.data, args.output, args.copies, args.seed).resolve())}
    if args.command == "gan-prepare-crops":
        from .generation import prepare_ship_crop_dataset

        return prepare_ship_crop_dataset(
            args.images,
            args.labels,
            args.output,
            output_size=args.output_size,
            context=args.context,
            max_per_image=args.max_per_image,
        )
    if args.command == "gan-train":
        from .generation import GANConfig, train_gan

        config = GANConfig(image_size=args.size, batch_size=args.batch, epochs=args.epochs, seed=args.seed)
        return {"checkpoint": str(train_gan(args.images, args.output, config, args.device, args.resume).resolve())}
    if args.command == "gan-generate":
        from .generation import generate_images

        return {"metadata": str(generate_images(args.checkpoint, args.output, args.count, args.seed, args.device).resolve())}
    if args.command == "pet-gan-prepare":
        from .pet_generation import prepare_oxford_pet_stylegan_dataset

        return prepare_oxford_pet_stylegan_dataset(
            args.manifest,
            args.output,
            resolution=args.resolution,
            context_ratio=args.context,
        )
    if args.command == "pet-gan-train":
        from .pet_generation import PetStyleGANConfig, train_pet_stylegan

        config = PetStyleGANConfig(
            species=args.species,
            total_kimg=args.kimg,
            batch_size=args.batch,
            snapshot_ticks=args.snap,
            workers=args.workers,
            seed=args.seed,
        )
        return train_pet_stylegan(
            args.data,
            args.output,
            args.base_model,
            config,
            dry_run=args.dry_run,
        )
    if args.command == "pet-gan-generate":
        from .pet_generation import generate_pet_images

        return {
            "metadata": str(
                generate_pet_images(
                    args.checkpoint,
                    args.output,
                    species=args.species,
                    count=args.count,
                    seed=args.seed,
                    truncation_psi=args.trunc,
                ).resolve()
            )
        }
    if args.command == "style-generate-dataset":
        from .generation import generate_style_augmented_dataset
        from .style_transfer import download_style_model

        model_path = Path(args.style)
        if not model_path.exists():
            model_path = download_style_model(args.style, args.cache)
        output_yaml = generate_style_augmented_dataset(
            args.data,
            model_path,
            args.output,
            args.copies,
            args.min_strength,
            args.max_strength,
            args.max_images,
            args.seed,
        )
        return {"data": str(output_yaml.resolve())}
    if args.command == "gan-evaluate":
        from .generation import evaluate_generation_quality

        return evaluate_generation_quality(args.real, args.generated, args.output, args.max_images, device=args.device)
    if args.command == "style-evaluate-paired":
        from .generation import evaluate_paired_style_quality

        return evaluate_paired_style_quality(args.metadata, args.output, args.max_images)
    if args.command == "review-generated":
        from .generation import record_human_review

        return {"review_file": str(record_human_review(args.output, args.image, args.accepted == "yes", args.note).resolve())}
    if args.command == "ui":
        from .ui import launch_ui

        launch_ui()
        return None
    raise ValueError(f"Unknown command: {args.command}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    main()
