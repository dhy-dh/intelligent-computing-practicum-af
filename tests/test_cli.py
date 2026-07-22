from __future__ import annotations

from obb_lab.cli import build_parser


def test_all_a_to_f_commands_are_registered() -> None:
    parser = build_parser()
    for command in (
        "segment",
        "style",
        "train-obb",
        "evaluate-obb",
        "analyze-obb",
        "augment-dataset",
        "gan-train",
        "gan-evaluate",
        "ui",
    ):
        args = [command]
        if command == "segment":
            args += ["--image", "demo.jpg"]
        elif command == "style":
            args += ["--source", "demo.jpg", "--style", "mosaic"]
        elif command == "train-obb":
            args += ["--data", "data.yaml"]
        elif command in {"evaluate-obb", "analyze-obb"}:
            args += ["--weights", "best.pt", "--data", "data.yaml"]
        elif command == "augment-dataset":
            args += ["--data", "data.yaml", "--output", "out"]
        elif command == "gan-train":
            args += ["--images", "images"]
        elif command == "gan-evaluate":
            args += ["--real", "real", "--generated", "fake"]
        parsed = parser.parse_args(args)
        assert parsed.command == command

