from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/generation/oxford_pet/pretrained_vs_finetuned.png"
CELL = 320
HEADER = 42


def first_image(directory: Path) -> Path:
    images = sorted(path for path in directory.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise FileNotFoundError(f"No image found in {directory}")
    return images[0]


def fit_square(path: Path) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail((CELL, CELL), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (CELL, CELL), "white")
    canvas.paste(image, ((CELL - image.width) // 2, (CELL - image.height) // 2))
    return canvas


def main() -> None:
    rows = [
        (
            "Cat",
            ROOT / "runs/generation/oxford_pet/cat/baseline_pretrained/generated_00000.png",
            ROOT / "runs/generation/oxford_pet/cat/generated/generated_00000.png",
            first_image(ROOT / "data/processed/oxford_iiit_pet_stylegan/cat/val"),
        ),
        (
            "Dog",
            ROOT / "runs/generation/oxford_pet/dog/baseline_pretrained/generated_00000.png",
            ROOT / "runs/generation/oxford_pet/dog/generated/generated_00000.png",
            first_image(ROOT / "data/processed/oxford_iiit_pet_stylegan/dog/val"),
        ),
    ]
    canvas = Image.new("RGB", (CELL * 3, (CELL + HEADER) * len(rows)), "#f4f6f8")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=22)
    labels = ("Online AFHQ base", "Oxford fine-tuned", "Oxford validation")
    for row_index, (species, baseline, fine_tuned, real) in enumerate(rows):
        y = row_index * (CELL + HEADER)
        for column, (label, path) in enumerate(zip(labels, (baseline, fine_tuned, real), strict=True)):
            x = column * CELL
            draw.rectangle((x, y, x + CELL, y + HEADER), fill="#1f2937")
            title = f"{species}: {label}"
            draw.text((x + 10, y + 9), title, fill="white", font=font)
            canvas.paste(fit_square(path), (x, y + HEADER))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT, compress_level=1)
    print(OUTPUT)


if __name__ == "__main__":
    main()
