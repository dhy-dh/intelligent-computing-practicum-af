from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from obb_lab.pet_generation import build_pet_model_lineage, sha256_file


ROOT = Path(__file__).resolve().parents[1]


def enrich_species(species: str) -> int:
    metadata = ROOT / f"runs/generation/oxford_pet/{species}/generated/generation_metadata.jsonl"
    records = [
        json.loads(line)
        for line in metadata.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lineage_cache: dict[tuple[str, str], dict] = {}
    for record in records:
        model = record["model"]
        checkpoint = Path(model["checkpoint"])
        checkpoint_hash = model.get("checkpoint_sha256") or sha256_file(checkpoint)
        key = (str(checkpoint.resolve()), checkpoint_hash)
        if key not in lineage_cache:
            lineage_cache[key] = build_pet_model_lineage(
                checkpoint,
                species=species,
                checkpoint_hash=checkpoint_hash,
            )
        model["training_lineage"] = lineage_cache[key]

    temporary = metadata.with_suffix(metadata.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(metadata)
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed fine-tune lineage in every pet generation record")
    parser.add_argument("--species", choices=("cat", "dog", "all"), default="all")
    args = parser.parse_args()
    species_values = ("cat", "dog") if args.species == "all" else (args.species,)
    result = {species: enrich_species(species) for species in species_values}
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
