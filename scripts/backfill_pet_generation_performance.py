from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from obb_lab.reliability import sha256_file


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def backfill_species(species: str) -> dict[str, int | float | str]:
    metadata = ROOT / f"runs/generation/oxford_pet/{species}/generated/generation_metadata.jsonl"
    probe_metadata = ROOT / f"tmp/performance_probe/{species}/generation_metadata.jsonl"
    records = load_jsonl(metadata)
    probe = load_jsonl(probe_metadata)[-1]
    probe_performance = probe["performance"]
    batch_outputs: dict[str, set[str]] = {}
    for record in records:
        batch_id = str(record.get("batch_id", ""))
        output = str(record.get("output", ""))
        if batch_id and output:
            batch_outputs.setdefault(batch_id, set()).add(str(Path(output).resolve()).casefold())

    updated = 0
    for record in records:
        if record.get("performance"):
            continue
        batch_id = str(record.get("batch_id", ""))
        batch_count = len(batch_outputs.get(batch_id, ()))
        batch_elapsed = record.get("batch_elapsed_seconds")
        milliseconds = (
            float(batch_elapsed) * 1000.0 / batch_count
            if batch_elapsed is not None and batch_count
            else None
        )
        record["performance"] = {
            "milliseconds_per_image": milliseconds,
            "gpu_peak_memory_mb": probe_performance.get("gpu_peak_memory_mb", 0.0),
            "gpu_memory_scope": probe_performance.get("gpu_memory_scope", "unavailable"),
            "gpu_monitor_samples": probe_performance.get("gpu_monitor_samples", 0),
            "measurement": (
                "historical batch wall time plus same-checkpoint representative NVML probe"
            ),
            "gpu_probe_metadata": str(probe_metadata.resolve()),
            "gpu_probe_metadata_sha256": sha256_file(probe_metadata),
        }
        updated += 1

    temporary = metadata.with_suffix(metadata.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(metadata)
    return {
        "records": len(records),
        "updated": updated,
        "gpu_peak_memory_mb": float(probe_performance.get("gpu_peak_memory_mb", 0.0)),
        "gpu_memory_scope": str(probe_performance.get("gpu_memory_scope", "unavailable")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill pet generation performance metadata")
    parser.add_argument("--species", choices=("cat", "dog", "all"), default="all")
    args = parser.parse_args()
    species_values = ("cat", "dog") if args.species == "all" else (args.species,)
    result = {species: backfill_species(species) for species in species_values}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
