from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse


class IntegrityError(RuntimeError):
    """Raised when a downloaded artifact does not match its expected digest."""


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def exclusive_file_lock(
    path: Path,
    timeout_s: float = 900.0,
    stale_after_s: float = 3600.0,
) -> Iterator[None]:
    """Portable inter-process lock based on atomic lock-file creation."""

    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    while True:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(json.dumps({"pid": os.getpid(), "created_at": time.time()}))
            break
        except FileExistsError:
            try:
                age = time.time() - path.stat().st_mtime
                if age > stale_after_s:
                    path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() - started >= timeout_s:
                raise TimeoutError(f"Timed out waiting for artifact lock: {path}")
            time.sleep(0.25 + random.random() * 0.25)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def robust_download(
    url: str,
    destination: Path,
    *,
    sha256_prefix: str | None = None,
    retries: int = 8,
    timeout_s: float = 60.0,
) -> Path:
    """Download with resume, retry, cross-process locking and atomic promotion."""

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = sha256_prefix.lower() if sha256_prefix else None
    lock_path = destination.with_suffix(destination.suffix + ".lock")
    partial = destination.with_suffix(destination.suffix + ".part")

    with exclusive_file_lock(lock_path):
        if destination.exists():
            if expected is None or sha256_file(destination).startswith(expected):
                return destination
            destination.unlink()

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                headers = {"User-Agent": "obb-lab/1.0"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=timeout_s) as response:
                    status = getattr(response, "status", 200)
                    append = offset > 0 and status == 206
                    mode = "ab" if append else "wb"
                    content_range = response.headers.get("Content-Range", "")
                    content_length = response.headers.get("Content-Length")
                    expected_size: int | None = None
                    if "/" in content_range and content_range.rsplit("/", 1)[1].isdigit():
                        expected_size = int(content_range.rsplit("/", 1)[1])
                    elif content_length and content_length.isdigit():
                        expected_size = (offset if append else 0) + int(content_length)
                    with partial.open(mode) as output:
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            output.write(chunk)
                        output.flush()
                        os.fsync(output.fileno())
                if expected_size is not None and partial.stat().st_size < expected_size:
                    raise OSError(
                        f"Incomplete download for {url}: {partial.stat().st_size}/{expected_size} bytes"
                    )
                if expected is not None:
                    actual = sha256_file(partial)
                    if not actual.startswith(expected):
                        partial.unlink(missing_ok=True)
                        raise IntegrityError(
                            f"SHA256 mismatch for {url}: expected prefix {expected}, got {actual}"
                        )
                os.replace(partial, destination)
                return destination
            except (OSError, urllib.error.URLError, IntegrityError) as error:
                last_error = error
                if attempt == retries:
                    break
                time.sleep(min(30.0, 2.0 ** (attempt - 1)) + random.random())
        raise RuntimeError(f"Download failed after {retries} attempts: {url}") from last_error


def ensure_torchvision_weight(url: str, sha256_prefix: str | None = None) -> Path:
    """Populate Torch Hub's canonical checkpoint cache using robust_download."""

    import torch

    filename = Path(urlparse(url).path).name
    if not filename:
        raise ValueError(f"Cannot determine checkpoint filename from URL: {url}")
    cache = Path(torch.hub.get_dir()) / "checkpoints" / filename
    return robust_download(url, cache, sha256_prefix=sha256_prefix)


def atomic_write_json(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)
    return path
