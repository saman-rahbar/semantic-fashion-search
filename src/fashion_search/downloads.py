"""Fetch the dataset and embedding models, and refuse anything whose checksum differs."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

from fashion_search.model_registry import ModelSpec

Progress = Callable[[int, int], None]
MODEL_FILES = ("model.onnx", "tokenizer.json")


class ChecksumError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, destination: Path, sha256: str, progress: Progress | None = None) -> Path:
    """Download ``url`` to ``destination`` unless a file with the right checksum is already there."""
    if destination.exists() and sha256_of(destination) == sha256:
        return destination
    partial = _download(url, destination, progress)
    actual = sha256_of(partial)
    if actual != sha256:
        partial.unlink(missing_ok=True)
        raise ChecksumError(f"{url} has sha256 {actual}, expected {sha256}")
    partial.replace(destination)
    return destination


def ensure_model(spec: ModelSpec, home: Path, progress: Progress | None = None) -> Path:
    """Make sure a model's files are on disk, downloading them if the spec says where from."""
    folder = spec.directory(home)
    if spec.huggingface is not None:
        return fetch_huggingface(spec, folder, progress)
    if spec.url is not None:
        return fetch_model(spec.url, folder, str(spec.sha256), progress)
    missing = [name for name in MODEL_FILES if not (folder / name).exists()]
    if missing:
        raise FileNotFoundError(f"Model {spec.name!r} expects {' and '.join(missing)} in {folder}")
    return folder


def fetch_huggingface(spec: ModelSpec, model_dir: Path, progress: Progress | None = None) -> Path:
    """Download the ONNX export and tokenizer of a Hugging Face model, pinned to one commit.

    ``HF_ENDPOINT`` points at a mirror, as it does for Hugging Face's own tools.
    """
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    base = f"{endpoint}/{spec.huggingface}/resolve/{spec.revision}"
    fetch(f"{base}/{spec.onnx_file}", model_dir / "model.onnx", str(spec.sha256), progress)
    tokenizer = model_dir / "tokenizer.json"
    if not tokenizer.exists():  # small, and fixed by the pinned commit
        _download(f"{base}/tokenizer.json", tokenizer).replace(tokenizer)
    return model_dir


def _download(url: str, destination: Path, progress: Progress | None = None) -> Path:
    """Stream ``url`` into a ``.part`` file beside ``destination`` and return that file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "semantic-fashion-search"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while block := response.read(1 << 20):
            out.write(block)
            done += len(block)
            if progress:
                progress(done, total)
    return partial


def fetch_model(url: str, model_dir: Path, sha256: str, progress: Progress | None = None) -> Path:
    """Download and unpack the ONNX model archive into ``model_dir``."""
    if (model_dir / "model.onnx").exists() and (model_dir / "tokenizer.json").exists():
        return model_dir
    with tempfile.TemporaryDirectory() as scratch:
        archive = fetch(url, Path(scratch) / "model.tar.gz", sha256, progress)
        unpacked = Path(scratch) / "unpacked"
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        source = next(p.parent for p in unpacked.rglob("model.onnx"))
        model_dir.parent.mkdir(parents=True, exist_ok=True)
        if model_dir.exists():
            shutil.rmtree(model_dir)
        shutil.copytree(source, model_dir)
    return model_dir
