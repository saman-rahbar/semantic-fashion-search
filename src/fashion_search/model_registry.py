"""The embedding models the service can use, and where each one comes from.

The default model is built in. Others are added as entries in ``models.toml``, with no
code changes: a public model downloaded from a checksummed archive, or your own model
exported to a local folder. Every model gets its own vectors in the index, so several
can be built, evaluated against each other and swapped with one setting.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "minilm"


class UnknownModelError(ValueError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    """Everything needed to load a model and use it the way it was trained."""

    name: str
    description: str = ""
    # Where the model comes from: exactly one of these three.
    huggingface: str | None = None  # a Hugging Face repo, such as "BAAI/bge-small-en-v1.5"
    url: str | None = None  # a .tar.gz holding model.onnx and tokenizer.json
    path: str | None = None  # a local folder holding the same two files, e.g. your own model
    revision: str | None = None  # the Hugging Face commit to pin; required with huggingface
    onnx_file: str = "onnx/model.onnx"  # where the ONNX export sits inside the Hugging Face repo
    sha256: str | None = None  # of model.onnx or the archive; required for anything downloaded
    pooling: str = "mean"  # "mean" or "cls", matching how the model was trained
    max_tokens: int = 128
    query_prefix: str = ""  # some models expect an instruction before a search query
    document_prefix: str = ""
    kind: str = "onnx"  # which encoder class runs it; see embeddings.ENCODERS

    def __post_init__(self) -> None:
        sources = [s for s in (self.huggingface, self.url, self.path) if s is not None]
        if len(sources) != 1:
            raise ValueError(f"Model {self.name!r}: give exactly one of huggingface, url or path")
        if self.path is None and not self.sha256:
            raise ValueError(f"Model {self.name!r}: a downloaded model needs its sha256")
        if self.huggingface is not None and not self.revision:
            raise ValueError(f"Model {self.name!r}: pin the Hugging Face commit with revision")
        if self.pooling not in {"mean", "cls"}:
            raise ValueError(f"Model {self.name!r}: pooling must be 'mean' or 'cls'")

    def directory(self, home: Path) -> Path:
        return Path(self.path) if self.path else home / "models" / self.name


BUILT_IN = {
    DEFAULT_MODEL: ModelSpec(
        name=DEFAULT_MODEL,
        description="sentence-transformers/all-MiniLM-L6-v2: 6 layers, 384 dimensions, Apache 2.0",
        # The ONNX export published by the Chroma project.
        url="https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz",
        sha256="913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3",
    ),
}


def load_registry(path: Path | None = None) -> dict[str, ModelSpec]:
    """Built-in models plus any defined in ``path``; an entry there can also replace a built-in one."""
    models = dict(BUILT_IN)
    if path is not None and path.exists():
        entries = tomllib.loads(path.read_text(encoding="utf-8")).get("model", {})
        for name, fields in entries.items():
            models[name] = ModelSpec(name=name, **fields)
    return models


def get_model(name: str, path: Path | None = None) -> ModelSpec:
    models = load_registry(path)
    if name not in models:
        raise UnknownModelError(f"Unknown model {name!r}. Known models: {', '.join(sorted(models))}")
    return models[name]
