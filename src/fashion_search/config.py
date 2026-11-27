"""Runtime settings.

Every value has a default that works out of the box, and every value can be
overridden with an environment variable named ``FASHION_SEARCH_<FIELD>``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

DATASET_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Amazon_Fashion.jsonl.gz"
)
DATASET_SHA256 = "0b121c7494b0216ba3bf80adce9c79286fe08f14086966f841fe6716e1a24b73"

# ONNX export of sentence-transformers/all-MiniLM-L6-v2 (Apache 2.0), as published
# by the Chroma project. Pinned by checksum so a changed file fails loudly.
MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"


@dataclass(frozen=True)
class Settings:
    home: Path = Path("data")
    dataset_url: str = DATASET_URL
    dataset_sha256: str = DATASET_SHA256
    model_url: str = MODEL_URL
    model_sha256: str = MODEL_SHA256

    # "priced" keeps listings that show a price; "all" keeps every listing.
    catalog_scope: str = "priced"

    # Retrieval and ranking knobs. See docs/design.md for how each was chosen.
    candidates: int = 100
    rrf_k: int = 60
    duplicate_threshold: float = 0.92
    default_limit: int = 10

    @property
    def dataset_path(self) -> Path:
        return self.home / "raw" / "meta_Amazon_Fashion.jsonl.gz"

    @property
    def model_dir(self) -> Path:
        return self.home / "models" / "all-MiniLM-L6-v2"

    @property
    def index_dir(self) -> Path:
        return self.home / "index"

    @classmethod
    def from_env(cls, **overrides: object) -> Settings:
        values: dict[str, object] = {}
        for spec in fields(cls):
            raw = os.environ.get(f"FASHION_SEARCH_{spec.name.upper()}")
            if raw is None:
                continue
            default = getattr(cls, spec.name)
            values[spec.name] = type(default)(raw)
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)  # type: ignore[arg-type]
