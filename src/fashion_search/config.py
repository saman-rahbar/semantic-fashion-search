"""Runtime settings.

Every value has a default that works out of the box, and every value can be
overridden with an environment variable named ``FASHION_SEARCH_<FIELD>``, for example
``FASHION_SEARCH_MODEL=bge-small``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

from fashion_search.model_registry import DEFAULT_MODEL, ModelSpec, get_model

DATASET_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Amazon_Fashion.jsonl.gz"
)
DATASET_SHA256 = "0b121c7494b0216ba3bf80adce9c79286fe08f14086966f841fe6716e1a24b73"


@dataclass(frozen=True)
class Settings:
    home: Path = Path("data")
    dataset_url: str = DATASET_URL
    dataset_sha256: str = DATASET_SHA256

    # Which embedding model to use, by name; see models.toml.
    model: str = DEFAULT_MODEL
    models_file: Path = Path("models.toml")

    # "priced" keeps listings that show a price; "all" keeps every listing.
    catalog_scope: str = "priced"

    # Retrieval and ranking knobs. See docs/design.md for how each was chosen.
    candidates: int = 100
    rrf_k: int = 60
    duplicate_threshold: float = 0.92

    @property
    def dataset_path(self) -> Path:
        return self.home / "raw" / "meta_Amazon_Fashion.jsonl.gz"

    @property
    def index_dir(self) -> Path:
        return self.home / "index"

    @property
    def model_spec(self) -> ModelSpec:
        return get_model(self.model, self.models_file)

    @classmethod
    def from_env(cls, **overrides: object) -> Settings:
        values: dict[str, object] = {}
        for spec in fields(cls):
            raw = os.environ.get(f"FASHION_SEARCH_{spec.name.upper()}")
            if raw is not None:
                values[spec.name] = type(getattr(cls, spec.name))(raw)
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)  # type: ignore[arg-type]
