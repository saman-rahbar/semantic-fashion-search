"""Preparation, run once: raw dump to a clean catalog, a keyword index and product embeddings."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from fashion_search.catalog import build_catalog, document_text, embedding_text, read_records, save_products
from fashion_search.downloads import sha256_of
from fashion_search.embeddings import Encoder
from fashion_search.retrievers import KeywordRetriever

PRODUCTS_FILE = "products.jsonl"
VECTORS_FILE = "vectors.npy"
KEYWORD_DIR = "keyword"
MANIFEST_FILE = "manifest.json"

Log = Callable[[str], None]


@dataclass(frozen=True)
class IndexPaths:
    root: Path

    @property
    def products(self) -> Path:
        return self.root / PRODUCTS_FILE

    @property
    def vectors(self) -> Path:
        return self.root / VECTORS_FILE

    @property
    def keyword(self) -> Path:
        return self.root / KEYWORD_DIR

    @property
    def manifest(self) -> Path:
        return self.root / MANIFEST_FILE

    def exists(self) -> bool:
        return self.manifest.exists() and self.products.exists() and self.vectors.exists()


def build_index(
    dataset: Path,
    encoder: Encoder,
    out: Path,
    *,
    scope: str = "priced",
    log: Log = print,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    """Build every artifact the service needs and write a manifest describing them."""
    if scope not in {"priced", "all"}:
        raise ValueError(f"scope must be 'priced' or 'all', got {scope!r}")
    paths = IndexPaths(out)
    started = time.perf_counter()

    log(f"Reading {dataset.name}")
    products = build_catalog(read_records(dataset), require_price=scope == "priced")
    save_products(products, paths.products)
    log(f"Kept {len(products):,} products ({scope} scope)")

    log("Building the keyword index")
    KeywordRetriever.build([document_text(p) for p in products]).save(paths.keyword)

    log("Embedding product titles")
    titles = [embedding_text(p) for p in products]
    vectors = encoder.encode(titles, progress=(lambda n: progress(n, len(titles))) if progress else None)
    np.save(paths.vectors, vectors)

    manifest: dict[str, object] = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": {"file": dataset.name, "sha256": sha256_of(dataset)},
        "model": {
            "name": "sentence-transformers/all-MiniLM-L6-v2",
            "dimensions": int(vectors.shape[1]),
            "embedded_text": "title",
        },
        "scope": scope,
        "products": len(products),
        "audiences": dict(Counter(p.audience.value for p in products).most_common()),
        "build_seconds": round(time.perf_counter() - started, 1),
    }
    paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"Done in {manifest['build_seconds']} s")
    return manifest
