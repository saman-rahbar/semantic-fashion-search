"""Preparation, run once: raw dump to a clean catalog, a keyword index and product embeddings.

The catalog and keyword index are shared. Embeddings are stored per model, so building
with a second model adds its vectors next to the first instead of replacing them. If the
catalog itself changes, every model's vectors are dropped, since their rows no longer
line up with the products.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from fashion_search.catalog import build_catalog, document_text, embedding_text, read_records, save_products
from fashion_search.downloads import sha256_of
from fashion_search.embeddings import Encoder
from fashion_search.retrievers import KeywordRetriever

Log = Callable[[str], None]
Progress = Callable[[int, int], None]


@dataclass(frozen=True)
class IndexPaths:
    root: Path

    @property
    def products(self) -> Path:
        return self.root / "products.jsonl"

    @property
    def keyword(self) -> Path:
        return self.root / "keyword"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    def vectors(self, model: str) -> Path:
        return self.root / "vectors" / f"{model}.npy"

    def read_manifest(self) -> dict[str, Any]:
        if not self.manifest.exists():
            return {}
        manifest: dict[str, Any] = json.loads(self.manifest.read_text(encoding="utf-8"))
        return manifest

    def has_model(self, model: str) -> bool:
        return (
            self.products.exists() and self.vectors(model).exists() and model in self.read_manifest().get("models", {})
        )


def build_index(
    dataset: Path,
    encoder: Encoder,
    out: Path,
    *,
    model: str,
    scope: str = "priced",
    log: Log = print,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Build the catalog, keyword index and this model's embeddings, and record them in the manifest."""
    if scope not in {"priced", "all"}:
        raise ValueError(f"scope must be 'priced' or 'all', got {scope!r}")
    paths = IndexPaths(out)
    started = time.perf_counter()

    log(f"Reading {dataset.name}")
    products = build_catalog(read_records(dataset), require_price=scope == "priced")
    save_products(products, paths.products)
    log(f"Kept {len(products):,} products ({scope} scope)")
    manifest = _manifest_for_catalog(paths, dataset, scope, products_count=len(products), log=log)
    manifest["audiences"] = dict(Counter(p.audience.value for p in products).most_common())

    log("Building the keyword index")
    KeywordRetriever.build([document_text(p) for p in products]).save(paths.keyword)

    log(f"Embedding product titles with {model}")
    titles = [embedding_text(p) for p in products]
    report = (lambda done: progress(done, len(titles))) if progress else None
    vectors = encoder.encode_documents(titles, progress=report)
    paths.vectors(model).parent.mkdir(parents=True, exist_ok=True)
    np.save(paths.vectors(model), vectors)

    manifest["models"][model] = {
        "dimensions": int(vectors.shape[1]),
        "embedded_text": "title",
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "build_seconds": round(time.perf_counter() - started, 1),
    }
    paths.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"Done in {manifest['models'][model]['build_seconds']} s")
    return manifest


def _manifest_for_catalog(
    paths: IndexPaths, dataset: Path, scope: str, *, products_count: int, log: Log
) -> dict[str, Any]:
    """Keep the previous manifest's models if the catalog is unchanged, otherwise start afresh."""
    catalog_sha256 = hashlib.sha256(paths.products.read_bytes()).hexdigest()
    previous = paths.read_manifest()
    if previous.get("catalog_sha256") == catalog_sha256:
        return previous
    if previous.get("models"):
        log("The catalog changed, so vectors built for other models were removed")
        for name in previous["models"]:
            paths.vectors(name).unlink(missing_ok=True)
    return {
        "dataset": {"file": dataset.name, "sha256": sha256_of(dataset)},
        "scope": scope,
        "products": products_count,
        "catalog_sha256": catalog_sha256,
        "models": {},
    }
