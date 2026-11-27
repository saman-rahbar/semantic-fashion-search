"""Composition root: the one place that decides which concrete classes work together.

Everything else receives its collaborators through the constructor. Adding a new
retriever or parser means writing the class and adding a line to ``VARIANTS``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from fashion_search.catalog import load_products
from fashion_search.config import Settings
from fashion_search.embeddings import Encoder, OnnxEncoder
from fashion_search.indexer import IndexPaths
from fashion_search.models import Product
from fashion_search.query_parser import PassthroughParser, RuleBasedParser
from fashion_search.retrievers import KeywordRetriever, SemanticRetriever
from fashion_search.service import SearchService


class IndexNotBuiltError(RuntimeError):
    pass


@dataclass(frozen=True)
class Artifacts:
    """Everything loaded from disk once and shared by every service variant."""

    products: Sequence[Product]
    keyword: KeywordRetriever
    vectors: np.ndarray
    encoder: Encoder

    @property
    def semantic(self) -> SemanticRetriever:
        return SemanticRetriever(self.vectors, self.encoder)


def load_artifacts(settings: Settings, encoder: Encoder | None = None) -> Artifacts:
    paths = IndexPaths(settings.index_dir)
    if not paths.exists():
        raise IndexNotBuiltError(f"No index found in {settings.index_dir}. Run `fashion-search build` first.")
    return Artifacts(
        products=load_products(paths.products),
        keyword=KeywordRetriever.load(paths.keyword),
        vectors=np.load(paths.vectors),
        encoder=encoder or OnnxEncoder(settings.model_dir),
    )


Builder = Callable[[Artifacts, Settings], SearchService]

VARIANTS: dict[str, Builder] = {
    # What the shop has today: BM25 over the raw query, no understanding of constraints.
    "keyword": lambda a, s: SearchService(a.products, PassthroughParser(), [a.keyword]),
    # The same keyword engine, with budget and audience read out of the query.
    "keyword+parse": lambda a, s: SearchService(a.products, RuleBasedParser(), [a.keyword]),
    # Embeddings only, with constraints.
    "semantic": lambda a, s: SearchService(a.products, RuleBasedParser(), [a.semantic], candidates=s.candidates),
    # BM25 and embeddings fused with reciprocal rank fusion.
    "hybrid": lambda a, s: SearchService(
        a.products,
        RuleBasedParser(),
        [a.keyword, a.semantic],
        candidates=s.candidates,
        rrf_k=s.rrf_k,
    ),
    # The production configuration: hybrid, with colour and size variants collapsed.
    "hybrid+dedup": lambda a, s: SearchService(
        a.products,
        RuleBasedParser(),
        [a.keyword, a.semantic],
        vectors=a.vectors,
        candidates=s.candidates,
        rrf_k=s.rrf_k,
        duplicate_threshold=s.duplicate_threshold,
    ),
}

DEFAULT_VARIANT = "hybrid+dedup"
BASELINE_VARIANT = "keyword"


def build_service(artifacts: Artifacts, settings: Settings, variant: str = DEFAULT_VARIANT) -> SearchService:
    try:
        return VARIANTS[variant](artifacts, settings)
    except KeyError:
        raise ValueError(f"Unknown variant {variant!r}. Choose from {sorted(VARIANTS)}") from None
