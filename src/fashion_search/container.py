"""Wiring: the one place that decides which parts work together.

Every other module receives its collaborators as arguments. A pipeline variant is a short
description (which retrievers, whether to read constraints, whether to drop repeats), and
the embedding model is a setting. Adding a retriever, a stage or a model means writing
the class and adding a line here; nothing else changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fashion_search.catalog import load_products
from fashion_search.config import Settings
from fashion_search.domain import Product
from fashion_search.embeddings import Encoder, load_encoder
from fashion_search.indexer import IndexPaths
from fashion_search.query_parser import PassthroughParser, QueryParser, RuleBasedParser
from fashion_search.ranking import DuplicateFilter, ResultStage
from fashion_search.retrievers import KeywordRetriever, Retriever, SemanticRetriever
from fashion_search.service import SearchService


class IndexNotBuiltError(RuntimeError):
    pass


@dataclass(frozen=True)
class Variant:
    """One way of wiring the pipeline. The evaluation compares these side by side."""

    description: str
    retrievers: tuple[str, ...]
    reads_constraints: bool = True
    drops_repeats: bool = False


VARIANTS: dict[str, Variant] = {
    "keyword": Variant("BM25 over the raw query: the baseline", ("keyword",), reads_constraints=False),
    "keyword+parse": Variant("BM25, with budget and audience read from the query", ("keyword",)),
    "semantic": Variant("Embeddings only, with budget and audience", ("semantic",)),
    "hybrid": Variant("BM25 and embeddings, fused by rank", ("keyword", "semantic")),
    "hybrid+dedup": Variant(
        "Hybrid, with colour and size repeats dropped", ("keyword", "semantic"), drops_repeats=True
    ),
}
DEFAULT_VARIANT = "hybrid+dedup"
BASELINE_VARIANT = "keyword"

# The two engines the API, CLI and demo page offer: the shipped pipeline and the baseline.
ENGINES = {"hybrid": DEFAULT_VARIANT, "keyword": BASELINE_VARIANT}


@dataclass(frozen=True)
class Artifacts:
    """Everything loaded from disk once and shared by every variant: one model's view of the index."""

    model: str
    products: Sequence[Product]
    keyword: KeywordRetriever
    vectors: np.ndarray
    encoder: Encoder

    def retriever(self, name: str) -> Retriever:
        if name == "keyword":
            return self.keyword
        if name == "semantic":
            return SemanticRetriever(self.vectors, self.encoder)
        raise ValueError(f"Unknown retriever {name!r}")


def load_artifacts(settings: Settings, encoder: Encoder | None = None) -> Artifacts:
    paths = IndexPaths(settings.index_dir)
    if not paths.has_model(settings.model):
        raise IndexNotBuiltError(
            f"No index for model {settings.model!r} in {settings.index_dir}. "
            f"Run `fashion-search build --model {settings.model}` first."
        )
    return Artifacts(
        model=settings.model,
        products=load_products(paths.products),
        keyword=KeywordRetriever.load(paths.keyword),
        vectors=np.load(paths.vectors(settings.model)),
        encoder=encoder or load_encoder(settings.model_spec, settings.home),
    )


def build_service(artifacts: Artifacts, settings: Settings, variant: str = DEFAULT_VARIANT) -> SearchService:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}. Choose from {sorted(VARIANTS)}")
    spec = VARIANTS[variant]
    parser: QueryParser = RuleBasedParser() if spec.reads_constraints else PassthroughParser()
    stages: list[ResultStage] = []
    if spec.drops_repeats:
        stages.append(DuplicateFilter(artifacts.vectors, settings.duplicate_threshold))
    return SearchService(
        artifacts.products,
        parser,
        [artifacts.retriever(name) for name in spec.retrievers],
        stages=stages,
        candidates=settings.candidates,
        rrf_k=settings.rrf_k,
    )
