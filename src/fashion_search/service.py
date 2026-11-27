"""The search pipeline: parse, filter, retrieve, fuse, remove duplicates, explain."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from fashion_search.catalog import document_text
from fashion_search.filters import CatalogFilter
from fashion_search.models import Hit, ParsedQuery, Product, SearchResult
from fashion_search.query_parser import QueryParser
from fashion_search.ranking import collapse_duplicates, reciprocal_rank_fusion
from fashion_search.retrievers import Ranked, Retriever
from fashion_search.text import stem, tokenize, words


class SearchService:
    """Runs one query through whichever parser and retrievers it was given.

    The service depends only on the ``QueryParser`` and ``Retriever`` protocols. The
    keyword baseline and the full hybrid system are the same class wired differently
    (see ``container.py``), which is what makes the comparison in the evaluation fair.
    """

    def __init__(
        self,
        products: Sequence[Product],
        parser: QueryParser,
        retrievers: Sequence[Retriever],
        *,
        vectors: np.ndarray | None = None,
        candidates: int = 100,
        rrf_k: int = 60,
        duplicate_threshold: float | None = None,
    ) -> None:
        if not retrievers:
            raise ValueError("SearchService needs at least one retriever")
        self.products = products
        self._parser = parser
        self._retrievers = tuple(retrievers)
        self._filter = CatalogFilter(products)
        self._vectors = vectors
        self._candidates = candidates
        self._rrf_k = rrf_k
        self._duplicate_threshold = duplicate_threshold if vectors is not None else None

    def search(self, query: str, limit: int = 10) -> SearchResult:
        started = time.perf_counter()
        parsed = self._parser.parse(query)
        allowed = self._filter.mask(parsed.filters)

        rankings = {r.name: r.retrieve(parsed.text, self._candidates, allowed) for r in self._retrievers}
        fused = (
            next(iter(rankings.values()))
            if len(rankings) == 1
            else reciprocal_rank_fusion(list(rankings.values()), k=self._rrf_k)
        )
        if self._vectors is not None and self._duplicate_threshold is not None:
            final = collapse_duplicates(fused, self._vectors, limit, self._duplicate_threshold)
        else:
            final = Ranked(fused.ids[:limit], fused.scores[:limit])

        pairs = zip(final.ids.tolist(), final.scores.tolist(), strict=True)
        hits = tuple(self._hit(row, score, rankings, parsed) for row, score in pairs)
        return SearchResult(parsed, hits, (time.perf_counter() - started) * 1000)

    def _hit(self, row: int, score: float, rankings: dict[str, Ranked], parsed: ParsedQuery) -> Hit:
        ranks = {}
        for name, ranking in rankings.items():
            position = np.flatnonzero(ranking.ids == row)
            if position.size:
                ranks[name] = int(position[0]) + 1
        product = self.products[row]
        return Hit(product, score, ranks, _matched_terms(parsed.text, product))


def _matched_terms(query: str, product: Product) -> tuple[str, ...]:
    """Query words that also appear in the product text, for the 'why this result' line."""
    product_stems = set(tokenize(document_text(product)))
    seen: list[str] = []
    for word in words(query):
        if stem(word) in product_stems and word not in seen:
            seen.append(word)
    return tuple(seen)
