"""Merge the keyword and meaning rankings into one list, then refine it.

Refinements after fusion are ``ResultStage`` objects. Dropping repeats is the only one
today; a reranker or a boost for well-reviewed products would be another, added in
``container.py`` without touching the search service.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from fashion_search.retrievers import Ranked


def reciprocal_rank_fusion(rankings: Sequence[Ranked], k: int = 60) -> Ranked:
    """Merge ranked lists by summing 1 / (k + rank) for every list a product appears in.

    Uses ranks only, so BM25 scores (unbounded) and cosine similarities (-1 to 1) never
    need to be put on a common scale. k = 60 is the value from Cormack, Clarke and
    Buettcher (SIGIR 2009); larger k flattens the advantage of the very top ranks.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking.ids.tolist(), start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    if not fused:
        return Ranked.empty()
    order = sorted(fused, key=lambda doc: (-fused[doc], doc))
    return Ranked(np.asarray(order, dtype=np.int64), np.asarray([fused[d] for d in order], dtype=np.float32))


class ResultStage(Protocol):
    def apply(self, ranked: Ranked, limit: int) -> Ranked:
        """Return at most ``limit`` results, re-ordered or filtered."""
        ...


class DuplicateFilter:
    """Keep the ranking order, but skip a product nearly identical to one already kept.

    Amazon lists colour and size variants of one item as separate products. Among the top
    30 results of the evaluation queries, 83% of pairs of title embeddings with cosine of
    0.92 or more were the same product in another colour or size, against 6% or fewer below
    it. The default threshold sits at that edge (notebooks/02_retrieval_experiments.ipynb).
    """

    def __init__(self, vectors: np.ndarray, threshold: float = 0.92) -> None:
        self._vectors = vectors
        self._threshold = threshold

    def apply(self, ranked: Ranked, limit: int) -> Ranked:
        if len(ranked) == 0:
            return ranked
        block = self._vectors[ranked.ids]
        kept: list[int] = []
        for position in range(len(ranked)):
            if kept and float(np.max(block[kept] @ block[position])) >= self._threshold:
                continue
            kept.append(position)
            if len(kept) == limit:
                break
        chosen = np.asarray(kept, dtype=np.int64)
        return Ranked(ranked.ids[chosen], ranked.scores[chosen])
