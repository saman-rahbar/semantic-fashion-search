"""Two ways of finding candidate products for a piece of text.

Both return the same ``Ranked`` shape and accept the same ``allowed`` mask, so the
service can combine any number of them without knowing how each one works.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy import sparse

from fashion_search.embeddings import Encoder
from fashion_search.text import tokenize


@dataclass(frozen=True)
class Ranked:
    """Product row numbers, best first, with the score that put them there."""

    ids: np.ndarray
    scores: np.ndarray

    @classmethod
    def empty(cls) -> Ranked:
        return cls(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.ids)

    def head(self, n: int) -> Ranked:
        return Ranked(self.ids[:n], self.scores[:n])


class Retriever(Protocol):
    name: str

    def retrieve(self, text: str, k: int, allowed: np.ndarray | None = None) -> Ranked: ...


def top_k(scores: np.ndarray, k: int, allowed: np.ndarray | None = None, *, positive_only: bool = False) -> Ranked:
    """The k highest scores, optionally restricted to rows where ``allowed`` is True."""
    scores = scores.astype(np.float32, copy=True)
    if allowed is not None:
        scores[~allowed] = -np.inf
    eligible = np.flatnonzero(scores > 0) if positive_only else np.flatnonzero(np.isfinite(scores))
    if eligible.size == 0:
        return Ranked.empty()
    k = min(k, eligible.size)
    best = eligible[np.argpartition(-scores[eligible], k - 1)[:k]]
    best = best[np.argsort(-scores[best], kind="stable")]
    return Ranked(best.astype(np.int64), scores[best])


class KeywordRetriever:
    """Okapi BM25 over a precomputed sparse matrix of per-term document weights.

    Every term weight is computed once at build time, so answering a query is a column
    slice and a sum: a few milliseconds for 50,000 products.
    """

    name = "keyword"

    def __init__(self, weights: sparse.csc_matrix, vocabulary: dict[str, int]) -> None:
        self._weights = weights
        self._vocabulary = vocabulary

    @classmethod
    def build(cls, documents: Sequence[str], *, k1: float = 1.2, b: float = 0.75) -> KeywordRetriever:
        vocabulary: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        counts: list[int] = []
        for row, document in enumerate(documents):
            for term, count in Counter(tokenize(document)).items():
                rows.append(row)
                cols.append(vocabulary.setdefault(term, len(vocabulary)))
                counts.append(count)

        n_docs, n_terms = len(documents), max(len(vocabulary), 1)
        tf = sparse.coo_matrix((np.asarray(counts, dtype=np.float32), (rows, cols)), shape=(n_docs, n_terms))
        doc_length = np.asarray(tf.sum(axis=1)).ravel()
        avg_length = float(doc_length.mean()) if n_docs else 1.0
        doc_freq = np.bincount(tf.col, minlength=n_terms)
        idf = np.log1p((n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

        norm = k1 * (1 - b + b * doc_length[tf.row] / max(avg_length, 1e-9))
        weight = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + norm)
        matrix = sparse.csc_matrix((weight.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)
        return cls(matrix, vocabulary)

    def retrieve(self, text: str, k: int, allowed: np.ndarray | None = None) -> Ranked:
        columns = sorted({self._vocabulary[t] for t in tokenize(text) if t in self._vocabulary})
        if not columns:
            return Ranked.empty()
        scores = np.asarray(self._weights[:, columns].sum(axis=1)).ravel()
        return top_k(scores, k, allowed, positive_only=True)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(directory / "bm25.npz", self._weights)
        (directory / "vocabulary.json").write_text(json.dumps(self._vocabulary), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> KeywordRetriever:
        weights = sparse.load_npz(directory / "bm25.npz").tocsc()
        vocabulary = json.loads((directory / "vocabulary.json").read_text(encoding="utf-8"))
        return cls(weights, vocabulary)


class SemanticRetriever:
    """Exact cosine similarity between the query embedding and every product embedding.

    One matrix product over 49,337 x 384 floats takes about 0.7 ms. At this size that is
    faster than an approximate index, and filtering stays exact.
    """

    name = "semantic"

    def __init__(self, vectors: np.ndarray, encoder: Encoder) -> None:
        self.vectors = vectors
        self._encoder = encoder

    def retrieve(self, text: str, k: int, allowed: np.ndarray | None = None) -> Ranked:
        return top_k(self.vectors @ self._encoder.encode_query(text), k, allowed)
