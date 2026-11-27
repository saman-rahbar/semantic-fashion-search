"""How good a ranked list is (precision, nDCG), and how sure we can be that one version beats another."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np

REPEAT_TITLE_OVERLAP = 0.8
_SIZE_AND_COLOUR = re.compile(r"\([^)]*\)|\b(?:x{0,3}[sml]|x{1,3}l|\d*xl|small|medium|large|\d+)\b")


def precision_at_k(relevant: Sequence[bool], k: int) -> float:
    """Share of the k slots holding a relevant product. Empty slots count as misses."""
    return sum(bool(r) for r in relevant[:k]) / k


def ndcg_at_k(relevant: Sequence[bool], k: int, total_relevant: int) -> float:
    """Normalised discounted cumulative gain with 0/1 gains.

    The ideal ranking is built from the number of relevant products in the whole
    catalog, which the rule-based judgments let us count exactly.
    """
    ideal_hits = min(k, total_relevant)
    if ideal_hits == 0:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(relevant[:k]) if r)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg


def repeat_flags(titles: Sequence[str]) -> list[bool]:
    """For each result, whether its title, minus colour and size details, repeats one above it.

    Measured on titles rather than embeddings so the check does not share a signal with
    the embedding-based duplicate filter it is used to evaluate.
    """
    word_sets = [set(re.findall(r"[a-z]+", _SIZE_AND_COLOUR.sub(" ", t.lower()))) for t in titles]
    return [
        any(_overlap(current, earlier) >= REPEAT_TITLE_OVERLAP for earlier in word_sets[:i])
        for i, current in enumerate(word_sets)
    ]


def _overlap(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else float("nan")


def paired_bootstrap(
    treatment: Sequence[float], control: Sequence[float], *, samples: int = 10_000, seed: int = 7
) -> tuple[float, float, float]:
    """Mean of (treatment - control) over queries, with a 95% bootstrap interval."""
    diffs = np.asarray(treatment, dtype=np.float64) - np.asarray(control, dtype=np.float64)
    rng = np.random.default_rng(seed)
    resampled = rng.choice(diffs, size=(samples, diffs.size), replace=True).mean(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return float(diffs.mean()), float(low), float(high)
