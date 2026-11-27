"""How good a ranked list is (precision, nDCG), and how sure we can be that one version beats another."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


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
