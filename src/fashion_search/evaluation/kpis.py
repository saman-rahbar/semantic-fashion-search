"""Customer-facing measures, each derived from an engineering metric.

The evaluation speaks in nDCG and precision; a merchandising lead or an executive asks
different questions. Each KPI below answers one of those questions, says which
engineering number it comes from, and carries the function that measures it, so the
definition, the label and the calculation live in one place. Keys carry their unit, so
they read clearly in MLflow as well.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import mean
from typing import TYPE_CHECKING

from fashion_search.evaluation.metrics import percentile

if TYPE_CHECKING:
    from fashion_search.evaluation.runner import Outcome

LATENCY_BUDGET_MS = 1500.0

Measure = Callable[[Sequence["Outcome"], Sequence[float]], float]


def _good_match_top3(rows: Sequence[Outcome], _: Sequence[float]) -> float:
    return 100 * mean(any(o.relevant[:3]) for o in rows)


def _dead_ends(rows: Sequence[Outcome], _: Sequence[float]) -> float:
    return 100 * mean(not any(o.relevant) for o in rows)


def _on_target(rows: Sequence[Outcome], _: Sequence[float]) -> float:
    return 100 * mean(o.precision for o in rows)


def _requests_honoured(rows: Sequence[Outcome], _: Sequence[float]) -> float:
    constrained = [o.constraints_met for o in rows if o.constraints_met is not None]
    return 100 * mean(constrained) if constrained else 0.0


def _unique_products(rows: Sequence[Outcome], _: Sequence[float]) -> float:
    return mean(o.returned - o.near_duplicates for o in rows)


def _p95_latency(_: Sequence[Outcome], latency_ms: Sequence[float]) -> float:
    return percentile(latency_ms, 95)


@dataclass(frozen=True)
class Kpi:
    key: str
    label: str
    question: str
    unit: str
    higher_is_better: bool
    source: str
    measure: Measure = field(repr=False, compare=False)
    decimals: int = 1


KPIS: tuple[Kpi, ...] = (
    Kpi(
        "good_match_top3_pct",
        "Good match in the top 3",
        "How often does a shopper see something that fits before scrolling?",
        "%",
        True,
        "Share of queries with at least one relevant product in positions 1 to 3",
        _good_match_top3,
    ),
    Kpi(
        "dead_end_searches_pct",
        "Dead-end searches",
        "How often does a shopper get a first page with nothing usable on it?",
        "%",
        False,
        "Share of queries with no relevant product in the top 10",
        _dead_ends,
    ),
    Kpi(
        "on_target_results_pct",
        "On-target results",
        "Of what we show, how much actually fits the request?",
        "%",
        True,
        "Precision@10",
        _on_target,
    ),
    Kpi(
        "requests_honoured_pct",
        "Budget and age requests honoured",
        "When a shopper says 'under $40' or 'for a 6-year-old', do we respect it?",
        "%",
        True,
        "Share of returned products meeting the stated price and audience",
        _requests_honoured,
    ),
    Kpi(
        "unique_products_of_10",
        "Different products per page",
        "Is the first page ten choices, or the same item in several colours?",
        "of 10",
        True,
        "Results per page minus colour and size repeats",
        _unique_products,
        decimals=2,
    ),
    Kpi(
        "p95_response_ms",
        "Response time, 95th percentile",
        "Does search feel instant, within the 1.5 s budget?",
        "ms",
        False,
        "p95 of in-process search time",
        _p95_latency,
        decimals=2,
    ),
)


def customer_kpis(outcomes: Sequence[Outcome], latency_ms: Sequence[float]) -> dict[str, float]:
    return {kpi.key: round(kpi.measure(outcomes, latency_ms), kpi.decimals) for kpi in KPIS}


def describe(kpi: Kpi) -> dict[str, object]:
    """A KPI's definition without its function, for the dashboard."""
    return {
        "key": kpi.key,
        "label": kpi.label,
        "question": kpi.question,
        "unit": kpi.unit,
        "higher_is_better": kpi.higher_is_better,
        "source": kpi.source,
    }
