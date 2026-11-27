"""Customer-facing measures, each derived from an engineering metric.

The evaluation speaks in nDCG and precision; a merchandising lead or an executive asks
different questions. Each KPI below answers one of those questions and names the
engineering number it comes from, so the two views can never drift apart.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean
from typing import TYPE_CHECKING

from fashion_search.evaluation.metrics import percentile

if TYPE_CHECKING:
    from fashion_search.evaluation.runner import Outcome

LATENCY_BUDGET_MS = 1500.0


@dataclass(frozen=True)
class Kpi:
    key: str
    label: str
    question: str
    unit: str
    higher_is_better: bool
    source: str


KPIS: tuple[Kpi, ...] = (
    Kpi(
        "good_match_top3",
        "Good match in the top 3",
        "How often does a shopper see something that fits before scrolling?",
        "%",
        True,
        "Share of queries with at least one relevant product in positions 1 to 3",
    ),
    Kpi(
        "dead_end_searches",
        "Dead-end searches",
        "How often does a shopper get a first page with nothing usable on it?",
        "%",
        False,
        "Share of queries with no relevant product in the top 10",
    ),
    Kpi(
        "on_target_results",
        "On-target results",
        "Of what we show, how much actually fits the request?",
        "%",
        True,
        "Precision@10",
    ),
    Kpi(
        "requests_honoured",
        "Budget and age requests honoured",
        "When a shopper says 'under $40' or 'for a 6-year-old', do we respect it?",
        "%",
        True,
        "Share of returned products meeting the stated price and audience",
    ),
    Kpi(
        "unique_products",
        "Different products per page",
        "Is the first page ten choices, or the same item in several colours?",
        "of 10",
        True,
        "Results per page minus colour and size repeats",
    ),
    Kpi(
        "p95_response_ms",
        "Response time, 95th percentile",
        "Does search feel instant, within the 1.5 s budget?",
        "ms",
        False,
        "p95 of in-process search time",
    ),
)


def customer_kpis(outcomes: Sequence[Outcome], latency_ms: Sequence[float]) -> dict[str, float]:
    constrained = [o.constraints_met for o in outcomes if o.constraints_met is not None]
    return {
        "good_match_top3": round(100 * mean(any(o.relevant[:3]) for o in outcomes), 1),
        "dead_end_searches": round(100 * mean(not any(o.relevant) for o in outcomes), 1),
        "on_target_results": round(100 * mean(o.precision for o in outcomes), 1),
        "requests_honoured": round(100 * mean(constrained), 1) if constrained else 0.0,
        "unique_products": round(mean(o.returned - o.near_duplicates for o in outcomes), 2),
        "p95_response_ms": round(percentile(latency_ms, 95), 2),
    }
