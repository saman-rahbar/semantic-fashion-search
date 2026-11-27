"""Run every pipeline variant over the test queries, score the results and write the report."""

from __future__ import annotations

import json
import os
import platform
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from fashion_search.config import Settings
from fashion_search.container import BASELINE_VARIANT, DEFAULT_VARIANT, VARIANTS, build_service, load_artifacts
from fashion_search.domain import Product, SearchResult
from fashion_search.evaluation.judgments import QuerySpec, load_queries
from fashion_search.evaluation.metrics import ndcg_at_k, paired_bootstrap, percentile, precision_at_k, repeat_flags
from fashion_search.evaluation.report import render_report
from fashion_search.service import SearchService

K = 10
CATEGORIES = ("brief", "intent", "constrained", "keyword")


@dataclass(frozen=True)
class Outcome:
    """How one variant did on one query."""

    variant: str
    query_id: str
    category: str
    precision: float
    distinct_precision: float
    ndcg: float
    constraints_met: float | None
    near_duplicates: int
    returned: int
    titles: list[str]
    prices: list[float | None]
    relevant: list[bool]


def run_evaluation(
    settings: Settings,
    queries_path: Path,
    report_path: Path,
    *,
    repeats: int = 20,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    specs = load_queries(queries_path)
    artifacts = load_artifacts(settings)
    log(f"Counting relevant products for {len(specs)} queries")
    totals = count_relevant(specs, artifacts.products)

    outcomes: list[Outcome] = []
    latency: dict[str, list[float]] = {}
    for variant in VARIANTS:
        log(f"Running {variant}")
        service = build_service(artifacts, settings, variant)
        scored, latency[variant] = run_queries(service, variant, specs, totals, repeats=repeats)
        outcomes += scored

    summary = summarise(outcomes, latency, specs)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(summary, outcomes, specs, totals, repeats=repeats), encoding="utf-8")
    report_path.with_suffix(".json").write_text(
        json.dumps({"summary": summary, "outcomes": [asdict(o) for o in outcomes]}, indent=2), encoding="utf-8"
    )
    return summary


def run_queries(
    service: SearchService, variant: str, specs: Sequence[QuerySpec], totals: dict[str, int], *, repeats: int = 0
) -> tuple[list[Outcome], list[float]]:
    """Score every query once, then time ``repeats`` more passes over the set for latency."""
    outcomes = [score_query(variant, s, service.search(s.text, limit=K), totals[s.id]) for s in specs]
    latency = [service.search(s.text, limit=K).took_ms for _ in range(repeats) for s in specs]
    return outcomes, latency


def score_query(variant: str, spec: QuerySpec, result: SearchResult, total_relevant: int) -> Outcome:
    products = [h.product for h in result.hits]
    relevant = [spec.is_relevant(p) for p in products]
    met = [spec.meets_constraints(p) for p in products]
    repeats = repeat_flags([p.title for p in products])
    distinct = [r and not d for r, d in zip(relevant, repeats, strict=True)]
    return Outcome(
        variant=variant,
        query_id=spec.id,
        category=spec.category,
        precision=precision_at_k(relevant, K),
        distinct_precision=precision_at_k(distinct, K),
        ndcg=ndcg_at_k(relevant, K, total_relevant),
        constraints_met=(sum(met) / len(met) if met else 0.0) if spec.has_constraints else None,
        near_duplicates=sum(repeats),
        returned=len(products),
        titles=[p.title for p in products],
        prices=[p.price for p in products],
        relevant=relevant,
    )


def count_relevant(specs: Sequence[QuerySpec], products: Sequence[Product]) -> dict[str, int]:
    """How many catalog products each query's rules accept; the denominator for nDCG."""
    return {s.id: sum(1 for p in products if s.is_relevant(p)) for s in specs}


def aggregate(rows: Sequence[Outcome]) -> dict[str, Any]:
    """Mean quality metrics over one variant's queries."""
    constrained = [o.constraints_met for o in rows if o.constraints_met is not None]
    return {
        "precision_at_10": round(mean(o.precision for o in rows), 3),
        "distinct_precision_at_10": round(mean(o.distinct_precision for o in rows), 3),
        "ndcg_at_10": round(mean(o.ndcg for o in rows), 3),
        "constraints_met": round(mean(constrained), 3) if constrained else None,
        "near_duplicates_per_page": round(mean(o.near_duplicates for o in rows), 2),
        "by_category": {
            c: round(mean(o.ndcg for o in rows if o.category == c), 3)
            for c in CATEGORIES
            if any(o.category == c for o in rows)
        },
    }


def latency_summary(latency_ms: Sequence[float]) -> dict[str, float]:
    return {f"latency_p{q}_ms": round(percentile(latency_ms, q), 2) for q in (50, 95, 99)}


def summarise(
    outcomes: Sequence[Outcome], latency: dict[str, list[float]], specs: Sequence[QuerySpec]
) -> dict[str, Any]:
    by_variant: dict[str, list[Outcome]] = defaultdict(list)
    for outcome in outcomes:
        by_variant[outcome.variant].append(outcome)
    variants = {name: {**aggregate(rows), **latency_summary(latency[name])} for name, rows in by_variant.items()}
    return {
        "queries": len(specs),
        "variants": variants,
        "headline": _headline(by_variant, variants, [s.id for s in specs]),
        "machine": _machine(),
    }


def _headline(by_variant: dict[str, list[Outcome]], variants: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    """The shipped variant against the baseline: mean gain, its 95% interval, wins and losses."""
    base = {o.query_id: o.ndcg for o in by_variant[BASELINE_VARIANT]}
    best = {o.query_id: o.ndcg for o in by_variant[DEFAULT_VARIANT]}
    gain, low, high = paired_bootstrap([best[i] for i in ids], [base[i] for i in ids])
    wins = sum(best[i] > base[i] + 1e-9 for i in ids)
    losses = sum(best[i] < base[i] - 1e-9 for i in ids)
    return {
        "baseline": BASELINE_VARIANT,
        "default": DEFAULT_VARIANT,
        "ndcg_baseline": variants[BASELINE_VARIANT]["ndcg_at_10"],
        "ndcg_default": variants[DEFAULT_VARIANT]["ndcg_at_10"],
        "ndcg_gain": round(gain, 3),
        "ndcg_gain_95ci": [round(low, 3), round(high, 3)],
        "wins": wins,
        "ties": len(ids) - wins - losses,
        "losses": losses,
        "latency_p95_ms": variants[DEFAULT_VARIANT]["latency_p95_ms"],
    }


def _machine() -> str:
    return f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores, Python {platform.python_version()}"
