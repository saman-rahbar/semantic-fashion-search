"""Run every pipeline variant over the query set and write a Markdown report."""

from __future__ import annotations

import json
import os
import platform
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from fashion_search.config import Settings
from fashion_search.container import (
    BASELINE_VARIANT,
    DEFAULT_VARIANT,
    VARIANTS,
    build_service,
    load_artifacts,
)
from fashion_search.evaluation.judgments import QuerySpec, load_queries
from fashion_search.evaluation.metrics import ndcg_at_k, paired_bootstrap, percentile, precision_at_k
from fashion_search.models import Product, SearchResult

K = 10
DUPLICATE_TITLE_OVERLAP = 0.8
CATEGORIES = ("brief", "intent", "constrained", "keyword")


@dataclass(frozen=True)
class Outcome:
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
) -> dict[str, object]:
    specs = load_queries(queries_path)
    artifacts = load_artifacts(settings)

    log(f"Counting relevant products for {len(specs)} queries")
    totals = count_relevant(specs, artifacts.products)

    outcomes: list[Outcome] = []
    latency: dict[str, list[float]] = {}
    for variant in VARIANTS:
        log(f"Running {variant}")
        service = build_service(artifacts, settings, variant)
        for spec in specs:
            result = service.search(spec.text, limit=K)
            outcomes.append(score_query(variant, spec, result, totals[spec.id]))
        latency[variant] = [service.search(s.text, limit=K).took_ms for _ in range(repeats) for s in specs]

    summary = _summarise(outcomes, latency, specs, totals)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_markdown(summary, outcomes, specs, totals, repeats), encoding="utf-8")
    report_path.with_suffix(".json").write_text(
        json.dumps({"summary": summary, "outcomes": [asdict(o) for o in outcomes]}, indent=2),
        encoding="utf-8",
    )
    return summary


def score_query(
    variant: str,
    spec: QuerySpec,
    result: SearchResult,
    total_relevant: int,
) -> Outcome:
    products = [h.product for h in result.hits]
    relevant = [spec.is_relevant(p) for p in products]
    met = [spec.meets_constraints(p) for p in products]
    repeats = _repeat_flags([p.title for p in products])
    return Outcome(
        variant=variant,
        query_id=spec.id,
        category=spec.category,
        precision=precision_at_k(relevant, K),
        distinct_precision=precision_at_k([r and not d for r, d in zip(relevant, repeats, strict=True)], K),
        ndcg=ndcg_at_k(relevant, K, total_relevant),
        constraints_met=(sum(met) / len(met) if met else 0.0) if spec.has_constraints else None,
        near_duplicates=sum(repeats),
        returned=len(products),
        titles=[p.title for p in products],
        prices=[p.price for p in products],
        relevant=relevant,
    )


_VARIANT_NOISE = re.compile(r"\([^)]*\)|\b(?:x{0,3}[sml]|x{1,3}l|\d*xl|small|medium|large|\d+)\b")


def _repeat_flags(titles: Sequence[str]) -> list[bool]:
    """For each result, whether its title, minus colour and size details, repeats one above it.

    Measured on titles rather than embeddings so the check does not share a signal with
    the embedding-based duplicate filter it is used to evaluate.
    """
    words = [set(re.findall(r"[a-z]+", _VARIANT_NOISE.sub(" ", t.lower()))) for t in titles]
    flags = []
    for i, current in enumerate(words):
        flags.append(
            any(
                (current | earlier) and len(current & earlier) / len(current | earlier) >= DUPLICATE_TITLE_OVERLAP
                for earlier in words[:i]
            )
        )
    return flags


def aggregate(rows: Sequence[Outcome]) -> dict[str, object]:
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


def count_relevant(specs: Sequence[QuerySpec], products: Sequence[Product]) -> dict[str, int]:
    """How many catalog products each query's rules accept; the denominator for nDCG."""
    return {s.id: sum(1 for p in products if s.is_relevant(p)) for s in specs}


def _summarise(
    outcomes: list[Outcome],
    latency: dict[str, list[float]],
    specs: list[QuerySpec],
    totals: dict[str, int],
) -> dict[str, object]:
    by_variant: dict[str, list[Outcome]] = defaultdict(list)
    for outcome in outcomes:
        by_variant[outcome.variant].append(outcome)

    table = {
        variant: {
            **aggregate(rows),
            "latency_p50_ms": round(percentile(latency[variant], 50), 2),
            "latency_p95_ms": round(percentile(latency[variant], 95), 2),
            "latency_p99_ms": round(percentile(latency[variant], 99), 2),
        }
        for variant, rows in by_variant.items()
    }

    base = {o.query_id: o.ndcg for o in by_variant[BASELINE_VARIANT]}
    best = {o.query_id: o.ndcg for o in by_variant[DEFAULT_VARIANT]}
    ids = [s.id for s in specs]
    diff, low, high = paired_bootstrap([best[i] for i in ids], [base[i] for i in ids])
    wins = sum(best[i] > base[i] + 1e-9 for i in ids)
    losses = sum(best[i] < base[i] - 1e-9 for i in ids)

    return {
        "queries": len(specs),
        "variants": table,
        "headline": {
            "baseline": BASELINE_VARIANT,
            "default": DEFAULT_VARIANT,
            "ndcg_baseline": table[BASELINE_VARIANT]["ndcg_at_10"],
            "ndcg_default": table[DEFAULT_VARIANT]["ndcg_at_10"],
            "ndcg_gain": round(diff, 3),
            "ndcg_gain_95ci": [round(low, 3), round(high, 3)],
            "wins": wins,
            "ties": len(ids) - wins - losses,
            "losses": losses,
            "latency_p95_ms": table[DEFAULT_VARIANT]["latency_p95_ms"],
        },
        "machine": (
            f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores, Python {platform.python_version()}"
        ),
    }


def _markdown(
    summary: dict[str, object],
    outcomes: list[Outcome],
    specs: list[QuerySpec],
    totals: dict[str, int],
    repeats: int,
) -> str:
    variants: dict[str, dict[str, object]] = summary["variants"]  # type: ignore[assignment]
    head: dict[str, object] = summary["headline"]  # type: ignore[assignment]
    lines = [
        "# Evaluation: semantic search against the keyword baseline",
        "",
        "Generated by `fashion-search evaluate`. Do not edit by hand; rerun the command.",
        "",
        f"{summary['queries']} queries, top {K} results each. Relevance is decided by the rules in "
        "[`eval/queries.toml`](../eval/queries.toml), applied to product titles, prices and Amazon's "
        "Department field. Because the rules are keyword patterns, any bias they carry favours the "
        "keyword baseline.",
        "",
        "## Headline",
        "",
        f"Default pipeline (`{head['default']}`) against the baseline (`{head['baseline']}`): "
        f"nDCG@10 goes from **{head['ndcg_baseline']:.3f} to {head['ndcg_default']:.3f}** "
        f"(mean gain {head['ndcg_gain']:+.3f}, 95% paired bootstrap interval "
        f"{head['ndcg_gain_95ci'][0]:+.3f} to {head['ndcg_gain_95ci'][1]:+.3f}). "  # type: ignore[index]
        f"Better on {head['wins']} queries, equal on {head['ties']}, worse on {head['losses']}.",
        "",
        "| Variant | nDCG@10 | Precision@10 | Distinct relevant@10 | Constraints met | Repeats per page "
        "| p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in variants.items():
        met = row["constraints_met"]
        lines.append(
            f"| `{name}` | {row['ndcg_at_10']:.3f} | {row['precision_at_10']:.3f} | "
            f"{row['distinct_precision_at_10']:.3f} | "
            f"{'' if met is None else f'{met:.0%}'} | {row['near_duplicates_per_page']:.2f} | "
            f"{row['latency_p50_ms']:.1f} | {row['latency_p95_ms']:.1f} |"
        )
    lines += [
        "",
        "*Repeats per page* counts results whose title, after removing colour and size details, "
        f"shares at least {DUPLICATE_TITLE_OVERLAP:.0%} of its words with a result ranked above "
        "them. *Distinct relevant@10* is Precision@10 with those repeats counted as misses: four "
        "colours of one jacket are one recommendation to a shopper. *Constraints met* is the share "
        "of returned products that satisfy the budget and audience in queries that state one. Latency is "
        f"in-process search time over {repeats} passes of the query set on {summary['machine']}.",
        "",
        "## nDCG@10 by query type",
        "",
        "| Variant | " + " | ".join(CATEGORIES) + " |",
        "|---|" + "---:|" * len(CATEGORIES),
    ]
    for name, row in variants.items():
        cats: dict[str, float] = row["by_category"]  # type: ignore[assignment]
        lines.append(f"| `{name}` | " + " | ".join(f"{cats.get(c, 0):.3f}" for c in CATEGORIES) + " |")

    by_key = {(o.variant, o.query_id): o for o in outcomes}
    lines += [
        "",
        "## Per query",
        "",
        "| Query | Type | Relevant in catalog | Baseline nDCG | Default nDCG |",
        "|---|---|---:|---:|---:|",
    ]
    for spec in specs:
        b = by_key[(BASELINE_VARIANT, spec.id)]
        d = by_key[(DEFAULT_VARIANT, spec.id)]
        lines.append(f"| {spec.text} | {spec.category} | {totals[spec.id]:,} | {b.ndcg:.3f} | {d.ndcg:.3f} |")

    lines += [
        "",
        "## The three queries from the brief, top five side by side",
        "",
        "✓ marks a result the relevance rules accept, ✗ one they reject.",
        "",
    ]
    for spec in (s for s in specs if s.category == "brief"):
        b = by_key[(BASELINE_VARIANT, spec.id)]
        d = by_key[(DEFAULT_VARIANT, spec.id)]
        lines += [f"**{spec.text}**", "", "| # | Keyword baseline | Default pipeline |", "|---:|---|---|"]
        for i in range(5):
            left = _cell(b, i)
            right = _cell(d, i)
            lines.append(f"| {i + 1} | {left} | {right} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def _cell(outcome: Outcome, index: int) -> str:
    """One result as 'mark title (price)', where the mark says whether the judge accepted it."""
    if index >= len(outcome.titles):
        return "(no result)"
    title = outcome.titles[index].replace("|", "/")
    title = title[:80] + ("…" if len(title) > 80 else "")
    price = outcome.prices[index]
    mark = "✓" if outcome.relevant[index] else "✗"
    return f"{mark} {title}" + (f" (${price:,.2f})" if price is not None else "")
