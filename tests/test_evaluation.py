from pathlib import Path

import pytest

from conftest import make_product
from fashion_search.domain import Audience
from fashion_search.evaluation.judgments import QuerySpec, _rx, load_queries
from fashion_search.evaluation.kpis import KPIS, customer_kpis
from fashion_search.evaluation.metrics import ndcg_at_k, paired_bootstrap, precision_at_k, repeat_flags
from fashion_search.evaluation.runner import Outcome
from fashion_search.evaluation.versions import load_versions

ROOT = Path(__file__).resolve().parents[1]


def test_precision_counts_empty_slots_as_misses():
    assert precision_at_k([True, False, True], 10) == pytest.approx(0.2)


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k([True] * 10, 10, total_relevant=50) == pytest.approx(1.0)
    assert ndcg_at_k([True, False], 10, total_relevant=1) == pytest.approx(1.0)
    assert ndcg_at_k([False, True], 10, total_relevant=1) == pytest.approx(1 / 1.5849625, rel=1e-6)
    assert ndcg_at_k([True], 10, total_relevant=0) == 0.0


def test_bootstrap_interval_brackets_the_mean():
    mean, low, high = paired_bootstrap([0.9, 0.8, 0.7, 0.95], [0.5, 0.6, 0.7, 0.4])
    assert low <= mean <= high
    assert mean == pytest.approx(0.2875)


def test_relevance_rules_combine_groups_exclusions_and_constraints():
    spec = QuerySpec(
        id="t",
        category="brief",
        text="rain jacket for a kid under $40",
        all_of=((_rx(r"\brain"),), (_rx("jacket"),)),
        none_of=(_rx("costume"),),
        audience="kids",
        max_price=40,
    )
    assert spec.is_relevant(make_product("1", "Kids Rain Jacket", 30))
    assert not spec.is_relevant(make_product("2", "Kids Rain Jacket", 45))
    assert not spec.is_relevant(make_product("3", "Men's Rain Jacket", 30))
    assert not spec.is_relevant(make_product("4", "Kids Rain Jacket Costume", 30))
    assert not spec.is_relevant(make_product("5", "Kids Raincoat", 30))
    assert spec.is_relevant(make_product("6", "Rain Jacket", 30, department="Boys"))


def test_judge_audience_checks_are_independent_of_system_labels():
    spec = QuerySpec("t", "c", "x", all_of=((_rx("jacket"),),), audience="kids")
    # The system label says KIDS, but nothing in the title or department does.
    assert not spec.is_relevant(make_product("1", "Rain Jacket", 10, Audience.KIDS))


def test_repeat_flags_ignore_colour_and_size():
    titles = ["Rain Jacket Waterproof Hooded (Blue, M)", "Rain Jacket Waterproof Hooded (Red, XL)", "Leather Belt"]
    assert repeat_flags(titles) == [False, True, False]


def outcome(relevant, constraints_met=None, repeats=0):
    return Outcome(
        variant="v",
        query_id="q",
        category="brief",
        precision=sum(relevant) / 10,
        distinct_precision=sum(relevant) / 10,
        ndcg=0.0,
        constraints_met=constraints_met,
        near_duplicates=repeats,
        returned=len(relevant),
        titles=[""] * len(relevant),
        prices=[None] * len(relevant),
        relevant=relevant,
    )


def test_customer_kpis():
    rows = [
        outcome([True] + [False] * 9, constraints_met=1.0),
        outcome([False] * 3 + [True] + [False] * 6, repeats=2),
        outcome([False] * 10, constraints_met=0.5),
    ]
    kpis = customer_kpis(rows, [1.0, 2.0, 3.0, 100.0])
    assert kpis["good_match_top3_pct"] == pytest.approx(33.3)
    assert kpis["dead_end_searches_pct"] == pytest.approx(33.3)
    assert kpis["requests_honoured_pct"] == pytest.approx(75.0)
    assert kpis["unique_products_of_10"] == pytest.approx(9.33)
    assert set(kpis) == {k.key for k in KPIS}


def test_shipped_query_and_version_files_are_valid():
    specs = load_queries(ROOT / "eval" / "queries.toml")
    assert len(specs) == 32
    assert {s.category for s in specs} == {"brief", "intent", "constrained", "keyword"}
    versions = load_versions(ROOT / "eval" / "versions.toml")
    assert versions[0].variant == "keyword"
    assert versions[-1].variant == "hybrid+dedup"
