import pytest

from fashion_search.domain import CHILD_AUDIENCES
from fashion_search.query_parser import PassthroughParser
from fashion_search.service import SearchService


def test_constraints_are_enforced_end_to_end(service):
    result = service.search("rain jacket for a 6-year-old under $40", limit=5)
    assert result.hits
    for hit in result.hits:
        assert hit.product.price is not None and hit.product.price <= 40
        assert hit.product.audience in CHILD_AUDIENCES


def test_colour_variant_is_hidden(service):
    ids = [h.product.id for h in service.search("kids rain jacket", limit=5).hits]
    assert "K1" in ids and "K2" not in ids


def test_hits_explain_themselves(service):
    hit = service.search("beach hat", limit=3).hits[0]
    assert hit.product.id == "B3"
    assert set(hit.ranks) <= {"keyword", "semantic"} and hit.ranks
    assert hit.matched_terms == ("beach", "hat")


def test_result_reports_interpretation_and_timing(service):
    result = service.search("bikini under $30", limit=3)
    assert result.query.filters.max_price == 30
    assert result.took_ms >= 0


def test_impossible_constraints_return_nothing_rather_than_breaking_them(service):
    assert service.search("rain jacket for a toddler under $5").hits == ()


def test_keyword_baseline_ignores_constraints_and_keeps_duplicates(products, keyword):
    baseline = SearchService(products, PassthroughParser(), [keyword])
    hits = baseline.search("kids rain jacket", limit=10).hits
    ids = [h.product.id for h in hits]
    assert {"K1", "K2"} <= set(ids)
    assert all(set(h.ranks) == {"keyword"} for h in hits)


def test_service_needs_a_retriever(products):
    with pytest.raises(ValueError):
        SearchService(products, PassthroughParser(), [])
